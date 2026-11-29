"""HippoRAG (Gutierrez et al., NeurIPS 2024) over the shared corpus.

HippoRAG builds a knowledge graph from per-passage OpenIE (named-entity
recognition then relation-triple extraction), links each entity to similar
entities via embeddings (synonym edges), and answers a question by running
Personalized PageRank (PPR) seeded on the entities named in the question. Each
passage is then scored by the PPR mass of the entities it contains, and the
top-k passages become the answer context.

Faithful to upstream HippoRAG:
  - The verbatim v1 NER / OpenIE / query-NER prompts (see ragbench.prompts). The
    one-shot example is folded into the single user string because ragbench's
    LLMClient is single-turn; the instructions and example are kept word for word.
  - Entity knowledge graph + embedding-based synonym edges + Personalized PageRank.

Adaptations for this benchmark:
  - PPR uses NetworkX (`nx.pagerank`) rather than upstream's igraph.
  - All extraction goes through self.llm (phase="index" when building, "query"
    when answering) so tokens and $ are counted; embeddings use self.embedder.
  - Retrieval units are corpus passages, so retrieval_recall is paragraph-level
    like the other methods. retrieved_pids are the top-k passages; the looser
    retrieved_pids_expanded is every passage touched by a non-zero-mass entity.

Not yet implemented (deferred): HippoRAG's node-specificity (IDF) weighting and
IRCoT-style multi-step retrieval.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np


def _too_short_for_synonym(entity: str) -> bool:
    """Upstream HippoRAG's only synonymy entity filter: skip an entity whose
    alphanumeric-only form is 2 characters or fewer (drops junk like "a", "US",
    bare punctuation). Note: this does NOT exclude dates or numbers, so date<->date
    synonym edges still occur -- a known, undocumented noise source we reproduce
    rather than fix (see README, HippoRAG 2 faithfulness notes)."""
    return len(re.sub(r"[^A-Za-z0-9]", "", entity)) <= 2


# Date detection for the optional `exclude_date_synonyms` ablation (NOT part of
# upstream HippoRAG). On MuSiQue ~80% of synonym edges join two unrelated dates
# (e.g. "1422" ~ "1423", "21 march" ~ "20 may"), because date strings share tokens
# and cluster tightly in embedding space. This predicate flags such entities so the
# ablation can keep them out of synonymy. Off by default to preserve the faithful
# reproduction.
_MONTHS = ("january february march april may june july august september october "
           "november december jan feb mar apr jun jul aug sep sept oct nov dec").split()
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\b", re.I)
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")          # 1000-2099
_NUM_DMY_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")


def _is_date_entity(entity: str) -> bool:
    """Heuristic: True when the entity looks like a date -- a 4-digit year, a numeric
    D/M/Y, or a month name alongside a digit ("3 july 2001", "july 24", "march 1987").
    Used only by the `exclude_date_synonyms` ablation."""
    s = entity.strip()
    if not s:
        return False
    if _NUM_DMY_RE.search(s):
        return True
    if _YEAR_RE.search(s):
        return True
    if _MONTH_RE.search(s) and any(c.isdigit() for c in s):
        return True
    return False


def _is_numeric_entity(entity: str) -> bool:
    """Heuristic for the `exclude_numeric_synonyms` ablation (NOT upstream). True when
    the entity is dominated by numbers and so clusters with other numbers by surface
    form rather than meaning (dates, coordinates, temperatures, populations, money):

      (a) no alphabetic character at all -- punctuation + digits only
          ("2,781,539", "$223,500", "48-52"), OR
      (b) more than 2 digit characters total ("base pair 45,464,007", "48.8 c", "1987").

    Entities with letters and at most 2 digits are kept (e.g. "19th hong kong film
    awards", "5 x all-star", "u2"), so genuine named entities survive."""
    s = entity.strip()
    if not s:
        return False
    if not any(c.isalpha() for c in s):
        return True
    if sum(c.isdigit() for c in s) > 2:
        return True
    return False

from ..prompts import (openie_prompt, parse_entities, parse_triples,
                       passage_ner_prompt, query_ner_prompt)
from .base import Method

log = logging.getLogger(__name__)


def canon(entity: str) -> str:
    """Canonical form of an entity string used as a graph node key."""
    return " ".join(entity.lower().split())


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
@dataclass
class GraphIndex:
    pids: list[str]                               # corpus passage ids
    nodes: list[str]                              # canonical entity strings
    node_id: dict[str, int]
    rows: list[int]                               # edge endpoints (node ids)
    cols: list[int]
    weights: list[float]                          # relation edges 1.0, synonym edges = cosine
    node_pids: dict[int, set[str]]                # node id -> passages it appeared in
    node_emb: np.ndarray                          # (num_nodes, dim) normalized, or (0, 0)
    pid_text: dict[str, str]                      # pid -> "title: text" for context
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Graph construction (pure; no LLM, no embeddings)
# --------------------------------------------------------------------------- #
def build_graph(passage_extractions: list[tuple[str, list[str], list[tuple[str, str, str]]]]):
    """Build the entity graph from per-passage (pid, entities, triples).

    Returns (nodes, node_id, rows, cols, weights, node_pids). Entities are
    canonicalized (lowercased, whitespace-collapsed) so the same entity across
    passages collapses to one node. Both NER entities and the subject/object of
    each triple become nodes; each triple adds one relation edge (weight 1.0).
    """
    nodes: list[str] = []
    node_id: dict[str, int] = {}
    node_pids: dict[int, set[str]] = {}

    def add_node(name: str, pid: str | None) -> int:
        key = canon(name)
        nid = node_id.get(key)
        if nid is None:
            nid = len(nodes)
            node_id[key] = nid
            nodes.append(key)
            node_pids[nid] = set()
        if pid is not None:
            node_pids[nid].add(pid)
        return nid

    # (src, dst) -> accumulated weight, so repeated relations don't inflate edges
    edge_w: dict[tuple[int, int], float] = {}
    for pid, entities, triples in passage_extractions:
        for e in entities:
            add_node(e, pid)
        for s, _r, o in triples:
            si = add_node(s, pid)
            oi = add_node(o, pid)
            if si == oi:
                continue
            key = (si, oi) if si < oi else (oi, si)
            edge_w[key] = edge_w.get(key, 0.0) + 1.0

    rows, cols, weights = [], [], []
    for (a, b), w in edge_w.items():
        rows.append(a)
        cols.append(b)
        weights.append(float(w))
    return nodes, node_id, rows, cols, weights, node_pids


# --------------------------------------------------------------------------- #
# Personalized PageRank (NetworkX) + passage scoring
# --------------------------------------------------------------------------- #
def personalized_pagerank(index: GraphIndex, seed_ids: list[int], *, alpha: float,
                          max_iter: int, tol: float) -> dict[int, float]:
    """PPR over the (undirected) entity graph, restarting on seed_ids. Returns
    {node_id: score} for the nodes reachable; empty dict when there are no seeds."""
    import networkx as nx

    seeds = [s for s in seed_ids if 0 <= s < len(index.nodes)]
    if not seeds:
        return {}
    g = nx.Graph()
    g.add_nodes_from(range(len(index.nodes)))
    for a, b, w in zip(index.rows, index.cols, index.weights):
        # parallel edges collapse; keep the larger weight
        if g.has_edge(a, b):
            g[a][b]["weight"] = max(g[a][b]["weight"], w)
        else:
            g.add_edge(a, b, weight=w)
    personalization = {s: 1.0 / len(seeds) for s in seeds}
    try:
        return nx.pagerank(g, alpha=alpha, personalization=personalization,
                           max_iter=max_iter, tol=tol, weight="weight")
    except nx.PowerIterationFailedConvergence:
        log.warning("PPR did not converge in %d iterations; using last estimate", max_iter)
        return nx.pagerank(g, alpha=alpha, personalization=personalization,
                           max_iter=max_iter * 10, tol=tol * 10, weight="weight")


def score_passages(ppr: dict[int, float], node_pids: dict[int, set[str]],
                   pids: list[str]) -> dict[str, float]:
    """Passage score = sum of the PPR mass of the entities that appear in it."""
    scores = {p: 0.0 for p in pids}
    for nid, mass in ppr.items():
        if mass <= 0:
            continue
        for pid in node_pids.get(nid, ()):
            if pid in scores:
                scores[pid] += mass
    return scores


# --------------------------------------------------------------------------- #
class HippoRAG(Method):
    name = "hipporag"
    needs_index = True
    uses_embedder = True

    DEFAULTS = {
        "synonym_threshold": 0.8,     # cosine; add synonym edges at/above this
        "exclude_date_synonyms": False,     # ablation: drop date<->date synonym edges (not upstream)
        "exclude_numeric_synonyms": False,  # ablation: drop numeric synonym edges (superset of dates)
        "top_k": 10,                  # passages used as context
        "ppr_damping": 0.5,           # NetworkX alpha
        "ppr_max_iter": 100,
        "ppr_tol": 1e-6,
        "link_top_k": 1,              # graph nodes linked per query entity
        "max_context_tokens": 2000,
        "openie_max_tokens": 1024,
        "ner_max_tokens": 512,
        "index_workers": 8,           # threads for per-passage extraction
        "seed": 224,
    }

    def __init__(self, params, llm, embedder, qa_cfg):
        super().__init__({**self.DEFAULTS, **params}, llm, embedder, qa_cfg)
        import tiktoken
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def index_params(self) -> dict:
        keys = ["synonym_threshold", "exclude_date_synonyms", "exclude_numeric_synonyms",
                "openie_max_tokens", "ner_max_tokens", "seed"]
        return {k: self.params[k] for k in keys}

    # ------------------------------------------------------------------ build
    def _extract(self, passage_text: str) -> tuple[list[str], list[tuple[str, str, str]], int]:
        """NER then post-NER OpenIE for one passage. Returns (entities, triples, n_calls)."""
        ner_sys, ner_user = passage_ner_prompt(passage_text)
        ner_raw = self.llm.generate(ner_user, system=ner_sys,
                                    max_tokens=self.params["ner_max_tokens"], phase="index")
        entities = parse_entities(ner_raw)
        oie_sys, oie_user = openie_prompt(passage_text, entities)
        oie_raw = self.llm.generate(oie_user, system=oie_sys,
                                    max_tokens=self.params["openie_max_tokens"], phase="index")
        triples = parse_triples(oie_raw)
        return entities, triples, 2

    def build_index(self, passages):
        if not passages:
            raise ValueError("HippoRAG: empty corpus")
        t0 = time.perf_counter()
        pid_text = {p.pid: (f"{p.title}: {p.text}" if p.title else p.text) for p in passages}

        parse_failures = 0
        results: list[tuple[str, list[str], list[tuple[str, str, str]]]] = [None] * len(passages)

        def work(i_p):
            i, p = i_p
            entities, triples, _ = self._extract(pid_text[p.pid])
            return i, p.pid, entities, triples

        # Extract triples from each passage
        workers = max(1, int(self.params["index_workers"]))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, pid, entities, triples in pool.map(work, enumerate(passages)):
                if not entities and not triples:
                    parse_failures += 1
                results[i] = (pid, entities, triples)

        nodes, node_id, rows, cols, weights, node_pids = build_graph(results)
        num_relation_edges = len(rows)

        # Synonym edges: embed entity strings, link near-duplicates above threshold.
        num_synonym_edges = 0
        node_emb = np.zeros((0, 0), dtype=np.float32)
        if nodes:
            node_emb = np.asarray(self.embedder.embed(nodes, phase="index"), dtype=np.float32)
            num_synonym_edges = self._add_synonym_edges(
                nodes, node_emb, rows, cols, weights,
                threshold=self.params["synonym_threshold"],
                exclude_dates=self.params["exclude_date_synonyms"],
                exclude_numeric=self.params["exclude_numeric_synonyms"])

        stats = {
            "num_passages": len(passages),
            "num_nodes": len(nodes),
            "num_relation_edges": num_relation_edges,
            "num_synonym_edges": num_synonym_edges,
            "parse_failures": parse_failures,
            "ner_openie_calls": 2 * len(passages),
            "build_time_s": round(time.perf_counter() - t0, 2),
        }
        return GraphIndex(pids=[p.pid for p in passages], nodes=nodes, node_id=node_id,
                          rows=rows, cols=cols, weights=weights, node_pids=node_pids,
                          node_emb=node_emb, pid_text=pid_text, stats=stats)

    @staticmethod
    def _add_synonym_edges(nodes, node_emb, rows, cols, weights, *, threshold,
                           query_batch=1024, exclude_dates=False,
                           exclude_numeric=False) -> int:
        """Add an edge between entity nodes whose embeddings are >= threshold cosine.
        node_emb is L2-normalized, so the dot product is cosine. Mutates rows/cols/
        weights in place and returns the number of synonym edges added.

        Memory: the full N x N similarity matrix is never materialized. Following
        upstream HippoRAG's batched KNN (utils/embed_utils.retrieve_knn), similarities
        are computed in query blocks of `query_batch` rows, so peak memory is
        O(query_batch x N) instead of O(N^2). At N~=100k (MuSiQue main_1000) the dense
        matrix would be ~40 GB (100000^2 x 4 bytes); a 1024-row block is ~0.4 GB.

        Faithful to upstream HippoRAG's only entity filter: an entity whose
        alphanumeric-only form is <=2 chars never participates in synonymy (see
        `_too_short_for_synonym`). Dates/numbers are NOT filtered upstream.

        `exclude_dates` (ablation, NOT upstream): when True, date-like entities are
        also made ineligible for synonymy (see `_is_date_entity`), removing the ~80%
        of MuSiQue synonym edges that join two unrelated dates.

        `exclude_numeric` (ablation, NOT upstream): broader version of exclude_dates;
        makes entities that are punctuation+digits only, or have >2 digits, ineligible
        (see `_is_numeric_entity`), removing date, coordinate, temperature, population
        and money noise while keeping letter entities with <=2 digits."""
        n = len(nodes)
        if n < 2:
            return 0
        eligible = np.array([
            not _too_short_for_synonym(name)
            and not (exclude_dates and _is_date_entity(name))
            and not (exclude_numeric and _is_numeric_entity(name))
            for name in nodes])
        if not eligible.any():
            return 0
        existing = {(a, b) if a < b else (b, a) for a, b in zip(rows, cols)}
        emb = node_emb.astype(np.float32, copy=False)
        added = 0
        for start in range(0, n, query_batch):
            stop = min(start + query_batch, n)
            # block of similarities: (block_rows, n). Only upper triangle (key > row)
            # is considered, so each unordered pair is seen once.
            block = emb[start:stop] @ emb.T                      # O(query_batch x N)
            for r in range(start, stop):
                if not eligible[r]:
                    continue
                srow = block[r - start]
                # candidates: key index strictly greater than r, eligible, >= threshold
                cand = np.nonzero(srow[r + 1:] >= threshold)[0]
                for off in cand:
                    b = r + 1 + int(off)
                    if not eligible[b]:
                        continue
                    if (r, b) in existing:
                        continue
                    rows.append(r)
                    cols.append(b)
                    weights.append(float(srow[b]))
                    added += 1
            del block
        return added

    # ---------------------------------------------------------------- answer
    def _link_query_entities(self, index: GraphIndex, q_entities: list[str]) -> list[int]:
        """Map query entities to graph nodes by embedding similarity."""
        if not q_entities or index.node_emb.shape[0] == 0:
            return []
        q = np.asarray(self.embedder.embed(q_entities), dtype=np.float32)
        sims = q @ index.node_emb.T                      # (num_q, num_nodes)
        k = max(1, int(self.params["link_top_k"]))
        seeds: list[int] = []
        for row in sims:
            top = np.argsort(-row)[:k]
            seeds.extend(int(i) for i in top)
        return list(dict.fromkeys(seeds))

    def answer(self, ex, index: GraphIndex):
        q_sys, q_user = query_ner_prompt(ex.question)
        q_raw = self.llm.generate(q_user, system=q_sys,
                                  max_tokens=self.params["ner_max_tokens"], phase="query")
        q_entities = parse_entities(q_raw)
        seed_ids = self._link_query_entities(index, q_entities)

        ppr = personalized_pagerank(index, seed_ids, alpha=self.params["ppr_damping"],
                                    max_iter=self.params["ppr_max_iter"],
                                    tol=self.params["ppr_tol"])
        scores = score_passages(ppr, index.node_pids, index.pids)

        ranked = sorted(index.pids, key=lambda p: scores.get(p, 0.0), reverse=True)
        top = [p for p in ranked if scores.get(p, 0.0) > 0][: self.params["top_k"]]
        expanded = sorted(p for p, s in scores.items() if s > 0)

        # only passages that actually made it into the context count as retrieved
        context, top, truncated = self._build_context(index, top)
        pred, raw = self.generate_answer(ex.question, context or None)
        return {
            "prediction": pred,
            "raw": raw,
            "retrieved_pids": top,
            "retrieved_pids_expanded": expanded,
            "truncated_passage": truncated,
            "num_query_entities": len(q_entities),
            "num_seed_nodes": len(seed_ids),
            "context_tokens": len(self.tokenizer.encode(context)) if context else 0,
        }

    def _build_context(self, index: GraphIndex, pids: list[str]):
        """Highest-PPR passages until the token budget runs out. A passage longer than
        the whole budget (MultiHop-RAG articles) is cut to fit, so the budget holds for
        every method. Returns (context, pids in the context, truncated pid or None)."""
        budget = self.params["max_context_tokens"]
        texts, chosen, used, truncated = [], [], 0, None
        for pid in pids:
            text = index.pid_text.get(pid, "")
            if not text:
                continue
            toks = self.tokenizer.encode(text)
            if used + len(toks) > budget:
                if not chosen:  # first passage alone is over budget: keep its start
                    texts.append(self.tokenizer.decode(toks[:budget]))
                    chosen.append(pid)
                    truncated = pid
                break
            texts.append(text)
            chosen.append(pid)
            used += len(toks)
        return "\n\n".join(texts), chosen, truncated
