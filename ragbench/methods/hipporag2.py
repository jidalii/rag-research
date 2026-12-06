"""HippoRAG 2 (Gutierrez et al., 2025) over the shared corpus.

HippoRAG 2 extends HippoRAG with a richer graph and a dense-retrieval-driven
seeding of Personalized PageRank:

  - The knowledge graph adds PASSAGE nodes alongside entity nodes, with a
    passage<->entity edge whenever an entity appears in a passage's NER list or as
    the subject/object of one of its triples.
  - At query time, candidate FACTS (triples) are retrieved by dense similarity to
    the question, then passed through a frozen, DSPy-COMPILED fact filter (see
    ragbench.prompts.fact_filter_prompt / parse_filtered_facts). The surviving
    facts' entities seed PPR, weighted by fact score / entity specificity.
  - Per the HippoRAG 2 paper (§6.2), ALL passage nodes are also seed nodes,
    weighted by their normalized dense (DPR) similarity to the question scaled by
    `passage_node_weight`. Fact-entity seeds and passage seeds combine into one PPR
    personalization vector.
  - Each passage is scored by its own PPR mass plus the mass routed through the
    entities it contains; the top passages become the answer context.
  - When no facts survive the filter, retrieval falls back to pure DPR ranking.

Faithfulness caveats (see README, "HippoRAG 2"):
  - One shared SBERT embedder serves fact-DPR, passage-DPR and synonymy; upstream
    uses stronger / distinct retrievers.
  - PPR uses NetworkX (`nx.pagerank`) rather than upstream's igraph.
  - Synonymy keeps upstream's only entity filter (alphanumeric form > 2 chars), so
    date<->date synonym edges are reproduced, not fixed.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ..prompts import fact_filter_prompt, parse_filtered_facts
from .base import Method
from .hipporag import HippoRAG, build_graph, canon, score_passages

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
@dataclass
class GraphIndex2:
    """Picklable HippoRAG 2 index. Entity nodes are [0, len(nodes)); passage nodes
    are added only at query time (indices [E, E+P)) in the combined graph."""
    pids: list[str]                               # corpus passage ids (len P)
    nodes: list[str]                              # canonical entity strings (len E)
    node_id: dict[str, int]
    rows: list[int]                               # entity<->entity edge endpoints
    cols: list[int]
    weights: list[float]                          # relation 1.0, synonym = cosine
    node_pids: dict[int, set[str]]                # entity node id -> passages
    node_emb: np.ndarray                          # (E, dim) normalized, or (0, 0)
    pid_text: dict[str, str]                      # pid -> "title: text"
    ent_chunk_count: dict[int, int]               # entity node id -> # distinct passages
    passage_pairs: list[tuple[str, int]]          # (pid, entity node id) edges
    facts: list[tuple[str, str, str]]             # one per triple
    fact_emb: np.ndarray                          # (num_facts, dim) normalized
    fact_entities: list[tuple[int, int]]          # (subj node id, obj node id), -1 if absent
    passage_emb: np.ndarray                       # (P, dim) normalized for DPR
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Graph construction (pure; no LLM, no embeddings)
# --------------------------------------------------------------------------- #
def build_graph_v2(passage_extractions):
    """Build the v1 entity graph, then the passage<->entity structure.

    Returns the v1 tuple (nodes, node_id, rows, cols, weights, node_pids) plus:
      - ent_chunk_count: {entity node id -> # distinct passages it appears in}
      - passage_pairs:   deduped list of (pid, entity node id), one per
                         passage/entity co-occurrence (NER entity OR triple s/o).
    """
    nodes, node_id, rows, cols, weights, node_pids = build_graph(passage_extractions)

    seen: set[tuple[str, int]] = set()
    passage_pairs: list[tuple[str, int]] = []
    for pid, entities, triples in passage_extractions:
        names = list(entities)
        for s, _r, o in triples:
            names.append(s)
            names.append(o)
        for name in names:
            nid = node_id.get(canon(name))
            if nid is None:
                continue
            key = (pid, nid)
            if key in seen:
                continue
            seen.add(key)
            passage_pairs.append(key)

    ent_chunk_count = {nid: len(pids) for nid, pids in node_pids.items()}
    return nodes, node_id, rows, cols, weights, node_pids, ent_chunk_count, passage_pairs


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def min_max_normalize(x: np.ndarray) -> np.ndarray:
    """(x - min) / (max - min); zeros if the range is ~0 or the input is empty."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def score_facts(query_emb: np.ndarray, fact_emb: np.ndarray) -> np.ndarray:
    """Cosine similarity (dot of normalized vectors) of each fact to the query.
    Empty-safe: returns an empty array when there are no facts."""
    fact_emb = np.asarray(fact_emb, dtype=np.float32)
    if fact_emb.size == 0 or fact_emb.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    return fact_emb @ np.asarray(query_emb, dtype=np.float32)


def dpr_passages(query_emb: np.ndarray, passage_emb: np.ndarray) -> np.ndarray:
    """Min-max-normalized dense similarity of each passage to the query."""
    passage_emb = np.asarray(passage_emb, dtype=np.float32)
    if passage_emb.size == 0 or passage_emb.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    return min_max_normalize(passage_emb @ np.asarray(query_emb, dtype=np.float32))


def personalized_pagerank_weighted(num_nodes: int, rows, cols, weights,
                                   personalization_dict: dict, *, alpha: float,
                                   max_iter: int, tol: float) -> dict[int, float]:
    """PPR over an undirected graph on range(num_nodes). Parallel edges collapse to
    their max weight. personalization is restricted to its positive entries; returns
    {} when none are positive. Falls back to a looser (max_iter*10, tol*10) run on
    convergence failure, matching v1's personalized_pagerank."""
    import networkx as nx

    pers = {k: float(v) for k, v in personalization_dict.items()
            if 0 <= k < num_nodes and v > 0}
    if not pers:
        return {}
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    for a, b, w in zip(rows, cols, weights):
        if g.has_edge(a, b):
            g[a][b]["weight"] = max(g[a][b]["weight"], w)
        else:
            g.add_edge(a, b, weight=w)
    try:
        return nx.pagerank(g, alpha=alpha, personalization=pers,
                           max_iter=max_iter, tol=tol, weight="weight")
    except nx.PowerIterationFailedConvergence:
        log.warning("PPR did not converge in %d iterations; using last estimate", max_iter)
        return nx.pagerank(g, alpha=alpha, personalization=pers,
                           max_iter=max_iter * 10, tol=tol * 10, weight="weight")


# --------------------------------------------------------------------------- #
class HippoRAG2(Method):
    name = "hipporag2"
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
        "link_top_k": 5,              # kept facts whose entities seed PPR
        "fact_top_k": 20,             # candidate facts retrieved by DPR
        "passage_node_weight": 0.05,  # scales every passage's DPR seed mass
        "filter_facts": True,         # run the DSPy-compiled fact filter
        "max_context_tokens": 2000,
        "openie_max_tokens": 1024,
        "ner_max_tokens": 512,
        "filter_max_tokens": 1024,
        "index_workers": 8,           # threads for per-passage extraction
        "seed": 224,
        # query-time: rank chunks of the top passages instead of whole passages
        # (MultiHop-RAG articles exceed the budget). Not in the index key.
        "chunk_max_tokens": None,     # vanilla's splitter and size, e.g. 100
        "chunk_docs": 20,             # top-scored passages whose chunks compete
        "chunks_per_doc": None,       # chunk mode: at most this many chunks per passage (None = no cap)
        # Passage score. The paper ranks passages by their own PPR node score only;
        # adding the PPR mass of every entity in the passage (our earlier default)
        # favours entity-heavy passages (long lists). True reproduces the old runs.
        "score_via_entities": False,
    }

    def __init__(self, params, llm, embedder, qa_cfg):
        super().__init__({**self.DEFAULTS, **params}, llm, embedder, qa_cfg)
        import tiktoken
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        # reuse v1's per-passage extraction and context building verbatim
        self._v1 = HippoRAG(dict(params), llm, embedder, qa_cfg)

    def index_params(self) -> dict:
        keys = ["synonym_threshold", "exclude_date_synonyms", "exclude_numeric_synonyms",
                "openie_max_tokens", "ner_max_tokens", "seed"]
        return {k: self.params[k] for k in keys}

    # ------------------------------------------------------------------ build
    def build_index(self, passages):
        if not passages:
            raise ValueError("HippoRAG2: empty corpus")
        t0 = time.perf_counter()
        pid_text = {p.pid: (f"{p.title}: {p.text}" if p.title else p.text) for p in passages}

        parse_failures = 0
        results = [None] * len(passages)

        def work(i_p):
            i, p = i_p
            entities, triples, _ = self._v1._extract(pid_text[p.pid])
            return i, p.pid, entities, triples

        workers = max(1, int(self.params["index_workers"]))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, pid, entities, triples in pool.map(work, enumerate(passages)):
                if not entities and not triples:
                    parse_failures += 1
                results[i] = (pid, entities, triples)

        (nodes, node_id, rows, cols, weights, node_pids,
         ent_chunk_count, passage_pairs) = build_graph_v2(results)
        num_relation_edges = len(rows)

        # Synonym edges over entity nodes (shared, char-filtered v1 helper).
        num_synonym_edges = 0
        node_emb = np.zeros((0, 0), dtype=np.float32)
        if nodes:
            node_emb = np.asarray(self.embedder.embed(nodes, phase="index"), dtype=np.float32)
            num_synonym_edges = HippoRAG._add_synonym_edges(
                nodes, node_emb, rows, cols, weights,
                threshold=self.params["synonym_threshold"],
                exclude_dates=self.params["exclude_date_synonyms"],
                exclude_numeric=self.params["exclude_numeric_synonyms"])

        # Facts: one per triple, with entity node ids (-1 if canon not a node).
        facts: list[tuple[str, str, str]] = []
        fact_entities: list[tuple[int, int]] = []
        for _pid, _entities, triples in results:
            for s, r, o in triples:
                facts.append((s, r, o))
                si = node_id.get(canon(s), -1)
                oi = node_id.get(canon(o), -1)
                fact_entities.append((si, oi))
        if facts:
            fact_texts = [" ".join(f) for f in facts]
            fact_emb = np.asarray(self.embedder.embed(fact_texts, phase="index"),
                                  dtype=np.float32)
        else:
            fact_emb = np.zeros((0, 0), dtype=np.float32)

        # Passage embeddings for DPR.
        passage_emb = np.asarray(
            self.embedder.embed([pid_text[p.pid] for p in passages], phase="index"),
            dtype=np.float32)

        stats = {
            "num_passages": len(passages),
            "num_entity_nodes": len(nodes),
            "num_passage_nodes": len(passages),
            "num_facts": len(facts),
            "num_relation_edges": num_relation_edges,
            "num_passage_edges": len(passage_pairs),
            "num_synonym_edges": num_synonym_edges,
            "parse_failures": parse_failures,
            "ner_openie_calls": 2 * len(passages),
            "build_time_s": round(time.perf_counter() - t0, 2),
        }
        return GraphIndex2(
            pids=[p.pid for p in passages], nodes=nodes, node_id=node_id,
            rows=rows, cols=cols, weights=weights, node_pids=node_pids,
            node_emb=node_emb, pid_text=pid_text, ent_chunk_count=ent_chunk_count,
            passage_pairs=passage_pairs, facts=facts, fact_emb=fact_emb,
            fact_entities=fact_entities, passage_emb=passage_emb, stats=stats)

    # ---------------------------------------------------------------- answer
    def answer(self, ex, index: GraphIndex2):
        E = len(index.nodes)
        P = len(index.pids)
        pid_index = {pid: i for i, pid in enumerate(index.pids)}

        q_emb = self.embedder.embed([ex.question])[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        # ---- DPR over passages (always computed; drives passage seeds + fallback)
        dpr = dpr_passages(q_emb, index.passage_emb)

        # ---- candidate facts by dense similarity
        fscores = score_facts(q_emb, index.fact_emb)
        num_candidate_facts = 0
        candidate_facts = []
        cand_order = []  # indices into index.facts for the candidate facts
        if fscores.size:
            order = np.argsort(-fscores)[: self.params["fact_top_k"]]
            cand_order = [int(i) for i in order]
            candidate_facts = [index.facts[i] for i in cand_order]
            num_candidate_facts = len(candidate_facts)

        # ---- fact filter (frozen DSPy-compiled) or top-link_top_k
        used_dpr_fallback = False
        if candidate_facts and self.params["filter_facts"]:
            sys_p, user_p = fact_filter_prompt(ex.question, candidate_facts)
            raw_filter = self.llm.generate(user_p, system=sys_p,
                                           max_tokens=self.params["filter_max_tokens"],
                                           phase="query")
            kept_facts = parse_filtered_facts(raw_filter, candidate_facts)
        else:
            kept_facts = candidate_facts[: self.params["link_top_k"]]

        # map kept facts back to their candidate indices (and thus fact scores)
        fact_to_score = {}
        cand_lookup = {id(f): i for i, f in zip(cand_order, candidate_facts)}
        kept_with_score = []
        for f in kept_facts:
            gi = cand_lookup.get(id(f))
            if gi is None:  # parsed tuple identity differs; match by value
                for ci in cand_order:
                    if index.facts[ci] == tuple(f):
                        gi = ci
                        break
            if gi is None:
                continue
            kept_with_score.append((gi, float(fscores[gi])))
        # keep only the top link_top_k kept facts by fact score
        kept_with_score.sort(key=lambda t: -t[1])
        kept_with_score = kept_with_score[: self.params["link_top_k"]]
        num_facts_kept = len(kept_facts)

        # ---- build the personalization dict over the COMBINED graph
        passage_base = E
        num_nodes = E + P
        # combined edges: entity<->entity plus passage<->entity (weight 1.0)
        rows = list(index.rows)
        cols = list(index.cols)
        weights = list(index.weights)
        for pid, nid in index.passage_pairs:
            pi = pid_index.get(pid)
            if pi is None or not (0 <= nid < E):
                continue
            rows.append(passage_base + pi)
            cols.append(nid)
            weights.append(1.0)

        personalization: dict[int, float] = {}
        # phrase/entity seeds from kept facts, specificity-weighted
        for gi, fscore in kept_with_score:
            si, oi = index.fact_entities[gi]
            for nid in (si, oi):
                if nid is None or nid < 0:
                    continue
                spec = max(1, index.ent_chunk_count.get(nid, 1))
                personalization[nid] = personalization.get(nid, 0.0) + fscore / spec
        # passage seeds: EVERY passage node (§6.2), no dpr>0 guard
        for i in range(P):
            w = float(dpr[i]) * self.params["passage_node_weight"] if dpr.size else 0.0
            node = passage_base + i
            personalization[node] = personalization.get(node, 0.0) + w

        # ---- rank passages
        if not kept_with_score or not any(v > 0 for v in personalization.values()):
            # fallback: pure DPR ranking
            used_dpr_fallback = True
            scores = {index.pids[i]: float(dpr[i]) for i in range(P)} if dpr.size else {}
        else:
            ppr = personalized_pagerank_weighted(
                num_nodes, rows, cols, weights, personalization,
                alpha=self.params["ppr_damping"], max_iter=self.params["ppr_max_iter"],
                tol=self.params["ppr_tol"])
            # entity-node subset routes mass to the passages that contain them
            ent_mass = {nid: m for nid, m in ppr.items() if nid < E}
            via_entities = score_passages(ent_mass, index.node_pids, index.pids)
            add = self.params["score_via_entities"]
            scores = {}
            for i, pid in enumerate(index.pids):
                own = ppr.get(passage_base + i, 0.0)
                scores[pid] = own + (via_entities.get(pid, 0.0) if add else 0.0)

        ranked = sorted(index.pids, key=lambda p: scores.get(p, 0.0), reverse=True)
        top = [p for p in ranked if scores.get(p, 0.0) > 0][: self.params["top_k"]]
        expanded = sorted(p for p, s in scores.items() if s > 0)

        extra = {}
        if self.params["chunk_max_tokens"]:
            context, top, chunks = self._chunk_context(index, ranked, scores, q_emb)
            truncated, extra["retrieved_chunks"] = None, chunks
            # passage ranking before chunk selection, to separate ranking from selection
            extra["ranked_pids"] = [p for p in ranked[:50] if scores.get(p, 0.0) > 0]
        else:
            context, top, truncated = self._v1._build_context(index, top)
        pred, raw = self.generate_answer(ex.question, context or None)
        return {
            "prediction": pred,
            "raw": raw,
            "retrieved_pids": top,
            "retrieved_pids_expanded": expanded,
            "truncated_passage": truncated,
            "num_candidate_facts": num_candidate_facts,
            "num_facts_kept": num_facts_kept,
            "used_dpr_fallback": used_dpr_fallback,
            "context_tokens": len(self.tokenizer.encode(context)) if context else 0,
            **extra,
        }

    def _chunks_of(self, index, pid):
        """(texts, normalized embeddings) of a passage's chunks, cached per passage."""
        from .vanilla_dos_slot import split_text
        cache = self.__dict__.setdefault("_chunk_cache", {})
        if pid not in cache:
            texts = split_text(index.pid_text.get(pid, ""), self.tokenizer,
                               self.params["chunk_max_tokens"])
            emb = np.asarray(self.embedder.embed(texts), dtype=np.float32) if texts else \
                np.zeros((0, 1), dtype=np.float32)
            if emb.size:
                emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
            cache[pid] = (texts, emb)
        return cache[pid]

    def _chunk_context(self, index, ranked, scores, q_emb):
        """Chunks of the top `chunk_docs` passages, scored by cosine to the question plus
        the passage's min-max-normalized HippoRAG 2 score; fill the budget best first."""
        docs = [p for p in ranked if scores.get(p, 0.0) > 0][: self.params["chunk_docs"]]
        if not docs:
            return "", [], []
        ds = np.array([scores[p] for p in docs], dtype=np.float32)
        dn = (ds - ds.min()) / (ds.max() - ds.min()) if ds.max() > ds.min() else np.ones_like(ds)
        q = q_emb / (np.linalg.norm(q_emb) + 1e-12)
        cands = []
        for pid, w in zip(docs, dn):
            texts, emb = self._chunks_of(index, pid)
            if not texts:
                continue
            cos = emb @ q
            cands.extend((float(c) + float(w), pid, i, t) for i, (c, t) in enumerate(zip(cos, texts)))
        cands.sort(key=lambda c: -c[0])
        budget = self.params["max_context_tokens"]
        texts, chosen, used = [], [], 0
        cap, per_doc = self.params["chunks_per_doc"], {}
        for _, pid, pos, t in cands:
            if cap and per_doc.get(pid, 0) >= cap:
                continue
            n = len(self.tokenizer.encode(t))
            if used + n > budget:
                continue
            texts.append(" ".join(t.splitlines()))
            chosen.append([pid, pos])
            per_doc[pid] = per_doc.get(pid, 0) + 1
            used += n
            if budget - used < 20:
                break
        return "\n\n".join(texts), list(dict.fromkeys(p for p, _ in chosen)), chosen
