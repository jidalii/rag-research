"""Offline tests: no API calls. Run with `.venv/bin/python -m pytest -q`."""
from pathlib import Path

import numpy as np
import pytest

from ragbench.datasets import load_dataset
from ragbench.llm import LLMClient, LLMConfig, Usage, UsageTracker
from ragbench.methods.raptor import Raptor, trim_to_last_sentence
from ragbench.methods.simple import LLMOnly
from ragbench.metrics import answer_metrics, retrieval_recall

DEV = Path("datasets/musique/musique_ans_v1.0_dev.jsonl")


class FakeLLM(LLMClient):
    """Echoes a deterministic 'summary'. If `truncate`, always reports hitting
    max_tokens and returns text cut mid-sentence."""

    def __init__(self, truncate=False):
        super().__init__(LLMConfig(label="fake", provider="fake", model="fake"), UsageTracker())
        self.truncate = truncate

    def _generate(self, prompt, system, max_tokens):
        if prompt.startswith("Question:") or "\nQuestion:" in prompt:
            return "Paris", Usage(calls=1, input_tokens=len(prompt) // 4, output_tokens=1), False
        body = prompt.split("\n\n", 1)[-1]
        words = body.split()[:40]
        text = " ".join(words) + ". This is the second sentence of the summary. And then it got cut"
        if self.truncate:
            return text, Usage(calls=1, input_tokens=len(prompt) // 4, output_tokens=max_tokens), True
        return text.rsplit(" And", 1)[0], Usage(calls=1, input_tokens=10, output_tokens=60), False


def test_trim_to_last_sentence():
    assert trim_to_last_sentence("A b c. D e f") == "A b c."
    assert trim_to_last_sentence('He said "hi." Then he') == 'He said "hi."'
    assert trim_to_last_sentence("v1.5 is out. Next") == "v1.5 is out."
    assert trim_to_last_sentence("no terminator at all") == "no terminator at all"


def test_metrics():
    m = answer_metrics("The Eiffel Tower", ["Eiffel Tower"])
    assert m["em"] == 1.0 and m["f1"] == 1.0
    m = answer_metrics("It is the Eiffel Tower in Paris", ["Eiffel Tower"])
    assert m["answer_recall"] == 1.0 and m["f1"] < 1.0 and m["contains"] == 1.0
    assert retrieval_recall(["a", "b"], ["a", "c"]) == 0.5
    assert retrieval_recall(None, ["a"]) is None


@pytest.mark.skipif(not DEV.exists(), reason="run scripts/prepare_data.py musique")
def test_musique_loader_pooled():
    ex, corpus = load_dataset({"name": "musique", "path": str(DEV), "limit": 5}, seed=0)
    assert len(ex) == 5
    assert all(17 <= len(e.passages) <= 20 for e in ex)
    assert all(2 <= len(e.supporting_pids) <= 4 for e in ex)
    assert len(corpus) == len({p.pid for p in corpus}) <= 100
    pids = {p.pid for p in corpus}
    assert all(s in pids for e in ex for s in e.supporting_pids)


def test_llm_only_no_context():
    llm = FakeLLM()
    m = LLMOnly({}, llm, None, {})
    from ragbench.datasets import Example
    out = m.answer(Example("q", "What is the capital of France?", ["Paris"], []), None)
    assert out["prediction"] == "Paris" and out["retrieved_pids"] is None


@pytest.mark.skipif(not DEV.exists(), reason="run scripts/prepare_data.py musique")
@pytest.mark.parametrize("truncate", [False, True])
def test_raptor_builds_and_summaries_end_on_sentence(truncate):
    from ragbench.embeddings import Embedder
    ex, corpus = load_dataset({"name": "musique", "path": str(DEV), "limit": 3}, seed=0)
    llm = FakeLLM(truncate=truncate)
    emb = Embedder({}, llm.tracker)
    m = Raptor({"num_layers": 2}, llm, emb, {})
    idx = m.build_index(corpus)
    layers = idx.stats["nodes_per_layer"]
    assert layers[0] >= len(corpus) and len(layers) >= 2, layers
    summaries = [n.text for l, ns in idx.tree.layer_to_nodes.items() if l > 0 for n in ns]
    assert summaries and all(s.rstrip().endswith(".") for s in summaries), summaries[:3]
    if truncate:
        assert idx.stats["summarizer"]["trimmed"] == len(summaries)
    assert llm.tracker.to_dict()["index"]["calls"] == len(summaries)

    out = m.answer(ex[0], idx)
    assert out["prediction"] == "Paris"
    assert out["context_tokens"] <= m.params["max_context_tokens"]
    assert set(out["retrieved_pids"]) <= set(out["retrieved_pids_expanded"])


# --------------------------------------------------------------------------- #
# HippoRAG (GraphRAG) tests
# --------------------------------------------------------------------------- #
from ragbench.prompts import (openie_prompt, parse_entities, parse_triples,
                              passage_ner_prompt, query_ner_prompt)
from ragbench.methods.hipporag import (HippoRAG, build_graph, canon,
                                       personalized_pagerank, score_passages, GraphIndex)


def test_parse_entities_and_triples_good():
    ner = '{"named_entities": ["Radio City", "India", "Radio City"]}'
    assert parse_entities(ner) == ["Radio City", "India"]  # de-duplicated, order kept
    oie = '{"triples": [["Radio City", "located in", "India"], ["bad", "pair"]]}'
    assert parse_triples(oie) == [("Radio City", "located in", "India")]


def test_parse_oneshot_triples_with_missing_comma():
    # The verbatim HippoRAG one-shot triples have a missing comma after the
    # "English" row; the salvage parser must still recover all 12 triples.
    from ragbench.prompts import _HIPPO_ONESHOT_PASSAGE_TRIPLES
    triples = parse_triples(_HIPPO_ONESHOT_PASSAGE_TRIPLES)
    assert len(triples) == 12
    assert ("Radio City", "located in", "India") in triples


def test_parse_oneshot_entities():
    from ragbench.prompts import _HIPPO_ONESHOT_PASSAGE_ENTITIES
    ents = parse_entities(_HIPPO_ONESHOT_PASSAGE_ENTITIES)
    assert len(ents) == 7 and "PlanetRadiocity.com" in ents


@pytest.mark.parametrize("junk", ["", "unknown", "I cannot help", "{broken", "[1, 2, 3]"])
def test_parse_junk_returns_empty(junk):
    assert parse_entities(junk) == []
    assert parse_triples(junk) == []


def test_prompt_builders_are_single_turn_and_verbatim():
    sys_ner, user_ner = passage_ner_prompt("Some paragraph.")
    assert sys_ner.startswith("Your task is to extract named entities")
    assert "Radio City" in user_ner and "Some paragraph." in user_ner
    sys_oie, user_oie = openie_prompt("Some paragraph.", ["Foo"])
    assert "RDF" in sys_oie and '"Foo"' in user_oie
    sys_q, user_q = query_ner_prompt("Who founded Foo?")
    assert sys_q == "You're a very effective entity extraction system."
    assert "Arthur's Magazine" in user_q and "Who founded Foo?" in user_q


def test_build_graph_merges_shared_entities():
    extractions = [
        ("pid_a", ["Alice", "Paris"], [("Alice", "lives in", "Paris")]),
        ("pid_b", ["Bob", "paris"], [("Bob", "visited", "Paris")]),  # 'paris' canonicalizes
        ("pid_c", ["Lonely"], []),                                    # isolated node
    ]
    nodes, node_id, rows, cols, weights, node_pids = build_graph(extractions)
    assert canon("paris") in node_id and canon("Paris") in node_id
    paris = node_id["paris"]
    assert node_pids[paris] == {"pid_a", "pid_b"}       # merged across passages
    assert node_id["lonely"] in node_pids               # isolated entity still a node
    assert len(rows) == 2                               # two relation edges


def test_personalized_pagerank_and_scoring():
    # chain: A - B - C ; seed on A should rank A highest, then B.
    nodes = ["a", "b", "c"]
    idx = GraphIndex(pids=["p0"], nodes=nodes, node_id={n: i for i, n in enumerate(nodes)},
                     rows=[0, 1], cols=[1, 2], weights=[1.0, 1.0],
                     node_pids={0: {"p0"}, 1: {"p0"}, 2: {"p1"}},
                     node_emb=np.zeros((3, 1), dtype=np.float32), pid_text={})
    ppr = personalized_pagerank(idx, [0], alpha=0.5, max_iter=100, tol=1e-9)
    assert ppr[0] > ppr[1] > ppr[2]
    # empty seeds must not crash
    assert personalized_pagerank(idx, [], alpha=0.5, max_iter=100, tol=1e-9) == {}
    scores = score_passages(ppr, idx.node_pids, ["p0", "p1"])
    assert scores["p0"] > 0 and scores["p1"] > 0


class HippoFakeLLM(LLMClient):
    """Returns canned NER / OpenIE / query-NER JSON so HippoRAG can be built and
    queried offline. Answers 'Paris' to any QA prompt."""

    def __init__(self):
        super().__init__(LLMConfig(label="fake", provider="fake", model="fake"), UsageTracker())

    def _generate(self, prompt, system, max_tokens):
        u = Usage(calls=1, input_tokens=len(prompt) // 4, output_tokens=8)
        if system and system.startswith("Your task is to extract named entities"):
            return '{"named_entities": ["Alice", "Paris", "Alicia"]}', u, False
        if system and "RDF" in system:
            return '{"triples": [["Alice", "lives in", "Paris"]]}', u, False
        if system == "You're a very effective entity extraction system.":
            return '{"named_entities": ["Alice"]}', u, False
        return "Paris", u, False


@pytest.mark.skipif(not DEV.exists(), reason="run scripts/prepare_data.py musique")
def test_hipporag_build_index_and_answer_roundtrip():
    import pickle
    from ragbench.embeddings import Embedder
    ex, corpus = load_dataset({"name": "musique", "path": str(DEV), "limit": 3}, seed=0)
    llm = HippoFakeLLM()
    emb = Embedder({}, llm.tracker)
    # 0.35: this QA-tuned SBERT scores even "Alice"/"Alicia" only ~0.39 cosine,
    # so a low threshold is needed to exercise synonym-edge creation in the test.
    m = HippoRAG({"synonym_threshold": 0.35, "index_workers": 2}, llm, emb, {})
    idx = m.build_index(corpus)

    assert idx.stats["num_nodes"] >= 2
    assert idx.stats["ner_openie_calls"] == 2 * len(corpus)
    # index-phase calls = 2 LLM calls/passage (NER + OpenIE) + 1 batched embedder
    # call for the entity-synonym embeddings (Embedder records calls under "index").
    assert llm.tracker.to_dict()["index"]["calls"] == 2 * len(corpus) + 1
    # "Alice" and "Alicia" embed close together -> at least one synonym edge
    assert idx.stats["num_synonym_edges"] >= 1
    # every node's pids point at real corpus passages
    corpus_pids = {p.pid for p in corpus}
    assert all(pids <= corpus_pids for pids in idx.node_pids.values())
    # picklable
    idx2 = pickle.loads(pickle.dumps(idx))
    assert idx2.nodes == idx.nodes and idx2.stats == idx.stats

    out = m.answer(ex[0], idx)
    assert out["prediction"] == "Paris"
    assert set(out["retrieved_pids"]) <= set(out["retrieved_pids_expanded"])
    assert all(p in corpus_pids for p in out["retrieved_pids"])
    assert out["context_tokens"] <= m.params["max_context_tokens"]


def test_hipporag_answer_no_matching_entities_does_not_crash():
    # Query entities that link to no graph node -> empty seeds -> empty context.
    from ragbench.datasets import Example
    nodes = ["alice", "paris"]
    idx = GraphIndex(pids=["p0"], nodes=nodes, node_id={n: i for i, n in enumerate(nodes)},
                     rows=[0], cols=[1], weights=[1.0],
                     node_pids={0: {"p0"}, 1: {"p0"}},
                     node_emb=np.zeros((0, 0), dtype=np.float32),   # no embeddings -> no linking
                     pid_text={"p0": "Alice: lives in Paris"})
    m = HippoRAG({}, HippoFakeLLM(), None, {})
    out = m.answer(Example("q", "Who?", ["Paris"], []), idx)
    assert out["num_seed_nodes"] == 0
    assert out["retrieved_pids"] == [] and out["prediction"] == "Paris"


# --------------------------------------------------------------------------- #
# HippoRAG 2 fact-filter prompt + parser tests
# --------------------------------------------------------------------------- #
from ragbench.prompts import (fact_filter_prompt, parse_filtered_facts,
                              _FACT_FILTER_SYSTEM, _FACT_FILTER_DEMOS)


def test_fact_filter_prompt_folds_demos_and_input():
    question = "Where does Alice live?"
    facts = [("Alice", "lives in", "Paris"), ("Bob", "visited", "Rome")]
    system, user = fact_filter_prompt(question, facts)
    assert system == _FACT_FILTER_SYSTEM
    # all 10 compiled demo questions are present
    assert len(_FACT_FILTER_DEMOS) == 10
    for demo in _FACT_FILTER_DEMOS:
        assert demo["question"] in user
    # the real question and the serialized candidate facts are present
    assert question in user
    assert '["Alice", "lives in", "Paris"]' in user
    assert '["Bob", "visited", "Rome"]' in user


def test_parse_filtered_facts_recovers_and_matches_back():
    candidates = [("Alice", "lives in", "Paris"), ("Bob", "visited", "Rome"),
                  ("Carol", "works at", "ACME")]
    # well-formed response with whitespace/case variants of two candidates
    raw = ('[[ ## fact_after_filter ## ]]\n'
           '{"fact": [["alice", "lives  in", "paris"], ["BOB", "visited", "ROME"]]}\n\n'
           '[[ ## completed ## ]]')
    kept = parse_filtered_facts(raw, candidates)
    assert kept == [("Alice", "lives in", "Paris"), ("Bob", "visited", "Rome")]


def test_parse_filtered_facts_no_header_uses_whole_text():
    candidates = [("Alice", "lives in", "Paris")]
    raw = '{"fact": [["alice", "lives in", "paris"]]}'
    assert parse_filtered_facts(raw, candidates) == [("Alice", "lives in", "Paris")]


@pytest.mark.parametrize("junk", ["", "unknown", "{broken"])
def test_parse_filtered_facts_junk_returns_empty(junk):
    candidates = [("Alice", "lives in", "Paris")]
    assert parse_filtered_facts(junk, candidates) == []


def test_parse_filtered_facts_empty_candidates():
    raw = '[[ ## fact_after_filter ## ]]\n{"fact": [["a", "b", "c"]]}\n\n[[ ## completed ## ]]'
    assert parse_filtered_facts(raw, []) == []


# --------------------------------------------------------------------------- #
# HippoRAG 2 graph / scoring helpers
# --------------------------------------------------------------------------- #
from ragbench.methods.hipporag2 import (HippoRAG2, build_graph_v2, min_max_normalize,
                                        score_facts, dpr_passages,
                                        personalized_pagerank_weighted)


def test_build_graph_v2_passage_edges_and_chunk_count():
    extractions = [
        ("p0", ["Alice", "Paris"], [("Alice", "lives in", "Paris")]),
        ("p1", ["Bob", "paris"], [("Bob", "visited", "Paris")]),  # shared 'paris'
    ]
    (nodes, node_id, rows, cols, weights, node_pids,
     ecc, pairs) = build_graph_v2(extractions)
    paris = node_id["paris"]
    # shared-entity merge: 'Paris'/'paris' collapse to one node in both passages
    assert node_pids[paris] == {"p0", "p1"}
    assert ecc[paris] == 2
    assert ecc[node_id["alice"]] == 1
    # passage<->entity edges deduped: p0 touches alice+paris, p1 touches bob+paris
    assert ("p0", node_id["alice"]) in pairs
    assert ("p0", paris) in pairs
    assert ("p1", node_id["bob"]) in pairs
    assert ("p1", paris) in pairs
    assert len(pairs) == len(set(pairs)) == 4


def test_min_max_normalize_and_scores():
    assert np.allclose(min_max_normalize(np.array([0.0, 5.0, 10.0])), [0.0, 0.5, 1.0])
    # all-equal -> zeros, empty -> empty
    assert np.allclose(min_max_normalize(np.array([3.0, 3.0, 3.0])), [0.0, 0.0, 0.0])
    assert min_max_normalize(np.array([])).shape == (0,)
    q = np.array([1.0, 0.0], dtype=np.float32)
    fe = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert np.allclose(score_facts(q, fe), [1.0, 0.0])
    assert score_facts(q, np.zeros((0, 0))).shape == (0,)
    # dpr: two passages, one on-axis one orthogonal -> normalized to [1, 0]
    pe = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert np.allclose(dpr_passages(q, pe), [1.0, 0.0])
    assert dpr_passages(q, np.zeros((0, 0))).shape == (0,)


def test_personalized_pagerank_weighted_ranks_and_empty():
    # combined graph: entities 0,1 ; passage node 2 linked to entity 0.
    rows, cols, weights = [0, 2], [1, 0], [1.0, 1.0]
    ppr = personalized_pagerank_weighted(3, rows, cols, weights, {0: 1.0},
                                         alpha=0.5, max_iter=100, tol=1e-9)
    # seeded node 0 keeps the most mass; its neighbours get less
    assert ppr[0] > ppr[1] and ppr[0] > ppr[2]
    # empty / non-positive personalization -> {}
    assert personalized_pagerank_weighted(3, rows, cols, weights, {},
                                          alpha=0.5, max_iter=100, tol=1e-9) == {}
    assert personalized_pagerank_weighted(3, rows, cols, weights, {0: 0.0},
                                          alpha=0.5, max_iter=100, tol=1e-9) == {}


# --------------------------------------------------------------------------- #
# HippoRAG 2 end-to-end (needs the MuSiQue dev file, like the v1/raptor tests)
# --------------------------------------------------------------------------- #
class Hippo2FakeLLM(LLMClient):
    """Canned NER / OpenIE / fact-filter / QA responses so HippoRAG 2 can be built
    and queried offline. The three index/query prompts are distinguished by their
    system string. `keep_nothing` makes the fact filter return an empty list."""

    def __init__(self, keep_nothing=False):
        super().__init__(LLMConfig(label="fake", provider="fake", model="fake"), UsageTracker())
        self.keep_nothing = keep_nothing

    def _generate(self, prompt, system, max_tokens):
        u = Usage(calls=1, input_tokens=len(prompt) // 4, output_tokens=8)
        if system and system.startswith("Your task is to extract named entities"):
            return '{"named_entities": ["Alice", "Paris", "Alicia"]}', u, False
        if system and "RDF" in system:
            return '{"triples": [["Alice", "lives in", "Paris"]]}', u, False
        if system and system.startswith("Your input fields are:"):
            fact = "[]" if self.keep_nothing else '[["Alice", "lives in", "Paris"]]'
            return ('[[ ## fact_after_filter ## ]]\n{"fact": ' + fact +
                    '}\n\n[[ ## completed ## ]]'), u, False
        return "Paris", u, False


@pytest.mark.skipif(not DEV.exists(), reason="run scripts/prepare_data.py musique")
def test_hipporag2_build_index_and_answer_roundtrip():
    import pickle
    from ragbench.embeddings import Embedder
    ex, corpus = load_dataset({"name": "musique", "path": str(DEV), "limit": 3}, seed=0)
    llm = Hippo2FakeLLM()
    emb = Embedder({}, llm.tracker)
    m = HippoRAG2({"synonym_threshold": 0.35, "index_workers": 2}, llm, emb, {})
    idx = m.build_index(corpus)

    # passage nodes + facts exist
    assert idx.stats["num_passage_nodes"] == len(corpus)
    assert idx.stats["num_facts"] >= 1
    assert idx.stats["num_passage_edges"] >= 1
    assert idx.stats["ner_openie_calls"] == 2 * len(corpus)

    # index-phase LLM calls == 2 per passage (NER + OpenIE); the embedder records
    # its own calls under "index": entity-nodes + facts + passages = 3 batches.
    tr = llm.tracker.to_dict()["index"]
    assert tr["calls"] == 2 * len(corpus) + 3

    # picklable round-trip
    idx2 = pickle.loads(pickle.dumps(idx))
    assert idx2.pids == idx.pids and idx2.stats == idx.stats
    assert idx2.facts == idx.facts

    corpus_pids = {p.pid for p in corpus}
    out = m.answer(ex[0], idx)
    assert out["prediction"] == "Paris"
    assert set(out["retrieved_pids"]) <= set(out["retrieved_pids_expanded"])
    assert all(p in corpus_pids for p in out["retrieved_pids"])
    assert out["context_tokens"] <= m.params["max_context_tokens"]
    # facts were kept, and because every passage is seeded, PPR (not DPR) is used
    assert out["num_facts_kept"] >= 1
    assert out["used_dpr_fallback"] is False


@pytest.mark.skipif(not DEV.exists(), reason="run scripts/prepare_data.py musique")
def test_hipporag2_filter_keeps_nothing_falls_back_to_dpr():
    from ragbench.embeddings import Embedder
    ex, corpus = load_dataset({"name": "musique", "path": str(DEV), "limit": 3}, seed=0)
    llm = Hippo2FakeLLM(keep_nothing=True)
    emb = Embedder({}, llm.tracker)
    m = HippoRAG2({"synonym_threshold": 0.35, "index_workers": 2}, llm, emb, {})
    idx = m.build_index(corpus)
    out = m.answer(ex[0], idx)
    assert out["num_facts_kept"] == 0
    assert out["used_dpr_fallback"] is True
    # DPR still returns passages
    assert len(out["retrieved_pids_expanded"]) >= 1
    assert all(p in {p.pid for p in corpus} for p in out["retrieved_pids"])


# --------------------------------------------------------------------------- #
# exclude_date_synonyms ablation (option 1): date-like entities can be made
# ineligible for synonymy. Default off (faithful reproduction).
# --------------------------------------------------------------------------- #
from ragbench.methods.hipporag import _is_date_entity


@pytest.mark.parametrize("s,expected", [
    ("1987", True), ("1422", True), ("2001", True),
    ("3 July 2001", True), ("july 24", True), ("march 1987", True),
    ("21/03/1999", True), ("26 august 1474", True),
    ("Barack Obama", False), ("Radio City", False), ("PlanetRadiocity.com", False),
    ("", False), ("New Media", False),
])
def test_is_date_entity(s, expected):
    assert _is_date_entity(s) is expected


def test_exclude_date_synonyms_drops_date_edges():
    # two near-duplicate dates + two near-duplicate names; force high similarity
    # via hand-built embeddings so the test is deterministic (no model needed).
    nodes = ["1422", "1423", "barack obama", "barack h obama"]
    emb = np.array([
        [1.0, 0.0, 0.0],     # 1422
        [0.99, 0.14, 0.0],   # 1423  (cos ~0.99 with 1422)
        [0.0, 0.0, 1.0],     # barack obama
        [0.0, 0.14, 0.99],   # barack h obama (cos ~0.99 with barack obama)
    ], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    # faithful default: both pairs become synonym edges
    r, c, w = [], [], []
    n_default = HippoRAG._add_synonym_edges(nodes, emb, r, c, w, threshold=0.8)
    assert n_default == 2
    assert (0, 1) in set(zip(r, c))   # date<->date edge present

    # ablation on: the date<->date edge is dropped, the name<->name edge kept
    r2, c2, w2 = [], [], []
    n_excl = HippoRAG._add_synonym_edges(nodes, emb, r2, c2, w2, threshold=0.8,
                                         exclude_dates=True)
    assert n_excl == 1
    edges = set(zip(r2, c2))
    assert (0, 1) not in edges        # 1422<->1423 removed
    assert (2, 3) in edges            # barack obama<->barack h obama kept


def test_exclude_date_synonyms_in_index_params():
    # the flag must be in the cache key so toggling it rebuilds the index
    from ragbench.methods.hipporag2 import HippoRAG2
    for cls in (HippoRAG, HippoRAG2):
        m_off = cls({}, None, None, {})
        m_on = cls({"exclude_date_synonyms": True}, None, None, {})
        assert m_off.index_params()["exclude_date_synonyms"] is False
        assert m_on.index_params()["exclude_date_synonyms"] is True
        assert m_off.index_params() != m_on.index_params()


# --------------------------------------------------------------------------- #
# exclude_numeric_synonyms ablation (superset of dates): omit entities that are
# punctuation+digits only, or have >2 digits. Keep letter entities with <=2 digits.
# --------------------------------------------------------------------------- #
from ragbench.methods.hipporag import _is_numeric_entity


@pytest.mark.parametrize("s,expected", [
    # punctuation + digits only -> omit
    ("2,781,539", True), ("$223,500", True), ("11,659", True), ("48-52", True),
    # more than 2 digits -> omit
    ("base pair 45,464,007", True), ("48.8 c", True), ("1987", True),
    ("119.8 f", True), ("rx j185635", True),
    # letters with <=2 digits -> keep
    ("19th hong kong film awards", False), ("5 x all-star", False), ("u2", False),
    ("top 40", False), ("san josé", False), ("al-qaeda", False), ("barack obama", False),
    ("", False),
])
def test_is_numeric_entity(s, expected):
    assert _is_numeric_entity(s) is expected


def test_exclude_numeric_synonyms_drops_numeric_edges():
    # a numeric pair (>2 digits), a punctuation+digits pair, and a real name pair.
    nodes = ["45,464,007", "45,794,835", "austria-hungary", "austria - hungary"]
    emb = np.array([
        [1.0, 0.0, 0.0],
        [0.99, 0.14, 0.0],    # ~0.99 with the first number
        [0.0, 0.0, 1.0],
        [0.0, 0.14, 0.99],    # ~0.99 with austria-hungary
    ], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    r, c, w = [], [], []
    n_default = HippoRAG._add_synonym_edges(nodes, emb, r, c, w, threshold=0.8)
    assert n_default == 2                       # both pairs linked by default

    r2, c2, w2 = [], [], []
    n_excl = HippoRAG._add_synonym_edges(nodes, emb, r2, c2, w2, threshold=0.8,
                                         exclude_numeric=True)
    assert n_excl == 1
    edges = set(zip(r2, c2))
    assert (0, 1) not in edges                  # numeric pair dropped
    assert (2, 3) in edges                      # real name pair kept


def test_exclude_numeric_synonyms_in_index_params():
    from ragbench.methods.hipporag2 import HippoRAG2
    for cls in (HippoRAG, HippoRAG2):
        off = cls({}, None, None, {}).index_params()
        on = cls({"exclude_numeric_synonyms": True}, None, None, {}).index_params()
        assert off["exclude_numeric_synonyms"] is False
        assert on["exclude_numeric_synonyms"] is True
        assert off != on
