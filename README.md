# RAG Research

How well do RAG approaches handle **multi-hop** questions? Measured by answer F1,
retrieval recall, and token cost (indexing vs. answering).

| Item | Details |
| --- | --- |
| Datasets | MuSiQue (first), MultiHop-RAG (later) |
| Methods | RAPTOR (Jida), GraphRAG (Micah), vanilla / DOS RAG (Shreyansh), LLM only, LLM + full doc |
| LLMs | GPT-4o-mini, DeepSeek V4 Flash, Claude |
| Metrics | F1 / EM / answer recall, retrieval recall, tokens + $ for indexing and for queries |

## Getting started (teammates)

```bash
git clone git@github.com:jidalii/rag-research.git && cd rag-research
uv venv --python 3.11
uv pip install --python .venv/bin/python -e . pytest
cp .env.example .env                                  # add only the API keys you need
.venv/bin/python scripts/prepare_data.py all          # download + verify both datasets
.venv/bin/python -m pytest -q                         # offline tests, no API calls
.venv/bin/python -m ragbench.run configs/smoke_mock.toml   # whole pipeline, mock LLM, free
```

> If another project's virtualenv is active, `uv pip install` writes into *that* one.
> Always pass `--python .venv/bin/python`, or run `deactivate` first.

## Datasets

`scripts/prepare_data.py` downloads each dataset from a pinned source, checks SHA-256
checksums, validates it through the same loaders the experiments use, and writes a
`manifest.json`. Re-running it never downloads again; `--verify` only re-checks.

```bash
.venv/bin/python scripts/prepare_data.py all                    # both datasets (MuSiQue dev)
.venv/bin/python scripts/prepare_data.py musique --splits dev train
.venv/bin/python scripts/prepare_data.py all --verify           # offline integrity check
```

| | MuSiQue (answerable, v1.0) | MultiHop-RAG |
| --- | --- | --- |
| Source | official Google Drive release (StonyBrookNLP/musique) | HF `yixuantt/MultiHopRAG` @ `71ac0d0` |
| Files | `datasets/musique/musique_ans_v1.0_{dev,train}.jsonl` | `datasets/multihop_rag/{corpus.json,MultiHopRAG.json}` |
| Questions | dev 2,417 (2-hop 1,252 / 3-hop 760 / 4-hop 405) | 2,556 (comparison 856, inference 816, temporal 583, null 301) |
| Corpus | 17–20 paragraphs per question (gold + distractors); 21,100 unique in dev | 609 news articles shared by all questions |
| Gold evidence | `is_supporting` paragraphs (one per hop) | `evidence_list` articles, matched by title |
| Retrieval recall | paragraph level | article level |

The MuSiQue test split has no answers, so we use dev. MultiHop-RAG queries have no ids in
the release; the loader assigns `mhr_0000`… by position in the file, so ids are stable.

**Shared question subsets.** To make results comparable across methods and teammates,
everyone runs on the same question ids, committed under `datasets/<name>/subsets/`:

| Subset | MuSiQue | MultiHop-RAG |
| --- | --- | --- |
| `pilot_100.txt` | 100 questions | 100 questions |
| `main_1000.txt` | 1,000 questions | 1,000 questions |

Both are sampled with seed 0 and stratified by question type (MuSiQue `2hop`…`4hop3`,
MultiHop-RAG query type), so small samples keep the full mix. Use one from a config:

```toml
[dataset]
ids_file = "datasets/musique/subsets/pilot_100.txt"
```

Make a new one with `scripts/prepare_data.py musique --verify --subset NAME --n N --seed S`
(add `--exclude-types null_query` to drop MultiHop-RAG's unanswerable queries).

## Running experiments

Each run is described by one YAML file (TOML still works). Each LLM × method arm is one
experiment. The setup and the reasons for it are in `docs/experiment_setup.md`.

```bash
.venv/bin/python -m ragbench.run configs/smoke_mock.yaml                          # offline, free
.venv/bin/python -m ragbench.run configs/experiments/musique_main.yaml --dry-run  # list the arms
.venv/bin/python -m ragbench.run configs/experiments/musique_main.yaml \
    --ids-file datasets/musique/subsets/sample_8.txt --name musique_sample --llm deepseek-flash
.venv/bin/python -m ragbench.judge results/musique_sample                         # judge verdicts
```

| File | Contents |
| --- | --- |
| `configs/common/llms.yaml` | the three LLMs (GPT-4o-mini, DeepSeek V4 Flash, local Qwen3 8B), the embedder, the judge |
| `configs/experiments/musique_main.yaml` | MuSiQue: 17 arms on `main_1000` |
| `configs/experiments/multihop_rag_main.yaml` | MultiHop-RAG: 15 arms on `main_1000` |

Config features:

- `extends: [configs/common/llms.yaml]` merges shared sections first (dicts merge, lists are replaced).
- `sweep: {max_context_tokens: [1000, 2000, 4000]}` on a method expands into arms `name@1k`, `name@2k`, `name@4k`.
- `top_k: null` lets the context budget alone decide how much is retrieved.
- `run.index_llm: deepseek-flash` makes DeepSeek build every RAPTOR/HippoRAG index once; all readers share it.
- `llm_overrides: {qwen3-8b: {num_ctx: 40960}}` adjusts a shared LLM for one experiment.
- A method entry may override `answer_format` / `max_answer_tokens` (e.g. `llm_only_cot`).

**Local Qwen.** `ollama serve` and `ollama pull qwen3:8b` first. Ollama silently cuts prompts
longer than `num_ctx`, so the client refuses a prompt that might not fit (the question is
recorded as failed) instead of answering from a truncated context.

Outputs go to `results/<run.name>/`:

- `<dataset>__<arm>__<llm>/predictions.jsonl`: one line per question: prediction, retrieved passage ids, metrics (F1/EM, retrieval recall, `all_gold_retrieved`, `fact_recall`), `recall_by_hop`, `context_tokens`, `latency_s`, token usage.
- `<dataset>__<arm>__<llm>/judge.jsonl`: judge verdicts, after `ragbench.judge`.
- `summary.json`: means overall and by hop count, question type, gold-retrieved flag and hop position; index/query tokens and $.
- `summary.csv`: one row per experiment; `config.resolved.yaml`: the config after `extends` and `sweep`.

Runs can be resumed: rerunning the same command skips finished questions and retries failed ones. Indexes are cached in `indexes/<dataset>/<method>/<index llm>/`, with a JSON file recording the tokens it took to build them, so index cost is reported even from the cache. If every question of an arm fails with a billing or key error, the remaining arms of that LLM are skipped.

No method gets tools (no web search or code execution). This matters most for the LLM-only baseline.

## Design decisions

**Corpus scope.** Each MuSiQue question ships with up to 20 paragraphs (2–4 gold, the rest distractors), about 2k tokens. An index built over only those paragraphs is tiny. With a 2k-token retrieval budget it returns almost everything, so retrieval recall is close to 1 and says nothing. `corpus = "pooled"` (the default) builds one shared index over the de-duplicated paragraphs of all sampled questions. That gives 1,802 passages for `pilot_100` and 11,774 for `main_1000`, close to HippoRAG's MuSiQue setup. `per_question` is still available for comparison.

**RAPTOR and multi-hop.** RAPTOR is a way of building the index. It retrieves once, with no step-by-step decomposition, so it can run on multi-hop data. Its summary nodes can combine facts from several passages, which is the hypothesis to test.

**Retrieval recall for RAPTOR.** Two numbers are reported:

- `retrieval_recall`: gold passages hit by retrieved *leaf* nodes.
- `retrieval_recall_expanded`: a retrieved summary node also counts every passage beneath it. This is an upper bound and is generous.

**Fixed embeddings.** Claude has no embedding API. All LLMs therefore share one embedding model (upstream RAPTOR's SBERT), so differences between runs come from the LLM (summaries and answers), not from retrieval embeddings.

**Thinking tokens.** DeepSeek V4 Flash thinks by default. The configs set `thinking = false`, as in adaptive-raptor, where the default left RAPTOR summaries empty. Claude Opus 5.5 always thinks and is controlled with `effort`. Thinking tokens are billed as output and are included in the token counts.

## Vanilla RAG and DOS RAG implementation

`ragbench/methods/vanilla_dos_slot.py` has three methods that put the **same retrieved chunks**
in the prompt and differ only in their order. A "document" is one corpus passage: a
paragraph in MuSiQue, a whole article in MultiHop-RAG. For search results
`A8, B2, C5, A3, B1` (best first; letter = document, number = position in it):

| Method | Rule | Prompt order |
| --- | --- | --- |
| `vanilla_rag` | Similarity to the question | `A8 B2 C5 A3 B1` |
| `dos_rag` | Group by document, best chunk's document first, reading order inside | `A3 A8 B1 B2 C5` |
| `slot_rag` | Each document keeps its positions; its chunks fill them in reading order | `A3 B1 C5 A8 B2` |

DOS RAG ([Laitenberger et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1656/))
was published for questions over one long document. Our datasets search many documents
with no original order between them, so "best chunk first" is a rule we chose. In MuSiQue,
reading order is only restored inside each short paragraph (`idx` is the position in the
question's shuffled list, not a source order). `slot_rag` applies reading order without
grouping documents.

1. **Chunks come from the original DOS RAG splitter** (`split_text` in the same file)
   on `title: text`, up to about 100 tokens. It splits into sentences with NLTK and keeps
   punctuation. A few chunks go over the limit, when a long stretch has no `,;:` to split on.
   One fix: upstream can emit such a stretch ahead of the sentences before it, which breaks
   reading order. These chunks differ from RAPTOR's leaves, so a comparison with RAPTOR
   also includes the difference in chunking. NLTK's sentence data downloads on first use.
2. **Same retrieval limits as RAPTOR:** `top_k=10`, `max_context_tokens=2000`.
3. **Retrieval recall** counts only documents with a chunk in the prompt.
4. Each prediction also records `retrieved_chunks` (prompt order) and `differs_from_vanilla`.

Free checks: `configs/smoke_mock.toml` (MuSiQue) and `configs/smoke_mock_multihop.toml`.

## RAPTOR implementation

`raptor/` is upstream RAPTOR copied verbatim (commit `7da1d48`, see `raptor/UPSTREAM.md`), following the same approach as adaptive-raptor. The adapters live in `ragbench/methods/raptor.py`. The upstream code is used for UMAP+GMM clustering, recursive summarization, `Tree`, and `TreeRetriever` (collapsed tree: `top_k=10`, `max_context_tokens=2000`). Differences from upstream:

1. **Summaries never stop mid-sentence.** Upstream passes `summarization_length=100` as a hard `max_tokens`, which cuts summaries off. Here the length goes into the prompt ("at most about N words, end with a complete sentence") and `max_tokens` gets 4× headroom. If the model still hits the limit, the text is trimmed back to its last complete sentence; if nothing can be trimmed, the call is retried once with twice the budget. Counts are in `index_stats.summarizer`. Set `summary_prompt = "upstream"` to use the original prompt word for word.
2. Leaves are split per passage (upstream `split_text`, 100 tokens), so each leaf maps to its source passage and retrieval recall can be computed.
3. Summaries can be generated by any provider, and their tokens are counted.
4. UMAP is seeded so trees can be reproduced.

## HippoRAG implementation

`ragbench/methods/hipporag.py` is HippoRAG (Gutiérrez et al., NeurIPS 2024;
[arXiv:2405.14831](https://arxiv.org/abs/2405.14831)), the `graphrag` family's
single-step graph retriever. Indexing runs per-passage OpenIE (named-entity
recognition, then relation-triple extraction) to build one entity knowledge graph
over the pooled corpus; answering extracts the question's entities, links them to
graph nodes, runs Personalized PageRank (PPR) seeded on those nodes, and scores
each passage by the PPR mass of the entities it contains. The top-k passages are
the answer context. The verbatim v1 HippoRAG prompts (OSU-NLP-Group/HippoRAG,
`legacy` branch) live in `ragbench/prompts.py`. Choices made for this benchmark:

1. **Single-turn prompts.** Upstream sends NER / OpenIE / query-NER as a multi-turn
   chat (system + a one-shot human/AI exchange + the real input). `ragbench`'s
   `LLMClient` is single-turn, so the one-shot example is folded into the one user
   string; the system instruction and example content are kept word for word.
2. **Tolerant JSON parsing.** `parse_entities` / `parse_triples` try strict
   `json.loads`, then salvage the first JSON object/array (fixing trailing and
   missing commas — the upstream one-shot triples example itself omits one comma),
   then return `[]`. A passage that yields nothing is counted in
   `index_stats.parse_failures` and simply contributes no graph structure, so the
   mock LLM runs the whole pipeline without crashing.
3. **PPR via NetworkX.** `nx.pagerank(alpha=ppr_damping, personalization=seeds)`
   rather than upstream's igraph. The graph is rebuilt from stored edge lists at
   query time (small, stable pickle); `answer()` holds no shared mutable state.
4. **Synonym edges.** Entity strings are embedded with the shared embedder and
   linked above `synonym_threshold` (cosine). Note the QA-tuned SBERT scores even
   near-duplicate names fairly low, so tune this per corpus. Counts are in
   `index_stats.num_synonym_edges`.
5. **Retrieval recall is paragraph-level.** Every entity records the `pid`s it came
   from, so `retrieved_pids` are the top-k scored passages and
   `retrieved_pids_expanded` is every passage touched by a non-zero-mass entity
   (the looser upper bound, like RAPTOR's expanded recall).

Params (defaults): `synonym_threshold=0.8`, `top_k=10`, `ppr_damping=0.5`,
`ppr_max_iter=100`, `ppr_tol=1e-6`, `link_top_k=1`, `max_context_tokens=2000`.
Only `synonym_threshold`, `ner_max_tokens`, `openie_max_tokens` and `seed` affect
the index (the cache key). Not yet implemented: HippoRAG's node-specificity (IDF)
weighting and IRCoT-style multi-step retrieval.

## HippoRAG 2

`ragbench/methods/hipporag2.py` is HippoRAG 2 (Gutiérrez et al., 2025;
[arXiv:2502.14802](https://arxiv.org/abs/2502.14802)), method `hipporag2`. It
reuses v1's per-passage OpenIE extraction (`HippoRAG._extract`), entity graph
(`build_graph`), synonymy (`HippoRAG._add_synonym_edges`) and context builder
(`HippoRAG._build_context`), and adds the pieces that make HippoRAG 2 retrieve
better:

1. **Passage nodes + passage↔entity edges.** The graph keeps the v1 entity nodes
   and relation/synonym edges, and adds one node per corpus passage. A passage
   connects to every entity that appears in its NER list or as the subject/object
   of one of its triples (edge weight 1.0, deduped). The passage nodes are added to
   the combined graph at query time.
2. **Dense fact retrieval + a frozen DSPy-compiled fact filter.** Each triple is a
   "fact"; facts are embedded and the top `fact_top_k` by cosine similarity to the
   question become candidates. Those candidates go through a fact filter whose
   prompt is the **already-compiled** DSPy artifact from the upstream repo
   (`src/hipporag/prompts/filter_default_prompt.py`): a system instruction with an
   embedded JSON schema note plus 10 few-shot demos, reproduced verbatim in
   `ragbench/prompts.py`. It is **not fine-tuned at runtime** — the authors compiled
   it offline (for Llama-3.3-70B) and we replay it verbatim on our LLMs. The reply
   is parsed by splitting on the `[[ ## field ## ]]` headers (replicating
   `rerank.DSPyFilter.parse_filter`) and mapping each returned fact back to its
   closest candidate tuple with `difflib`, so case/whitespace drift still resolves
   to the original triple (`parse_filtered_facts`). With `filter_facts=False` the
   top `link_top_k` candidates are kept instead.
3. **PPR seeded by facts *and* every passage.** The surviving facts' subject/object
   entity nodes seed PPR, weighted by `fact_score / entity_chunk_count` (specificity
   weighting: an entity in many passages gets less seed mass). Then, per the paper
   (§6.2, "all passage nodes are also taken as seed nodes"), **every** passage node
   is seeded with its normalized DPR similarity to the question scaled by
   `passage_node_weight` — there is no `dpr > 0` guard, so only the single
   global-minimum passage (sent to exactly 0 by min-max normalization) is unseeded,
   matching upstream. Fact-entity seeds and passage seeds form one personalization
   vector; PPR runs over the combined entity+passage graph.
4. **Passage scoring.** A passage's score is the PPR mass on its own passage node
   plus the mass routed through the entities it contains (v1's `score_passages` on
   the entity-node subset of the PPR result). The top-k become context;
   `retrieved_pids` are those placed in context, `retrieved_pids_expanded` is every
   positively-ranked passage.
5. **DPR fallback.** If the filter keeps no facts (or the personalization ends up
   with no positive mass), retrieval falls back to pure DPR ranking of passages and
   `used_dpr_fallback=True`. Because all passages are seeded whenever there is a
   query embedding, the fact-present path essentially never hits the empty-
   personalization case; the no-kept-facts fallback is what normally triggers.

Diagnostics per question: `num_candidate_facts`, `num_facts_kept`,
`used_dpr_fallback`, `context_tokens`, plus the shared `retrieval_recall` /
`retrieval_recall_expanded`.

Params (defaults): `synonym_threshold=0.8`, `top_k=10`, `ppr_damping=0.5`,
`ppr_max_iter=100`, `ppr_tol=1e-6`, `link_top_k=5`, `fact_top_k=20`,
`passage_node_weight=0.05`, `filter_facts=True`, `max_context_tokens=2000`,
`filter_max_tokens=1024`. Only `synonym_threshold`, `ner_max_tokens`,
`openie_max_tokens` and `seed` affect the index (the cache key).

**Faithfulness caveats.** (a) **One shared SBERT embedder** serves fact-DPR,
passage-DPR and synonymy; upstream uses stronger and distinct retrievers, so
absolute retrieval quality here is a lower bound. (b) **PPR via NetworkX** rather
than upstream's igraph (same alpha/personalization semantics). (c) **Synonymy keeps
upstream's only entity filter** — an entity whose alphanumeric form is ≤2 characters
never participates — so date↔date and number↔number synonym edges are *reproduced,
not fixed*; this is a known upstream noise source we match rather than patch.

## Adding a method (GraphRAG, vanilla RAG, ...)

Every method gets the same questions, corpus, QA prompt, metrics and token accounting
from the runner; a method only decides **how to index** and **what context to retrieve**.

**1. Write the class** in `ragbench/methods/<your_method>.py`. A minimal vanilla RAG:

```python
import numpy as np
from .base import Method


class VanillaRAG(Method):
    name = "vanilla_rag"
    needs_index = True        # runner calls build_index() and caches the result
    uses_embedder = True      # runner passes the shared embedder as self.embedder

    def build_index(self, passages):
        # passages: list[Passage(pid, title, text)], already de-duplicated.
        # LLM calls made here must use phase="index" (e.g. GraphRAG entity extraction):
        #   self.llm.generate(prompt, system=..., max_tokens=..., phase="index")
        texts = [f"{p.title}: {p.text}" for p in passages]
        return {"pids": [p.pid for p in passages], "texts": texts,
                "emb": self.embedder.embed(texts)}           # must be picklable

    def answer(self, ex, index):
        q = self.embedder.embed([ex.question])[0]
        top = np.argsort(-(index["emb"] @ q))[: self.params.get("top_k", 5)]
        context = "\n\n".join(index["texts"][i] for i in top)
        pred, raw = self.generate_answer(ex.question, context)  # shared prompt, phase="query"
        return {
            "prediction": pred,
            "raw": raw,
            "retrieved_pids": [index["pids"][i] for i in top],  # -> retrieval_recall
        }
```

**2. Register it** in `ragbench/methods/__init__.py`:

```python
from .vanilla_rag import VanillaRAG
REGISTRY[VanillaRAG.name] = VanillaRAG
```

**3. Add it to a config.** Every key except `name`, `label` and `corpus` arrives in
`self.params`:

```toml
[[methods]]
name = "vanilla_rag"
top_k = 5
# label = "vanilla_rag_k10"   # optional: run several variants of one method
# corpus = "per_question"     # optional: override dataset.corpus for this method
```

**4. Test it for free, then for real.** Add it to `configs/smoke_mock.toml` and run that
(mock LLM, no keys), then `configs/musique_smoke.toml --llm gpt-4o-mini` (3 questions).

**Rules that keep results comparable**

- Make every LLM call through `self.llm` (`generate`, or `complete` to also get a
  truncation flag), with `phase="index"` while indexing and `phase="query"` when
  answering. Calling a provider SDK directly bypasses token and $ accounting.
- Produce the final answer with `self.generate_answer(question, context)` so all methods
  share one QA prompt and answer format.
- Return `retrieved_pids` as corpus `Passage.pid` values. If your retrieval units are
  smaller (chunks) or derived (summaries, graph communities), map them back to source
  passages; you can also return `retrieved_pids_expanded` for a looser variant, as RAPTOR
  does.
- Put every parameter that changes the index in `index_params()` (defaults to all params)
  so cached indexes are rebuilt when it changes.
- Use `self.embedder` rather than your own embedding model, unless the method requires
  one; if so, say so in the results.
- Methods are called from several threads (`run.max_workers`); keep `answer()` free of
  shared mutable state.

## Layout

```text
ragbench/
  run.py          CLI + runner (TOML -> experiments, resume, index cache, summaries)
  llm.py          OpenAI / DeepSeek / Anthropic / mock adapters + token accounting
  datasets.py     MuSiQue + MultiHop-RAG loaders -> (examples, corpus)
  metrics.py      EM / F1 / answer recall / retrieval recall
  embeddings.py   local SBERT or OpenAI embeddings
  prompts.py      shared QA prompts
  methods/        llm_only, full_context, raptor, vanilla_rag, dos_rag, slot_rag
raptor/           vendored upstream RAPTOR (do not edit)
configs/          experiment TOMLs
scripts/          prepare_data.py (download, verify, subsets)
tests/            offline tests
```
