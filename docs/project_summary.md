# Structure versus Simplicity in Multi-hop Retrieval-Augmented Generation

## Experimental Setting

**Datasets.** We evaluate on two corpus-level multi-hop benchmarks:
- MuSiQue: 1,000 questions (`main_1000`).
- MultiHop-RAG: 882 answerable questions; `null_query` items are excluded.

We also report single-document results on QASPER and NarrativeQA from our earlier (midterm) study.

**Readers.**
- DeepSeek V4 Flash (temperature 0) is the primary reader.
- GPT-4o-mini reads the identical retrieved contexts.
- Qwen3-8B reads a 300-question MuSiQue subset.

**Scoring and budget.** An LLM judge (DeepSeek Flash, binary CORRECT/INCORRECT) scores answers, using the same prompt for every reader. *Budget* is the number of retrieved tokens (cl100k) given to the reader.

**Statistics.**
- All comparisons are paired by question.
- Each difference is reported with a 95% bootstrap confidence interval (2,000 resamples).
- For the two families of confirmatory comparisons (§3.1), we also report two-sided paired sign-flip permutation tests (20,000 permutations) with Holm–Bonferroni correction.
- All other comparisons are uncorrected and labelled exploratory.
- The confirmatory families were designated after the experiments were run. They are not preregistered, and we chose them as the comparisons that directly test our main research questions.

---

## 1. Problem and Motivation

Multi-hop questions require the reader to compose facts drawn from several passages, where each fact is located through the previous one:

> *"Where does the body of water by the city home to the Juicy Lucy meet the Ohio River?"*
> Juicy Lucy → **Minneapolis** → **Mississippi River** → **Cairo, Illinois**

Retrieval by similarity to the question is poorly suited to this structure: the bridge entities of later hops do not occur in the question, so the passages that describe them are seldom retrieved.

Structured retrievers target this limitation, and each reports gains over vanilla RAG:
- graph-based retrieval with Personalized PageRank (HippoRAG, HippoRAG 2);
- hierarchical summary trees (RAPTOR);
- question-adaptive routing (METIS).

We identify five gaps in how these methods are typically evaluated:

1. **The context budget is rarely controlled.** A structured method may give the reader more or different tokens, so its effect cannot be separated from that of additional context.
2. **The baseline is weak.** DOS RAG retrieves the same chunks as vanilla RAG but orders and groups them by source document. It is inexpensive and stronger than vanilla RAG, yet seldom included as a baseline.
3. **Evaluations use a single reader.** Whether the ranking of methods holds across reader models is unknown.
4. **Retrieval failures and reading failures are not distinguished.** End-to-end accuracy does not reveal which component is the bottleneck.
5. **Adaptive routers are not compared with the best fixed configuration at equal cost,** including the cost of profiling each question.

The question has practical weight. On MuSiQue at a 4k budget, HippoRAG 2 costs $5.28 per 1,000 questions including one-time indexing, against $0.60 for DOS RAG. If simple retrieval matches structured retrieval under a controlled budget, the additional cost is unjustified.

---

## 2. Approach and Contributions

We developed **ragbench**, an evaluation harness that runs every method under an identical reader-context budget (1k, 2k or 4k), reader prompt and judge.

```
question ─► retriever ─► top passages truncated to B tokens ─► reader LLM ─► answer ─► LLM judge
              │                                                    │
              ├ vanilla RAG / DOS RAG (dense similarity)           ├ DeepSeek V4 Flash (primary)
              ├ slot RAG (document order, no grouping)             ├ GPT-4o-mini
              ├ RAPTOR (leaf-only / collapsed / summary-only)      └ Qwen3-8B (300-question subset)
              ├ HippoRAG v1 (original and corrected query side)
              ├ HippoRAG 2 (knowledge graph + passage nodes, PPR)
              └ METIS-style question-profile router over 9 RAPTOR configurations

Reference conditions (use gold annotations; not deployable):
  closed book (± chain-of-thought); oracle decomposition (gold intermediate answers, no passages);
  the question's own paragraph set ("full context"); gold passages only
```

**Contributions**

1. **A controlled, multi-reader comparison.**
   - Seven retrieval methods, a learned router and five reference conditions.
   - Two datasets, three budgets and three readers.
   - Every claim rests on paired tests, and claims about reader dependence rest on a paired interaction statistic.
2. **Two well-supported negative results.**
   - Question-profile routing does not outperform a fixed policy at equal cost.
   - RAPTOR's summary layer does not improve accuracy over retrieving its leaves alone.
3. **Evidence that structured retrieval is not uniformly beneficial and that its value depends on the reader.**
   - Only HippoRAG 2 outperforms DOS RAG, and only on MuSiQue.
   - The relative standing of HippoRAG v1 changes significantly between readers.
4. **A measurement of reproduction sensitivity.**
   - Query-time corrections to HippoRAG v1 and a chunk-selection correction to HippoRAG 2 change accuracy by 2–6 points, which is comparable to differences between methods.
   - We report both the original and the corrected variants throughout.
5. **Diagnostics that separate retrieval from reading.**
   - Reference conditions that intervene on the context (gold passages, gold intermediate answers).
   - A failure taxonomy and per-hop recall.
   - A cost–accuracy frontier.

---

## 3. Results

### 3.1 Confirmatory comparisons (Holm-corrected)

**Family A: each method versus DOS RAG at 4k, DeepSeek reader, both datasets (m = 10).** Each entry gives the difference in points; Holm-adjusted *p* in parentheses.

| Method − DOS RAG @4k | MuSiQue | MultiHop-RAG |
|---|---|---|
| Vanilla RAG | −2.5 (.085) | +0.6 (.77) |
| RAPTOR | −1.1 (.77) | +1.4 (.66) |
| HippoRAG v1 | **−5.3 (.017)** | **−10.2 (<.001)** |
| HippoRAG v1, corrected | −2.9 (.44) | **−5.4 (<.001)** |
| HippoRAG 2 (as specified, no cap) | +3.4 (.086) | −1.5 (.66) |

When the family is extended to 1k and 4k (m = 20), two more results survive correction:
- HippoRAG 2 on MuSiQue at 1k: **+5.5, *p*_Holm = .002**.
- HippoRAG 2 (no cap) on MultiHop-RAG at 1k: **−7.7, *p*_Holm = .001**.

**Family B: reader interaction, (method − DOS)\_GPT-4o-mini − (method − DOS)\_DeepSeek (m = 24).** The family covers four methods, three budgets and two datasets. Comparisons that survive correction:
- HippoRAG v1 on MuSiQue at 1k, 2k and 4k: **+6.5, +9.4, +7.6** (*p*_Holm = .011, .001, .004).
- Corrected HippoRAG v1 on MuSiQue at 2k: **+8.3** (*p*_Holm = .001).
- No interaction on MultiHop-RAG and none for RAPTOR or vanilla RAG survives.

### 3.2 Main results (DeepSeek reader, judge accuracy)

| Condition | MuSiQue 1k | 2k | 4k | MultiHop-RAG 4k |
|---|---|---|---|---|
| Closed book | .197 | | | .753 |
| Closed book + CoT | .379 | | | |
| Vanilla RAG | | | .502 | .853 |
| **DOS RAG** | .434 | .498 | **.527** | .847 |
| Slot RAG | | | .510 | |
| RAPTOR (collapsed) | | | .516 | .861 |
| HippoRAG v1 (original / corrected) | | | .474 / .498 | .745 / .793 |
| HippoRAG 2 (no cap / per-article cap†) | .489 | .517 | .561 | .832 / .848 |
| ✱ Oracle decomposition | | | .478 | |
| ✱ Question's paragraph set (MuSiQue mean 2,411 tokens; MultiHop-RAG ≈ 32k) | | | .677 | .857 |
| ✱ Gold passages only (MuSiQue mean 348 tokens) | | | .815 | |

- ✱ Uses gold annotations; not deployable.
- † The per-article cap was introduced after the uncapped results were observed (§5).
- Blank cells were not evaluated or are not reported here.

### 3.3 Findings

We order the findings by the strength of their support.

**Finding 1 — Retrieval quality is the principal bottleneck on MuSiQue.**
- Intervening on the context with the reader held fixed, accuracy rises from .197 (closed book) to .527 (DOS RAG, 4k) and to .815 (gold passages only).
- The 28.8-point gap between DOS RAG and gold passages is significant (*p* < .001). It exceeds every difference between deployable retrievers by a factor of five or more.
- Supporting evidence, which is correlational and possibly confounded by question difficulty:
  - Accuracy is .692 when all gold passages are retrieved and .398 otherwise.
  - 26.1% of all questions are answered incorrectly while a later-hop gold passage is missing.

**Finding 2 — Question-profile routing does not outperform a fixed policy at equal cost.**
- Against a fixed policy selected on a held-out fold, the in-domain router R2 differs by −1.6 points [−3.5, +0.4] on MuSiQue and −1.4 [−3.2, +0.4] on MultiHop-RAG.
- Routers transferred from QASPER are significantly worse on both datasets (−3.5 to −12.1 points).
- The routers collapse to near-constant behavior: 94% of MuSiQue questions receive the same profile.
- The midterm study shows the same pattern on QASPER (−4.0 F1 [−5.8, −2.3]).
- The result concerns the profiles and predictors studied here, not adaptive retrieval in general. A per-question oracle choice would reach 92.7% on MultiHop-RAG, so headroom exists.

**Finding 3 — RAPTOR's summary layer does not improve accuracy.**
- On MuSiQue, leaf-only retrieval is significantly more accurate than collapsed retrieval: +3.1 [+1.2, +5.0] at 400 tokens and +2.4 [+0.1, +4.7] at 2,000 tokens.
- On MultiHop-RAG, no difference is significant.
- Summary nodes occupy 14–18% of the collapsed 2k context without benefit, and summary-only retrieval is far worse (−22.6 points on MuSiQue).
- Repairing truncated summaries (truncation 94% → 3%) does not change the outcome on QASPER (+1.0 F1 [−0.7, +2.5]).
- RAPTOR is statistically indistinguishable from DOS RAG in Family A.

**Finding 4 — Structured retrieval is not uniformly beneficial.**
- In the confirmatory family, no structured method significantly outperforms DOS RAG at 4k after correction.
- HippoRAG v1 is significantly worse on both datasets.
- HippoRAG 2 shows the only positive effects:
  - +5.5 points at 1k on MuSiQue survives correction.
  - +3.4 at 4k is nominally significant (95% CI [+0.7, +6.1]) but does not survive correction (*p*_Holm = .086).
- HippoRAG 2 attains higher later-hop recall than DOS RAG (64.1% vs. 61.4%), consistent with its design. Without ablations, we cannot attribute its advantage to the graph component.

**Finding 5 — The relative standing of HippoRAG v1 depends on the reader.**
- On MuSiQue, HippoRAG v1 is significantly worse than DOS RAG under DeepSeek (−5.3 at 4k), but indistinguishable from it under GPT-4o-mini (+2.3).
- The paired interaction survives correction at all three budgets (+6.5 to +9.4 points).
- The interaction reflects a reduced deficit, not an advantage: under GPT-4o-mini no structured method outperforms DOS RAG.
- With only two fully evaluated readers, which differ in family as well as capability, we do not claim a trend with reader strength. We claim only that method rankings are not invariant to the reader.

**Finding 6 — Larger budgets help on MuSiQue but not on MultiHop-RAG.**
- Increasing the DOS RAG budget from 1k to 4k adds 9.3 points on MuSiQue (*p* < .001) and 4.5 points under GPT-4o-mini.
- The gain on MultiHop-RAG is negligible: +0.2 [−1.6, +1.9].
- For Qwen3-8B, accuracy declines from .267 to .240 (exploratory).

**Finding 7 — Completeness of evidence, not context length, drives gains from larger contexts.**
- The question's paragraph set averages only 2,411 tokens, fewer than DOS RAG at 4k, yet exceeds it by 15.0 points because it contains every gold passage.
- Adding the paragraph set's distractors to the gold passages lowers accuracy from .815 to .677.
- Weaker readers are more affected:
  - For Qwen3-8B, accuracy falls from .663 to .39.
  - For GPT-4o-mini on MultiHop-RAG, a 32k-token context (.759) underperforms 4k retrieval (.789).

**Finding 8 — Reading remains imperfect even with complete evidence.**
- Given gold passages only, DeepSeek answers 18.5% of MuSiQue questions incorrectly.
- In 5.2% of questions it answers with an intermediate entity (7.9% for GPT-4o-mini).
- Supplying the gold answers to all earlier hops without passages (oracle decomposition) yields .478, 4.9 points below DOS RAG. Knowing the intermediate answers is insufficient, and the final hop must be read from text.

**Finding 9 — Implementation details matter as much as the choice of method.**
- Query-time corrections to HippoRAG v1 change accuracy by +2.4 (MuSiQue) and +4.8 (MultiHop-RAG) points.
- On MultiHop-RAG, a per-article cap on HippoRAG 2 changes accuracy by +5.6 (1k) and +4.3 (2k) points.
- These effects are comparable to between-method differences, and they bear on how reproduction results should be read (§5).

**Finding 10 — MultiHop-RAG discriminates poorly between methods.**
- Closed-book accuracy is .753 (.856 on inference questions).
- All functioning retrievers lie within 84–86%.
- Accuracy is nearly identical whether or not all annotated evidence is retrieved (.847 vs. .845).
- Differences between methods appear only on comparison and temporal questions (exploratory).

**Finding 11 — Cost and accuracy are weakly coupled.**
- On MuSiQue at 4k, HippoRAG 2 costs 8.7× DOS RAG with indexing amortized over 1,000 questions, or 1.8× at query time, for +3.4 points.
- On MultiHop-RAG, a 32k-token context costs more than 10× as much as 1k DOS RAG for similar accuracy (.857 vs. .845).

---

## 4. Research Questions and Outcomes

| Research question / hypothesis | Outcome | Evidence |
|---|---|---|
| **RQ1 / H1.** At a matched budget, each structured retriever is more accurate than DOS RAG. | **Not supported as stated**; HippoRAG 2 on MuSiQue is the sole partial exception | F4; Family A |
| **RQ2 / H2.** RAPTOR collapsed retrieval beats leaf-only retrieval over the same tree. | **Not supported**; leaf-only is better on MuSiQue | F3 |
| **RQ3 / H3a.** A larger budget increases accuracy. | **Supported on MuSiQue** (+9.3 points, *p* < .001; replicated under GPT-4o-mini, +4.5). On MultiHop-RAG the effect is precisely zero (+0.2 [−1.6, +1.9]), consistent with its saturation (closed-book accuracy .753) | F6, F10 |
| **RQ3 / H3b.** Grouping by source document improves over controls. | **Supported on MuSiQue at 4k**: DOS − vanilla +2.5 [+0.5, +4.4] (*p*_Holm = .085); DOS − slot +1.7 [0.0, +3.3] | F4 |
| **RQ4 / H4.** A question-profile router outperforms fixed policies at matched cost. | **Not supported** | F2 |
| **RQ5.** How does accuracy depend on coverage of annotated evidence? | **Strongly on MuSiQue** | F1, F10 |
| **RQ6.** When does additional context help? | **When it completes the evidence; distractors hurt, more so for weaker readers** | F7 |
| **RQ7.** Do conclusions change with the reader? | **Partially**: budget and baseline results hold, but the relative standing of HippoRAG v1 and the benefit of chain-of-thought change | F5, F8 |

**Additional evidence for RQ7.**
- *Chain-of-thought.* The share of the closed-book-to-gold gap recovered by chain-of-thought is ≈0% for Qwen3-8B, 12% for GPT-4o-mini and 29% for DeepSeek. The gain for GPT-4o-mini is 11.0 points smaller than for DeepSeek (paired, significant).
- *Error composition.* Among incorrect answers under DOS RAG at 4k, the share with missing gold evidence is:
  - MuSiQue: 71.5% (DeepSeek) vs. 67.1% (GPT-4o-mini); difference +4.4 [−1.2, +9.9].
  - MultiHop-RAG: 23.7% vs. 17.7%; difference +6.0 [−3.5, +15.3].

  The direction is consistent, but neither difference is significant.

---

## 5. Threats to Validity

### Internal validity

**Judge validity.**
- Answers are scored by an LLM judge that has not been validated against human labels. The judge also belongs to the same model family as the primary reader, which may favor that reader's phrasing.
- The 96.6% figure measures the judge's self-consistency (agreement on 18,494 identical question–answer pairs), not its accuracy. It implies about 3% noise per verdict.
- Noise that affects all conditions equally is absorbed by the paired intervals. A bias that differs by reader would not be, and it could inflate or deflate the Family B interactions.
- *Planned mitigation:* human annotation of about 200 questions, with agreement reported separately for each reader.

**Post-hoc corrections.**
- The per-article cap for HippoRAG 2 on MultiHop-RAG and the query-time corrections to HippoRAG v1 were introduced after we observed results.
- To limit the resulting bias:
  - We report the uncapped and original variants alongside the corrected ones.
  - Family A uses HippoRAG 2 as specified (no cap).
  - All conclusions about the capped variant are labelled exploratory.

**Unequal tuning effort.**
- Debugging effort was concentrated on the graph-based methods.
- DOS RAG and RAPTOR were run with default settings, which may favor or disadvantage them unevenly.

**Reproduction fidelity.**
- Our HippoRAG and RAPTOR implementations are reproductions.
- Finding 9 shows that implementation details shift accuracy by amounts comparable to differences between methods. The inferior performance of HippoRAG v1 may therefore partly reflect our reproduction rather than the method.
- *Planned mitigation:* compare against the numbers reported in the original papers on overlapping settings.

**Correlational diagnostics.**
- The comparison between questions with complete and incomplete evidence, and the failure taxonomy, are confounded by question difficulty.
- Our causal claims about the retrieval bottleneck rest only on reference conditions that intervene on the context (gold passages, gold intermediate answers).
- The rules that detect "intermediate entity" answers and abstentions are text-based heuristics and can misclassify.

**Single run.**
- Each condition was run once.
- Index construction (RAPTOR clustering, OpenIE for HippoRAG) is stochastic, and its run-to-run variance is unmeasured. Differences of about 3 points may fall within it.

### Statistical conclusion validity

**Choice of confirmatory families.**
- The two confirmatory families were designated after the experiments were run, not preregistered.
- All other comparisons, including per-type and per-hop splits, are uncorrected and exploratory.

**Subgroup sizes.**
- Several subgroups are small: 26 four-hop (type 2) questions and 39 four-hop (type 3) questions.
- The Qwen3-8B evaluation covers 300 questions without significance testing, and its RAPTOR run completed only 235.

### Construct validity

**Matched budget.**
- "Matched budget" equalizes the tokens the reader sees, not total computation.
- HippoRAG 2 additionally performs LLM-based filtering at query time and LLM-based extraction at indexing time.
- The index used with GPT-4o-mini was built with DeepSeek.

**"Full context".**
- The condition labelled "full context" is the question's own paragraph set, which contains all gold passages by construction. It is a reference condition, not a long-context baseline.

**Cost.**
- The cost ratio depends on how indexing is amortized. The 8.7× figure assumes 1,000 questions, and it approaches the 1.8× query-time ratio as the number of questions grows.

### External validity

**Datasets.**
- MultiHop-RAG has high closed-book accuracy, possibly reflecting parametric knowledge or contamination, and coarse article-level evidence labels. Ties on this dataset therefore indicate low discriminative power rather than equivalence of methods.

**Readers.**
- Only two readers were fully evaluated, and they differ in model family as well as capability.
- Conclusions about reader dependence should not be extrapolated to a trend with model strength.

**Budgets.**
- Budgets above 4k were not evaluated.

---

## 6. Future Work

1. Validate the judge on a human-annotated sample, with agreement reported per reader.
2. Rebuild indices with multiple random seeds to estimate variance from index construction.
3. Ablate HippoRAG 2 (graph, passage integration and query-time filtering) and evaluate it with GPT-4o-mini and at an 8k budget.
4. Compare our reproductions with the results reported in the original papers.
5. Test iterative retrieval conditioned on intermediate bridge entities, which targets the dominant failure mode (missing later-hop evidence).

