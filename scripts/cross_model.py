"""Cross-reader comparison: DeepSeek V4 Flash vs GPT-4o-mini on the same questions.

    .venv/bin/python scripts/cross_model.py            # writes figures/analysis/cross_model.md

Every comparison is paired by question (2000 bootstrap resamples, seed 0). GPT-4o-mini
results are the teammate's predictions + judge files, linked under results/*_gpt4omini/.
MultiHop-RAG drops null_query, as everywhere else.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = {("musique", "deepseek-flash"): "results/musique_deepseek",
        ("multihop_rag", "deepseek-flash"): "results/multihop_rag_deepseek",
        ("musique", "gpt-4o-mini"): "results/musique_gpt4omini",
        ("multihop_rag", "gpt-4o-mini"): "results/multihop_rag_gpt4omini"}
LLMS = ["gpt-4o-mini", "deepseek-flash"]
LAB = {"gpt-4o-mini": "GPT-4o-mini", "deepseek-flash": "DeepSeek"}
OUT = Path("figures/analysis/cross_model.md")


def load(ds, llm, arm):
    d = Path(RUNS[(ds, llm)]) / f"{ds}__{arm}__{llm}"
    if not (d / "judge.jsonl").exists():
        return None
    P = {}
    for line in (d / "predictions.jsonl").open():
        r = json.loads(line)
        if (r.get("meta") or {}).get("type") != "null_query":
            P[r["qid"]] = r
    J = {}
    for line in (d / "judge.jsonl").open():
        j = json.loads(line)
        J[j["qid"]] = float(j.get("correct") or 0.0)
    return {q: (J[q], P[q]) for q in P if q in J}


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(t, pct=False):
    m, lo, hi = t
    s = "**" if lo > 0 or hi < 0 else ""
    k = 100 if pct else 1
    return f"{s}{m * k:+.3f} [{lo * k:+.3f}, {hi * k:+.3f}]{s}"


def acc(a):
    return np.mean([v[0] for v in a.values()])


def all_gold(r):
    m = r.get("metrics") or {}
    if "all_gold_retrieved" in m:
        return m["all_gold_retrieved"] == 1.0
    g = {f["pid"] for f in (r.get("meta") or {}).get("facts") or []} or \
        set(((r.get("meta") or {}).get("gold_hop") or {}).keys())
    return g <= set(r.get("retrieved_pids") or [])


def main():
    md = ["# DeepSeek vs GPT-4o-mini (paired by question)", "",
          "Judge accuracy; differences with 95% paired bootstrap CIs, **bold** when the CI "
          "excludes 0. `interaction` = (method − DOS for GPT) − (method − DOS for DeepSeek), "
          "paired over questions both readers answered.", ""]
    for ds in ("musique", "multihop_rag"):
        md += [f"## {ds}", ""]
        # 1. structured - DOS per reader, and the interaction
        md += ["### Method − DOS RAG at the same budget", "",
               "| Method @budget | GPT-4o-mini | DeepSeek | interaction (GPT − DeepSeek) |",
               "|---|---|---|---|"]
        for m in ("vanilla_rag", "raptor", "hipporag", "hipporag_fix"):
            for b in ("1k", "2k", "4k"):
                arms = {L: (load(ds, L, f"{m}@{b}"), load(ds, L, f"dos_rag@{b}")) for L in LLMS}
                if any(a is None or d is None for a, d in arms.values()):
                    continue
                diffs, qs = {}, None
                for L, (a, d) in arms.items():
                    q = set(a) & set(d)
                    qs = q if qs is None else qs & q
                for L, (a, d) in arms.items():
                    diffs[L] = {q: a[q][0] - d[q][0] for q in qs}
                inter = [diffs["gpt-4o-mini"][q] - diffs["deepseek-flash"][q] for q in sorted(qs)]
                md.append(f"| {m}@{b} | {fmt(boot(list(diffs['gpt-4o-mini'].values())))} | "
                          f"{fmt(boot(list(diffs['deepseek-flash'].values())))} | {fmt(boot(inter))} |")
        md.append("")
        # 2. budget effect
        md += ["### Budget and ordering", "", "| Comparison | GPT-4o-mini | DeepSeek |", "|---|---|---|"]
        for lab, a1, a2 in (("DOS 4k − 1k", "dos_rag@4k", "dos_rag@1k"),
                            ("DOS − vanilla @4k", "dos_rag@4k", "vanilla_rag@4k"),
                            ("full context − DOS @4k", "full_context", "dos_rag@4k"),
                            ("oracle − DOS @4k", "oracle", "dos_rag@4k"),
                            ("DOS @4k − closed book", "dos_rag@4k", "llm_only")):
            cells = []
            for L in LLMS:
                x, y = load(ds, L, a1), load(ds, L, a2)
                if x is None or y is None:
                    cells.append("–")
                    continue
                q = sorted(set(x) & set(y))
                cells.append(fmt(boot([x[k][0] - y[k][0] for k in q])))
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
        md.append("")
        # 3. H2: accuracy with vs without all gold, DOS@4k
        md += ["### DOS RAG @4k: accuracy when all gold is retrieved vs not (H2)", "",
               "| Reader | share with all gold | acc, all gold | acc, gold missing | gap |", "|---|---|---|---|---|"]
        for L in LLMS:
            a = load(ds, L, "dos_rag@4k")
            g = [v[0] for v in a.values() if all_gold(v[1])]
            n = [v[0] for v in a.values() if not all_gold(v[1])]
            md.append(f"| {LAB[L]} | {len(g) / len(a):.2f} | {np.mean(g):.3f} | {np.mean(n):.3f} | "
                      f"{np.mean(g) - np.mean(n):+.3f} |")
        md.append("")
        # 4. H4 (MuSiQue): share of closed-book -> oracle gap closed
        if ds == "musique":
            md += ["### Share of the closed-book → gold-only gap closed (H4)", "",
                   "| Reader | closed book | CoT | decomposed | oracle | CoT closes | decomposed closes |",
                   "|---|---|---|---|---|---|---|"]
            for L in LLMS:
                v = {k: acc(load(ds, L, k)) for k in ("llm_only", "llm_only_cot", "llm_only_decomposed", "oracle")}
                gap = v["oracle"] - v["llm_only"]
                md.append(f"| {LAB[L]} | {v['llm_only']:.3f} | {v['llm_only_cot']:.3f} | "
                          f"{v['llm_only_decomposed']:.3f} | {v['oracle']:.3f} | "
                          f"{(v['llm_only_cot'] - v['llm_only']) / gap:.0%} | "
                          f"{(v['llm_only_decomposed'] - v['llm_only']) / gap:.0%} |")
            # paired: CoT gain GPT vs DeepSeek
            c = {L: (load(ds, L, "llm_only_cot"), load(ds, L, "llm_only")) for L in LLMS}
            q = sorted(set.intersection(*[set(a) & set(b) for a, b in c.values()]))
            inter = [(c["gpt-4o-mini"][0][k][0] - c["gpt-4o-mini"][1][k][0])
                     - (c["deepseek-flash"][0][k][0] - c["deepseek-flash"][1][k][0]) for k in q]
            md += ["", f"CoT gain, GPT − DeepSeek (paired): {fmt(boot(inter))}", ""]
    OUT.write_text("\n".join(md))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
