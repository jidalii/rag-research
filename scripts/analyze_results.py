"""Extra analysis from existing results (no API calls).

    .venv/bin/python scripts/analyze_results.py
    .venv/bin/python scripts/analyze_results.py --budget 4 --out figures/analysis

Writes into --out:
  by_type.md / by_type.csv      judge accuracy per MuSiQue question type and MultiHop-RAG
                                query type, with the DOS-relative paired bootstrap CI
  failures.md                   MuSiQue / MultiHop-RAG error taxonomy per method, with
                                concrete examples (seeded sample)
  cost_accuracy.{png,pdf}       every arm on one cost-accuracy chart per dataset
  cost_accuracy.csv

Judge accuracy only; MultiHop-RAG excludes null_query, as in the main analysis.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plot_results import (DATASET_LABEL, add_notes, apply_substitutions, GREY, METHODS, REFERENCES, TEXT, TEXT2,  # noqa: E402
                          collect, save, split_arm, style_axes)
from ragbench.metrics import normalize_answer  # noqa: E402

RUNS = ["results/musique_deepseek", "results/multihop_rag_deepseek"]
LLM = "deepseek-flash"
REF_ORDER = ["llm_only", "llm_only_cot", "llm_only_decomposed", "full_context", "oracle"]
MUSIQUE_TYPES = ["2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3"]
MHR_TYPES = ["inference_query", "comparison_query", "temporal_query"]

# One-time index build cost (USD, DeepSeek flash as index LLM), from the summary.json of
# the run that built each index. HippoRAG 2 reuses HippoRAG v1's OpenIE extraction cache,
# so its build cost is the same extraction; vanilla / DOS / slot only embed locally.
INDEX_USD = {
    "musique": {"raptor": 0.40, "hipporag": 4.18, "hipporag_fix": 4.18, "hipporag2": 4.18},
    "multihop_rag": {"raptor": 0.33, "hipporag": 0.92, "hipporag_fix": 0.92, "hipporag2": 0.92},
}
REFUSAL = re.compile(r"insufficient|not (enough|provided|mentioned|specified|available|stated)|"
                     r"cannot (be )?(determine|answer)|can't|unknown|no information|unable to|"
                     r"(does|do) not (provide|mention|contain|specify|state|include)",
                     re.I)


def boot_diff(a: dict, b: dict, n=2000, seed=0):
    q = sorted(set(a) & set(b))
    x = np.array([a[k] - b[k] for k in q])
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def arms_for_table(arms: dict, budget: int):
    out = [a for a in REF_ORDER if a in arms]
    out += [f"{m}@{budget}k" for m in list(METHODS) + ["slot_rag"] if f"{m}@{budget}k" in arms]
    return out


def label(arm):
    m, b = split_arm(arm)
    name = METHODS.get(m, (REFERENCES.get(m, m.replace("_", " ")),))[0]
    return f"{name} @{b // 1000}k" if b else name


# ------------------------------------------------------------------ 1. by type
def by_type(data, budget, out):
    md, rows = [], []
    for ds, types in (("musique", MUSIQUE_TYPES), ("multihop_rag", MHR_TYPES)):
        arms = data.get((ds, LLM))
        if not arms:
            continue
        base = arms.get(f"dos_rag@{budget}k")
        any_preds = next(iter(arms.values()))["preds"]
        n_type = Counter(r["meta"]["type"] for r in any_preds.values())
        md += [f"### {DATASET_LABEL[ds]} (retrieval at {budget}k, judge accuracy)", "",
               "Cell: accuracy, then the difference from DOS RAG with its 95% paired bootstrap "
               "CI; **bold** when the CI excludes 0.", "",
               "| Method | " + " | ".join(f"{t} (n={n_type[t]})" for t in types) + " |",
               "|---|" + "---|" * len(types)]
        for arm in arms_for_table(arms, budget):
            s, p = arms[arm]["scores"], arms[arm]["preds"]
            cells = []
            for t in types:
                qs = [q for q in s if p[q]["meta"]["type"] == t]
                a = {q: s[q] for q in qs}
                acc = np.mean(list(a.values())) if a else float("nan")
                row = {"dataset": ds, "arm": arm, "type": t, "n": len(a), "acc": round(acc, 4)}
                cell = f"{acc:.3f}"
                if base and not arm.startswith("dos_rag") and a:
                    d, lo, hi = boot_diff(a, {q: base["scores"][q] for q in qs})
                    row.update(diff_vs_dos=round(d, 4), lo=round(lo, 4), hi=round(hi, 4))
                    txt = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    cell += f"<br>{'**' + txt + '**' if lo > 0 or hi < 0 else txt}"
                cells.append(cell)
                rows.append(row)
            md.append(f"| {label(arm)} | " + " | ".join(cells) + " |")
        md.append("")
    (out / "by_type.md").write_text("\n".join(md))
    with open(out / "by_type.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "arm", "type", "n", "acc",
                                          "diff_vs_dos", "lo", "hi"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "by_type.md")


# ------------------------------------------------------------------ 2. failures
def musique_category(r, correct, context_arm):
    """Error class of one wrong MuSiQue answer."""
    pred = r.get("prediction") or ""
    dec = r["meta"].get("decomposition") or []
    gold_pids = [h["pid"] for h in dec if h.get("pid")]
    if context_arm:
        ret = set(r.get("retrieved_pids") or [])
        missing = [i + 1 for i, p in enumerate(gold_pids) if p not in ret]
        if missing:
            return "missing hop 1" if 1 in missing else "missing a later hop"
    if not pred.strip() or REFUSAL.search(pred):
        return "says it cannot answer"
    npred = normalize_answer(pred)
    for h in dec[:-1]:
        a = normalize_answer(h.get("answer") or "")
        if a and (a == npred or (len(a) > 3 and a in npred)):
            return "answered an intermediate hop"
    return "wrong final entity"


def mhr_category(r, context_arm):
    pred = r.get("prediction") or ""
    gold = {f["pid"] for f in r["meta"].get("facts") or []}
    if context_arm and not gold <= set(r.get("retrieved_pids") or []):
        return "missing a gold article"
    if not pred.strip() or REFUSAL.search(pred):
        return "says it cannot answer"
    if normalize_answer(r["answers"][0]) in ("yes", "no"):
        return "wrong yes/no"
    return "wrong entity / value"


MUSIQUE_CATS = ["missing hop 1", "missing a later hop", "says it cannot answer",
                "answered an intermediate hop", "wrong final entity"]
MHR_CATS = ["missing a gold article", "says it cannot answer", "wrong yes/no",
            "wrong entity / value"]


def fmt_example(r, ds, cat, other=None):
    lines = [f"- **{r['qid']}** ({r['meta']['type']}) *{cat}*",
             f"  - Q: {r['question']}",
             f"  - Gold: {' | '.join(r['answers'][:3])}",
             f"  - Predicted: {(r.get('prediction') or '').strip()[:300] or '(empty)'}"]
    if ds == "musique":
        dec = r["meta"].get("decomposition") or []
        ret = set(r.get("retrieved_pids") or [])
        chain = "; ".join(f"hop {h['hop']}: {h['question']} → {h['answer']}"
                          f"{'' if h.get('pid') in ret else ' (not retrieved)'}" for h in dec)
        lines.append(f"  - Chain: {chain}")
    else:
        g = r["meta"].get("facts") or []
        ret = set(r.get("retrieved_pids") or [])
        lines.append(f"  - Gold articles retrieved: {sum(f['pid'] in ret for f in g)}/"
                     f"{len({f['pid'] for f in g})}; articles in context: {len(ret)}")
    if other:
        lines.append(f"  - {other}")
    return "\n".join(lines)


def failures(data, budget, out, per_cat=2, seed=0):
    md = ["# Failure analysis (DeepSeek reader, judge verdicts)", "",
          "Wrong answers only. Retrieval categories come first: a wrong answer whose context "
          "lacks a gold passage counts as a retrieval miss even if the model also reasoned "
          "badly. `says it cannot answer` and `answered an intermediate hop` are text rules "
          "(regex / normalized match against the MuSiQue decomposition answers) and can "
          "misfire; examples are a seeded random sample.", ""]
    for ds, cats, fn in (("musique", MUSIQUE_CATS, musique_category),
                         ("multihop_rag", MHR_CATS, mhr_category)):
        arms = data.get((ds, LLM))
        if not arms:
            continue
        show = [a for a in ["llm_only_decomposed", "full_context", "oracle"] if a in arms]
        show += [f"{m}@{budget}k" for m in METHODS if f"{m}@{budget}k" in arms]
        md += [f"## {DATASET_LABEL[ds]}", "",
               "Share of all questions in each error class (the rest are correct).", "",
               "Last column: of the retrieval-miss errors, the share where the model said it "
               "could not answer instead of guessing.", "",
               "| Method | correct | " + " | ".join(cats) + " | retrieval misses: abstained |",
               "|---|---|" + "---|" * (len(cats) + 1)]
        groups = {}
        for arm in show:
            s, p = arms[arm]["scores"], arms[arm]["preds"]
            ctx = arm not in ("llm_only_decomposed", "full_context", "oracle")
            g = defaultdict(list)
            for q, v in s.items():
                if v < 0.5:
                    c = (fn(p[q], v, ctx) if ds == "musique" else fn(p[q], ctx))
                    g[c].append(q)
            groups[arm] = g
            n = len(s)
            miss = [q for c in cats[:2 if ds == "musique" else 1] for q in g[c]]
            abst = (f"{np.mean([bool(REFUSAL.search(p[q].get('prediction') or '')) for q in miss]):.2f}"
                    if miss else "–")
            md.append(f"| {label(arm)} | {np.mean(list(s.values())):.3f} | "
                      + " | ".join(f"{len(g[c]) / n:.3f}" for c in cats) + f" | {abst} |")
        md.append("")
        rng = random.Random(seed)
        for arm in show:
            if arm.startswith("hipporag@") or arm.startswith("llm_only"):
                continue
            md += [f"### {label(arm)}", ""]
            for c in cats:
                qs = sorted(groups[arm][c])
                for q in rng.sample(qs, min(per_cat, len(qs))):
                    md.append(fmt_example(arms[arm]["preds"][q], ds, c))
            md.append("")
        # where HippoRAG 2 and DOS disagree
        h2, dos = arms.get(f"hipporag2@{budget}k"), arms.get(f"dos_rag@{budget}k")
        if h2 and dos:
            win = sorted(q for q in h2["scores"] if h2["scores"][q] > dos["scores"].get(q, 0))
            loss = sorted(q for q in h2["scores"] if h2["scores"][q] < dos["scores"].get(q, 1))
            md += [f"### HippoRAG 2 vs DOS RAG @{budget}k",
                   "", f"HippoRAG 2 right, DOS wrong: {len(win)}; DOS right, HippoRAG 2 "
                   f"wrong: {len(loss)}.", ""]
            for title, qs, a, b in (("HippoRAG 2 right, DOS wrong", win, dos, h2),
                                    ("DOS right, HippoRAG 2 wrong", loss, h2, dos)):
                md += [f"**{title}** (shown: the wrong side)", ""]
                for q in rng.sample(qs, min(3, len(qs))):
                    r = a["preds"][q]
                    other = f"Other method predicted: {(b['preds'][q].get('prediction') or '').strip()[:200]}"
                    ctx_ret = b["preds"][q].get("retrieved_pids") or []
                    if ds == "musique":
                        dec = r["meta"].get("decomposition") or []
                        got = sum(h.get("pid") in set(ctx_ret) for h in dec)
                        other += f" (it retrieved {got}/{len(dec)} hops)"
                    c = (musique_category(r, 0, True) if ds == "musique"
                         else mhr_category(r, True))
                    md.append(fmt_example(r, ds, c, other))
                md.append("")
    (out / "failures.md").write_text("\n".join(md))
    print("wrote", out / "failures.md")


# ------------------------------------------------------------------ 3. cost
def arm_cost(run_dir: Path, ds: str, arm: str):
    f = run_dir / f"{ds}__{arm}__{LLM}" / "summary.json"
    if not f.exists():
        return None
    s = json.loads(f.read_text())
    c = s.get("cost") or {}
    return float(c.get("query_usd") or 0.0), s.get("n_questions") or 0


def cost_accuracy(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    keys = [k for k in (("musique", LLM), ("multihop_rag", LLM)) if k in data]
    fig, axes = plt.subplots(1, len(keys), figsize=(6.2 * len(keys), 4.6))
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        ds = key[0]
        run = Path(f"results/{ds}_deepseek")
        arms = data[key]
        pts = {}
        for arm, a in arms.items():
            c = arm_cost(run, ds, arm)
            if c is None:
                continue
            q_usd, n = c
            m, b = split_arm(arm)
            idx = INDEX_USD[ds].get(m, 0.0)
            acc = np.mean(list(a["scores"].values()))
            per_k = (q_usd + idx) / max(n, 1) * 1000  # $ per 1000 questions, index included
            pts[arm] = (per_k, acc)
            rows.append({"dataset": ds, "arm": arm, "accuracy": round(acc, 4),
                         "query_usd": round(q_usd, 4), "index_usd": idx, "n": n,
                         "usd_per_1000q_incl_index": round(per_k, 4)})
        for m, (lab, col, mk) in list(METHODS.items()):
            xs = sorted((split_arm(a)[1], *pts[a]) for a in pts if split_arm(a)[0] == m
                        and split_arm(a)[1])
            if not xs:
                continue
            ax.plot([x[1] for x in xs], [x[2] for x in xs], color=col, lw=2, marker=mk,
                    ms=8, mec="white", mew=1.5, label=lab, zorder=3)
            for b, x, y in xs if m in ("dos_rag", "raptor", "hipporag2") else []:
                ax.annotate(f"{b // 1000}k", (x, y), textcoords="offset points",
                            xytext=(6, -10), fontsize=7, color=TEXT2)
        for a in ("slot_rag@4k",):
            if a in pts:
                ax.plot(*pts[a], marker="X", ms=8, color=TEXT, ls="none", mec="white",
                        label="Slot RAG", zorder=3)
        for a in REF_ORDER:
            if a in pts:
                ax.plot(*pts[a], marker="o", ms=7, mfc="white", mec=GREY, mew=1.8,
                        ls="none", zorder=3)
                ax.annotate(REFERENCES[a], pts[a], textcoords="offset points",
                            xytext=(7, 3), fontsize=7.5, color=TEXT2)
        ax.set_xscale("log")
        style_axes(ax, "judge accuracy")
        ax.grid(axis="x", color="#f0f0f0", linewidth=0.6)
        ax.set_xlabel("USD per 1000 questions (answer calls + one-time index, log scale)",
                      color=TEXT2, fontsize=9)
        n = len(next(iter(arms.values()))["scores"])
        ax.set_title(f"{DATASET_LABEL[ds]} · {LLM}  (n={n})", loc="left", fontsize=11,
                     color=TEXT, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    add_notes(fig)
    save(fig, out, "cost_accuracy")
    with open(out / "cost_accuracy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--budget", type=int, default=4, help="retrieval budget in k tokens")
    ap.add_argument("--out", default="figures/analysis")
    ap.add_argument("--llm", default=LLM, help="reader to analyze (e.g. gpt-4o-mini)")
    args = ap.parse_args()
    globals()["LLM"] = args.llm
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data, _ = collect(args.runs, "judge")
    apply_substitutions(data)
    by_type(data, args.budget, out)
    failures(data, args.budget, out)
    if args.llm == "deepseek-flash":  # other readers' runs carry no summary.json with costs
        cost_accuracy(data, out)


if __name__ == "__main__":
    main()
