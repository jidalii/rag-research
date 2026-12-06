"""Charts comparing methods across datasets (and LLMs) from finished runs.

    .venv/bin/python scripts/plot_results.py                       # every run under results/
    .venv/bin/python scripts/plot_results.py --runs results/musique_deepseek results/multihop_rag_deepseek
    .venv/bin/python scripts/plot_results.py --metric f1 --budget 4000 --out figures

Reads each arm's predictions.jsonl (+ judge.jsonl), so accuracy is per question:
MultiHop-RAG null queries are dropped (the H1-H4 question set, n=882) and every bar has
a paired-bootstrap 95% interval. An arm with no judge file falls back to F1 only when
--metric f1; with --metric judge it is skipped and listed in the console.

Writes to --out (default figures/):
  accuracy_vs_budget.{png,pdf}  line per retrieval method over 1k/2k/4k, one panel per
                                dataset x LLM; closed-book, full-context and oracle as
                                dashed reference lines
  methods_at_budget.{png,pdf}   every arm at one budget (--budget), with 95% CIs
  hop_recall.{png,pdf}          MuSiQue: share of first-hop vs later-hop gold passages
                                in the context, per retrieval method and budget
  plot_data.csv                 every number drawn (the table view of the charts)
Needs matplotlib (pip install matplotlib, or `pip install -e .[plots]`).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# Fixed colour per method (validated categorical palette, light mode). Colour follows
# the method, never its rank, so every chart and panel uses the same mapping.
METHODS = {  # name: (label, colour, marker)
    "vanilla_rag": ("Vanilla RAG", "#257de0", "o"),
    "dos_rag": ("DOS RAG", "#f47230", "s"),
    "raptor": ("RAPTOR", "#00b894", "^"),
    "hipporag": ("HippoRAG v1 (orig.)", "#f2a600", "D"),
    "hipporag_fix": ("HippoRAG v1 (fixed)", "#ee7fac", "v"),
    "hipporag2": ("HippoRAG 2", "#008a17", "P"),
}
REFERENCES = {  # budget-free arms drawn as reference lines / grey bars
    "llm_only": "Closed book",
    "llm_only_cot": "Closed book + CoT",
    "llm_only_decomposed": "Closed book, decomposed",
    "full_context": "Full context",
    "oracle": "Oracle (gold only)",
}
REF_STYLE = {"llm_only": ":", "llm_only_cot": (0, (1, 3)), "llm_only_decomposed": "-.",
             "full_context": "--", "oracle": (0, (6, 2))}
DATASET_LABEL = {"musique": "MuSiQue", "multihop_rag": "MultiHop-RAG"}
TEXT, TEXT2, GRID, GREY = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#9c9c9c"
ARM_RE = re.compile(r"^(?P<ds>[a-z_]+?)__(?P<arm>.+)__(?P<llm>[^_].*)$")
BUDGET_RE = re.compile(r"^(?P<m>.+)@(?P<b>\d+)k$")


# --------------------------------------------------------------------------- data
def load_arm(d: Path, metric: str):
    """{qid: score} for one arm directory, or None if the metric is unavailable."""
    preds = d / "predictions.jsonl"
    if not preds.exists():
        return None, None
    rows = [json.loads(l) for l in preds.open() if l.strip()]
    keep = {r["qid"]: r for r in rows if (r.get("meta") or {}).get("type") != "null_query"}
    if metric == "judge":
        jf = d / "judge.jsonl"
        if not jf.exists():
            return None, keep
        j = {}
        for l in jf.open():
            if l.strip():
                r = json.loads(l)
                j[r["qid"]] = float(r.get("correct") or 0.0)
        scores = {q: j[q] for q in keep if q in j}
    else:
        from ragbench.metrics import answer_metrics  # noqa: WPS433 (optional import)
        scores = {q: answer_metrics(r.get("prediction") or "", r["answers"])["f1"]
                  for q, r in keep.items()}
    return scores, keep


def collect(run_dirs, metric):
    """data[(ds, llm)][arm] = {"scores": {qid: s}, "preds": {qid: row}}"""
    data, skipped = defaultdict(dict), []
    for run in run_dirs:
        for d in sorted(Path(run).iterdir()):
            m = ARM_RE.match(d.name)
            if not d.is_dir() or not m:
                continue
            scores, preds = load_arm(d, metric)
            if scores is None:
                if preds is not None:
                    skipped.append(str(d))
                continue
            key = (m["ds"], m["llm"])
            if m["arm"] in data[key]:          # same arm in two runs: keep the larger one
                if len(data[key][m["arm"]]["scores"]) >= len(scores):
                    continue
            data[key][m["arm"]] = {"scores": scores, "preds": preds}
    return data, skipped


# Arm variants drawn in a method's place on one dataset: (dataset, method) -> (variant, note).
# The variant keeps the method's colour and legend entry; the note goes under the figure.
SUBSTITUTE = {
    ("multihop_rag", "hipporag2"): (
        "hipporag2_cap",
        "MultiHop-RAG HippoRAG 2: at most 3 chunks per article (post hoc fix; the uncapped "
        "version put 75% of the context into the top 2 articles, see docs/experiment_setup.md §14)."),
}
NOTES: list[str] = []


def apply_substitutions(data, enabled=True):
    """Replace method@Xk by variant@Xk where SUBSTITUTE says so; record the figure note."""
    NOTES.clear()
    for (ds, method), (variant, note) in SUBSTITUTE.items():
        for key, arms in data.items():
            if key[0] != ds:
                continue
            found = [a for a in list(arms) if split_arm(a)[0] == variant]
            for a in [a for a in list(arms) if split_arm(a)[0] == variant]:
                b = split_arm(a)[1]
                if enabled:
                    arms[f"{method}@{b // 1000}k"] = arms[a]
                del arms[a]
            if found and enabled and note not in NOTES:
                NOTES.append(note)
    return data


def add_notes(fig):
    if NOTES:
        fig.text(0.01, -0.02, "\n".join(NOTES), fontsize=7.5, color=TEXT2, ha="left", va="top")


def split_arm(arm):
    m = BUDGET_RE.match(arm)
    return (m["m"], int(m["b"]) * 1000) if m else (arm, None)


def mean_ci(scores: dict, n_boot=2000, seed=0):
    x = np.fromiter(scores.values(), float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(x)


# --------------------------------------------------------------------------- style
def style_axes(ax, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", out / f"{name}.png")


def panel_keys(data):
    order = {"musique": 0, "multihop_rag": 1}
    return sorted(data, key=lambda k: (order.get(k[0], 9), k[0], k[1]))


def title_of(key):
    ds, llm = key
    return f"{DATASET_LABEL.get(ds, ds)} · {llm}"


# --------------------------------------------------------------------------- charts
def chart_budget(plt, data, out, ylabel, table):
    keys = panel_keys(data)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2), squeeze=False)
    handles = {}
    for ax, key in zip(axes[0], keys):
        arms = data[key]
        budgets_seen = set()
        for method, (label, colour, marker) in METHODS.items():
            pts = sorted((split_arm(a)[1], mean_ci(v["scores"])) for a, v in arms.items()
                         if split_arm(a)[0] == method and split_arm(a)[1])
            if not pts:
                continue
            xs = [b / 1000 for b, _ in pts]
            ys = [c[0] for _, c in pts]
            budgets_seen.update(xs)
            ax.fill_between(xs, [c[1] for _, c in pts], [c[2] for _, c in pts],
                            color=colour, alpha=0.10, linewidth=0)
            (h,) = ax.plot(xs, ys, color=colour, linewidth=2, marker=marker, markersize=7,
                           markeredgecolor="white", markeredgewidth=1.5, label=label)
            handles[label] = h
            for (b, c) in pts:
                table.append([key[0], key[1], f"{method}@{b // 1000}k", b, *map(float, c[:3]), c[3]])
        xmax = max(budgets_seen or {4})
        refs = []
        for ref, rlabel in REFERENCES.items():
            if ref not in arms:
                continue
            c = mean_ci(arms[ref]["scores"])
            ax.axhline(c[0], color=GREY, linestyle=REF_STYLE[ref], linewidth=1.2)
            refs.append([c[0], f"{rlabel} {c[0]:.2f}"])
            table.append([key[0], key[1], ref, "", *map(float, c[:3]), c[3]])
        # labels in the right margin, nudged apart so close lines don't overprint
        lo, hi = ax.get_ylim()
        gap = 0.045 * (hi - lo)
        refs.sort()
        for i in range(1, len(refs)):
            refs[i].append(max(refs[i][0], refs[i - 1][-1] + gap) if len(refs[i - 1]) > 2
                           else max(refs[i][0], refs[i - 1][0] + gap))
        if refs and len(refs[0]) == 2:
            refs[0].append(refs[0][0])
        for y, text, ty in refs:
            ax.annotate(text, xy=(1.0, y), xytext=(1.03, ty), xycoords=("axes fraction", "data"),
                        textcoords=("axes fraction", "data"), va="center", fontsize=8,
                        color=TEXT2, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=GRID, linewidth=0.8))
        ax.set_ylim(lo, max(hi, refs[-1][2] + gap / 2) if refs else hi)
        ax.set_xticks(sorted(budgets_seen) or [1, 2, 4])
        ax.set_xticklabels([f"{int(b)}k" for b in sorted(budgets_seen)] or ["1k", "2k", "4k"])
        ax.set_xlim(min(budgets_seen or {1}) - 0.3, xmax + 0.3)
        ax.set_xlabel("context budget (tokens)", color=TEXT2, fontsize=9)
        ax.set_title(title_of(key), color=TEXT, fontsize=11, loc="left")
        style_axes(ax, ylabel if ax is axes[0][0] else None)
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=10)
    add_notes(fig)
    save(fig, out, "accuracy_vs_budget")
    plt.close(fig)


def chart_bars(plt, data, out, ylabel, budget):
    keys = panel_keys(data)
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 3.2 * len(keys)), squeeze=False)
    tag = f"@{budget // 1000}k"
    for ax, key in zip(axes[:, 0], keys):
        arms = data[key]
        rows = [(REFERENCES[r], GREY, arms[r]) for r in REFERENCES if r in arms]
        rows += [(lab, col, arms[m + tag]) for m, (lab, col, _) in METHODS.items() if m + tag in arms]
        if not rows:
            ax.set_visible(False)
            continue
        cis = [mean_ci(r[2]["scores"]) for r in rows]
        y = np.arange(len(rows))[::-1]
        ax.barh(y, [c[0] for c in cis], height=0.62, color=[r[1] for r in rows],
                edgecolor="white", linewidth=2)
        ax.errorbar([c[0] for c in cis], y, xerr=[[c[0] - c[1] for c in cis], [c[2] - c[0] for c in cis]],
                    fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for yi, c in zip(y, cis):
            ax.text(c[2] + 0.01, yi, f"{c[0]:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=TEXT)
        ax.set_xlim(0, 1.05)
        ax.set_title(f"{title_of(key)}  (retrieval at {budget // 1000}k tokens, n={cis[0][3]})",
                     color=TEXT, fontsize=11, loc="left")
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_xlabel(ylabel + " (95% bootstrap CI)", color=TEXT2, fontsize=9)
    fig.tight_layout()
    add_notes(fig)
    save(fig, out, f"methods_at_{budget // 1000}k")
    plt.close(fig)


def chart_hops(plt, data, out):
    keys = [k for k in panel_keys(data) if k[0] == "musique"]
    if not keys:
        return
    key = keys[0]  # retrieval is LLM-independent except HippoRAG's query NER; use the first
    arms = data[key]
    budgets = sorted({split_arm(a)[1] for a in arms if split_arm(a)[1]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, which in zip(axes, ("first", "later")):
        methods = [m for m in METHODS if any(f"{m}@{b // 1000}k" in arms for b in budgets)]
        w = 0.8 / max(1, len(methods))
        for i, m in enumerate(methods):
            label, colour, _ = METHODS[m]
            vals = []
            for b in budgets:
                a = arms.get(f"{m}@{b // 1000}k")
                if not a:
                    vals.append(np.nan)
                    continue
                hit = []
                for r in a["preds"].values():
                    g = (r.get("meta") or {}).get("gold_hop") or {}
                    ret = set(r.get("retrieved_pids") or [])
                    hit += [p in ret for p, h in g.items() if (h == 1) == (which == "first")]
                vals.append(np.mean(hit) if hit else np.nan)
            xs = np.arange(len(budgets)) + (i - (len(methods) - 1) / 2) * w
            ax.bar(xs, vals, width=w, color=colour, edgecolor="white", linewidth=2, label=label)
        ax.set_xticks(np.arange(len(budgets)))
        ax.set_xticklabels([f"{b // 1000}k" for b in budgets])
        ax.set_ylim(0, 1)
        ax.set_title(f"{'First' if which == 'first' else 'Later'}-hop gold passages in context",
                     color=TEXT, fontsize=11, loc="left")
        style_axes(ax, "retrieval recall" if which == "first" else None)
        ax.set_xlabel("context budget (tokens)", color=TEXT2, fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.07))
    fig.suptitle(f"MuSiQue · {key[1]}", x=0.01, y=1.12, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    save(fig, out, "hop_recall")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="run folders (default: every results/*/ with arm folders)")
    ap.add_argument("--metric", choices=["judge", "f1"], default="judge")
    ap.add_argument("--budget", type=int, default=4000, help="budget for the bar chart")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--exclude", nargs="*", default=["router", "sample", "smoke", "pilot", "index_build", "archive"],
                    help="skip run folders whose name contains any of these")
    ap.add_argument("--no-substitute", action="store_true",
                    help="draw the original arms instead of the SUBSTITUTE variants")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold"})

    runs = args.runs or [p for p in sorted(Path("results").iterdir())
                         if p.is_dir() and not any(x in p.name for x in args.exclude)]
    data, skipped = collect(runs, args.metric)
    apply_substitutions(data, enabled=not args.no_substitute)
    if not data:
        raise SystemExit(f"no arms with metric '{args.metric}' under {runs}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ylabel = "judge accuracy" if args.metric == "judge" else "token F1"

    table: list[list] = []
    chart_budget(plt, data, out, ylabel, table)
    chart_bars(plt, data, out, ylabel, args.budget)
    chart_hops(plt, data, out)
    with open(out / "plot_data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "llm", "arm", "budget", args.metric, "ci_low", "ci_high", "n"])
        w.writerows(table)
    print("wrote", out / "plot_data.csv")
    for key in panel_keys(data):
        print(f"  {title_of(key)}: {len(data[key])} arms")
    if skipped:
        print(f"skipped {len(skipped)} arms without {args.metric} scores (e.g. {skipped[0]})")


if __name__ == "__main__":
    main()
