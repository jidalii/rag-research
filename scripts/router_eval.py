"""Adaptive-RAPTOR optimizer on MuSiQue / MultiHop-RAG (docs/experiment_setup.md section 13).

    python scripts/router_eval.py profile musique        # profile_v3 on main_1000 (DeepSeek)
    python scripts/router_eval.py analyze musique        # offline: R1 transfer, R2 in-domain

`profile` costs about $0.05 per dataset and is resumable. `analyze` makes no API calls: it
replays routing decisions over the stored answers of the 9 catalog configs.

The router logic is a faithful copy of ../adaptive-raptor/src/adaptive_raptor/optimizer
(ProfileTableModel, PlanSelector, calibrate_theta) so this repo does not import that one.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AR = ROOT.parent / "adaptive-raptor"
OUT = ROOT / "results" / "router_eval"
CHECKPOINTS = {
    "R1_transfer": AR / "outputs/router_train_llm_profile_table/20261109T230225Z/router/checkpoint.json",
    "R1b_transfer_dense": AR / "outputs/router_train_dense_table/20261118T212415Z/router/checkpoint.json",
}
CATALOG = [f"{s}@{b}" for s in ("leaf_only", "summary_only", "collapsed")
           for b in (400, 1000, 2000)]
FALLBACK = "collapsed@2000"
TARGET = "collapsed@1000"
THETA_GRID = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.01)]

# adaptive-raptor optimizer/profiler.py, PROMPTS["profile_v3"] and RETRY_SUFFIX, verbatim
PROFILE_V3 = """Don't answer; classify this question about a paper as JSON:
"answer_form": "yes_no"/"short_span"/"explanation",
"granularity": "specific_detail" (one value)/"section_level" (one method or result)/\
"whole_paper" (overall findings),
"n_facts": 1-5,
"cross_section": true if facts span sections.
{metadata}Question: {question}"""
RETRY_SUFFIX = "\n\nReturn only a valid JSON object with the four keys above."
FORMS = ("yes_no", "short_span", "explanation", "unanswerable_likely")
GRANS = ("specific_detail", "section_level", "whole_paper")


def run_dir(ds: str, cfg: str) -> Path:
    if cfg == "collapsed@1000":
        return ROOT / f"results/{ds}_deepseek/{ds}__raptor@1k__deepseek-flash"
    if cfg == "collapsed@2000":
        return ROOT / f"results/{ds}_deepseek/{ds}__raptor@2k__deepseek-flash"
    return ROOT / f"results/{ds}_router/{ds}__raptor_{cfg}__deepseek-flash"


# --------------------------------------------------------------------------- profiling
def parse_profile(text: str) -> dict:
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError("no JSON object")
        d = json.loads(m.group(0))
    if not isinstance(d, dict) or set(d) != {"answer_form", "granularity", "n_facts",
                                             "cross_section"}:
        raise ValueError(f"bad keys {d}")
    if d["answer_form"] not in FORMS or d["granularity"] not in GRANS:
        raise ValueError(f"bad value {d}")
    if not isinstance(d["n_facts"], int) or not 1 <= d["n_facts"] <= 5:
        raise ValueError(f"bad n_facts {d}")
    if not isinstance(d["cross_section"], bool):
        raise ValueError(f"bad cross_section {d}")
    return d


def profile(ds: str) -> None:
    sys.path.insert(0, str(ROOT))
    import yaml
    from dotenv import load_dotenv
    from ragbench.llm import LLMConfig, UsageTracker, make_llm

    load_dotenv(ROOT / ".env")
    llms = yaml.safe_load((ROOT / "configs/common/llms.yaml").read_text())["llms"]
    spec = next(x for x in llms if x["label"] == "deepseek-flash")
    # unknown keys go to LLMConfig.extra and on to the API call: JSON mode, as adaptive-raptor
    cfg = LLMConfig.from_dict({**spec, "temperature": 0.0,
                               "response_format": {"type": "json_object"}})
    assert cfg.extra.get("response_format"), "JSON mode not set"
    llm = make_llm(cfg, UsageTracker())

    qs = {}
    for line in (run_dir(ds, "collapsed@1000") / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        qs[r["qid"]] = r["question"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{ds}_profiles.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(l)["qid"] for l in path.read_text().splitlines() if l.strip()}
    todo = [q for q in qs if q not in done]
    print(f"{ds}: {len(qs)} questions, {len(todo)} to profile")

    def one(qid):
        # inputs [question, title]; these questions have no paper title, so metadata is ""
        prompt = PROFILE_V3.format(metadata="", question=qs[qid])
        out = {"qid": qid, "profile": None, "error": None, "input_tokens": 0, "output_tokens": 0}
        for suffix in ("", RETRY_SUFFIX):
            text, usage, _ = llm._generate(prompt + suffix, None, 80)
            out["input_tokens"] += usage.input_tokens
            out["output_tokens"] += usage.output_tokens
            try:
                out["profile"], out["error"] = parse_profile(text), None
                return out
            except (ValueError, json.JSONDecodeError) as e:
                out["error"] = f"{e}: {text[:200]}"
        return out

    with open(path, "a") as f, ThreadPoolExecutor(8) as pool:
        for i, r in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    bad = sum(r["profile"] is None for r in rows)
    toks = sum(r["input_tokens"] + r["output_tokens"] for r in rows)
    print(f"{ds}: {len(rows)} profiles, {bad} invalid, {toks} tokens")


# --------------------------------------------------------------------------- router (copy)
def cells(p: dict) -> list[str]:
    f, g = p["answer_form"], p["granularity"]
    return ["*", f, f"{f}|{g}", f"{f}|{g}|{min(p['n_facts'], 3)}|{int(p['cross_section'])}"]


class TableModel:
    def __init__(self, alpha=5.0, counts=None):
        self.alpha, self.counts = alpha, counts or {}

    def fit(self, profiles, labels):
        counts = defaultdict(lambda: {c: [0, 0] for c in CATALOG})
        for p, y in zip(profiles, labels):
            for cell in cells(p):
                for c in CATALOG:
                    counts[cell][c][0] += int(bool(y[c]))
                    counts[cell][c][1] += 1
        self.counts = dict(counts)
        return self

    def predict(self, p):
        out = {}
        for c in CATALOG:
            k, n = self.counts["*"][c]
            prob = (k + 1) / (n + 2)
            for cell in cells(p)[1:]:
                if cell in self.counts:
                    k, n = self.counts[cell][c]
                    prob = (k + self.alpha * prob) / (n + self.alpha)
            out[c] = prob
        return out


def select(probs, theta, cost_order):
    if probs is None:
        return FALLBACK
    for c in cost_order:
        if probs.get(c, 0.0) >= theta:
            return c
    return FALLBACK


# --------------------------------------------------------------------------- analysis
def load_table(ds: str):
    """qid -> config -> {score, f1, tokens}; MultiHop-RAG: answerable questions only."""
    table = defaultdict(dict)
    qtype = {}
    for c in CATALOG:
        d = run_dir(ds, c)
        judge = {}
        for l in (d / "judge.jsonl").read_text().splitlines():
            v = json.loads(l)
            judge[v["qid"]] = v["correct"]
        for l in (d / "predictions.jsonl").read_text().splitlines():
            r = json.loads(l)
            if r.get("error"):
                continue
            if ds == "multihop_rag" and r["meta"].get("type") == "null_query":
                continue
            u = r["usage"]["query"]
            table[r["qid"]][c] = {"score": float(judge.get(r["qid"]) or 0.0),
                                  "f1": r["metrics"]["f1"],
                                  "tokens": u["input_tokens"] + u["output_tokens"]}
            qtype[r["qid"]] = r["meta"].get("type")
    full = {q: row for q, row in table.items() if len(row) == len(CATALOG)}
    return full, qtype


def frontier_mix(qids, table, x, key="score"):
    """Per-question expected score of the best fixed config or 2-config mix at mean cost x."""
    pts = []
    for c in CATALOG:
        cost = np.mean([table[q][c]["tokens"] for q in qids])
        acc = np.mean([table[q][c][key] for q in qids])
        pts.append((cost, acc, c))
    pts.sort()
    hull = []
    for p in pts:                      # upper concave hull, increasing cost
        if hull and p[1] <= hull[-1][1]:
            continue
        while len(hull) >= 2:
            (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
            if (y2 - y1) * (p[0] - x1) <= (p[1] - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(p)
    if x <= hull[0][0]:
        return {q: table[q][hull[0][2]][key] for q in qids}, f"{hull[0][2]} (cheaper)"
    if x >= hull[-1][0]:
        return {q: table[q][hull[-1][2]][key] for q in qids}, hull[-1][2]
    for a, b in zip(hull, hull[1:]):
        if a[0] <= x <= b[0]:
            w = (b[0] - x) / (b[0] - a[0])
            return ({q: w * table[q][a[2]][key] + (1 - w) * table[q][b[2]][key] for q in qids},
                    f"{w:.2f}·{a[2]} + {1 - w:.2f}·{b[2]}")


def bootstrap(diff, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diff)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def verdict(lo, hi):
    if lo > 0:
        return "router helps"
    if lo >= -0.02 and hi <= 0.02:
        return "equivalent"
    return "worse" if hi < 0 else "inconclusive"


def evaluate(name, qids, choice, table, prof_tokens):
    tok = np.mean([table[q][choice[q]]["tokens"] + prof_tokens.get(q, 0) for q in qids])
    out = {"router": name, "n": len(qids), "mean_tokens": round(float(tok), 1)}
    for key in ("score", "f1"):
        mix, desc = frontier_mix(qids, table, tok, key)
        diff = [table[q][choice[q]][key] - mix[q] for q in qids]
        m, lo, hi = bootstrap(diff)
        out[key] = {"router": round(float(np.mean([table[q][choice[q]][key] for q in qids])), 4),
                    "frontier": round(float(np.mean(list(mix.values()))), 4),
                    "frontier_at_cost": desc, "delta": round(m, 4),
                    "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict(lo, hi)}
    picks = defaultdict(int)
    for q in qids:
        picks[choice[q]] += 1
    out["picks"] = dict(sorted(picks.items(), key=lambda kv: -kv[1]))
    return out


def analyze(ds: str) -> None:
    table, qtype = load_table(ds)
    qids = sorted(table)
    profs = {}
    for l in (OUT / f"{ds}_profiles.jsonl").read_text().splitlines():
        r = json.loads(l)
        profs[r["qid"]] = r
    prof_tokens = {q: r["input_tokens"] + r["output_tokens"] for q, r in profs.items()}
    report = {"dataset": ds, "n": len(qids),
              "invalid_profiles": sum(profs.get(q, {}).get("profile") is None for q in qids)}

    fixed = {}
    for c in CATALOG:
        fixed[c] = {"judge": round(float(np.mean([table[q][c]["score"] for q in qids])), 4),
                    "f1": round(float(np.mean([table[q][c]["f1"] for q in qids])), 4),
                    "tokens": round(float(np.mean([table[q][c]["tokens"] for q in qids])), 1)}
    report["fixed"] = fixed
    best_any = [max(table[q][c]["score"] for c in CATALOG) for q in qids]
    cheapest_ok = []
    for q in qids:
        ok = [table[q][c]["tokens"] for c in CATALOG if table[q][c]["score"] == 1.0]
        cheapest_ok.append(min(ok) if ok else table[q][FALLBACK]["tokens"])
    report["oracle_pick"] = {"judge": round(float(np.mean(best_any)), 4),
                             "mean_tokens_cheapest_correct": round(float(np.mean(cheapest_ok)), 1),
                             "all_fail": int(sum(1 for b in best_any if b == 0))}

    results = []
    # R1: frozen QASPER checkpoints
    for name, path in CHECKPOINTS.items():
        ck = json.loads(path.read_text())
        art = ck["artifacts"]
        assert ck["catalog"] == CATALOG and art["prompt_hash"] == "e22d6935b289c85d"
        model = TableModel(art["model"]["alpha"], art["model"]["counts"])
        cm = art["cost_model"]["mean_tokens"]
        order = sorted(CATALOG, key=lambda c: (cm[c], CATALOG.index(c)))
        choice = {}
        for q in qids:
            p = profs.get(q, {}).get("profile")
            choice[q] = select(model.predict(p) if p else None, ck["theta"], order)
        r = evaluate(name, qids, choice, table, prof_tokens)
        r["theta"] = ck["theta"]
        results.append(r)

    # R2: in-domain, 2-fold cross-fitting stratified by question type
    rng = random.Random(0)
    by_type = defaultdict(list)
    for q in qids:
        by_type[qtype[q]].append(q)
    fold = {}
    for t in sorted(by_type):
        qs = sorted(by_type[t])
        rng.shuffle(qs)
        for i, q in enumerate(qs):
            fold[q] = i % 2
    choice, thetas = {}, []
    for k in (0, 1):
        train = [q for q in qids if fold[q] != k]
        test = [q for q in qids if fold[q] == k]
        fp, fl = [], []
        for q in train:
            best = max(table[q][c]["score"] for c in CATALOG)
            p = profs.get(q, {}).get("profile")
            if best <= 0 or p is None:
                continue
            fp.append(p)
            fl.append({c: table[q][c]["score"] >= best for c in CATALOG})
        model = TableModel(5.0).fit(fp, fl)
        cm = {c: float(np.mean([table[q][c]["tokens"] for q in train])) for c in CATALOG}
        overhead = float(np.mean([prof_tokens.get(q, 0) for q in train]))
        order = sorted(CATALOG, key=lambda c: (cm[c], CATALOG.index(c)))
        probs = {q: (model.predict(profs[q]["profile"])
                     if profs.get(q, {}).get("profile") else None) for q in train}
        feasible = [t for t in THETA_GRID
                    if np.mean([cm[select(probs[q], t, order)] + overhead for q in train])
                    <= cm[TARGET] + 1e-9]
        theta = max(feasible) if feasible else 0.0
        thetas.append(theta)
        for q in test:
            p = profs.get(q, {}).get("profile")
            choice[q] = select(model.predict(p) if p else None, theta, order)
    r = evaluate("R2_in_domain_crossfit", qids, choice, table, prof_tokens)
    r["theta_per_fold"] = thetas
    results.append(r)

    # published RAPTOR at the target budget, for reference
    base = {q: TARGET for q in qids}
    r = evaluate("fixed collapsed@1000 (RAPTOR as published)", qids, base, table, {})
    results.append(r)
    report["routers"] = results
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ds}_report.json").write_text(json.dumps(report, indent=2))

    print(f"\n=== {ds}: n={len(qids)}  invalid profiles={report['invalid_profiles']}")
    print(f"{'config':18}{'judge':>7}{'f1':>7}{'tokens':>8}")
    for c, v in fixed.items():
        print(f"{c:18}{v['judge']:7.3f}{v['f1']:7.3f}{v['tokens']:8.0f}")
    o = report["oracle_pick"]
    print(f"oracle pick: judge {o['judge']:.3f}, cheapest-correct tokens "
          f"{o['mean_tokens_cheapest_correct']:.0f}, all-fail {o['all_fail']}")
    for r in results:
        s = r["score"]
        print(f"\n{r['router']}: tokens {r['mean_tokens']:.0f}  judge {s['router']:.3f} vs "
              f"frontier {s['frontier']:.3f} [{s['frontier_at_cost']}]  "
              f"Δ {s['delta']:+.3f} CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] -> {s['verdict']}")
        f = r["f1"]
        print(f"   F1 Δ {f['delta']:+.3f} CI [{f['ci95'][0]:+.3f}, {f['ci95'][1]:+.3f}]  "
              f"picks {r['picks']}" + (f"  θ {r.get('theta', r.get('theta_per_fold'))}"
                                       if 'theta' in r or 'theta_per_fold' in r else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "analyze"])
    ap.add_argument("dataset", choices=["musique", "multihop_rag"])
    a = ap.parse_args()
    profile(a.dataset) if a.cmd == "profile" else analyze(a.dataset)
