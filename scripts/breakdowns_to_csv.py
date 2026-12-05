"""Flatten per-bucket breakdowns from summary.json into tidy CSVs per run.

Each experiment's summary.json has:
  metrics_by_type  -> MuSiQue graph structure (2hop/3hop1/...) or MultiHop-RAG query type
  metrics_by_hops  -> hop count (2/3/4)
Each bucket carries: n, judge, f1, em, retrieval_recall, all_gold_retrieved.

Per run dir (run name = filename, so run/dataset columns are omitted):
  <run>.csv         full: both breakdowns; cols include breakdown + index_llm, bucket col
  <run>__hops.csv   only hops; no breakdown/index_llm; bucket column renamed to `hops`
  <run>__type.csv   only type; no breakdown/index_llm; bucket column renamed to `type`

Usage:
  python scripts/breakdowns_to_csv.py results/musique_gpt4omini results/multihop_rag_gpt4omini
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

BREAKDOWNS = {"metrics_by_type": "type", "metrics_by_hops": "hops"}
METRICS = ["n", "judge", "f1", "em", "retrieval_recall", "all_gold_retrieved"]
FULL_FIELDS = ["method", "llm", "index_llm", "breakdown", "bucket"] + METRICS


def rows_from_summary(sp: Path) -> list[dict]:
    s = json.loads(sp.read_text())
    ident = {"method": s.get("method"), "llm": s.get("llm"), "index_llm": s.get("index_llm")}
    out = []
    for key, label in BREAKDOWNS.items():
        for bucket, m in (s.get(key) or {}).items():
            row = dict(ident, breakdown=label, bucket=bucket)
            for c in METRICS:
                row[c] = m.get(c)
            out.append(row)
    return out


def _sort_key(r):
    b = r["bucket"]
    return (r["method"] or "", r["breakdown"],
            (0, int(b)) if str(b).isdigit() else (1, str(b)))


def _write_full(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FULL_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=_sort_key))
    print(f"wrote {path}  ({len(rows)} rows)")


def _write_split(rows, path, bucket_col):
    """Split file: drop breakdown + index_llm, rename `bucket` -> bucket_col."""
    fields = ["method", "llm", bucket_col] + METRICS
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=_sort_key):
            out = {"method": r["method"], "llm": r["llm"], bucket_col: r["bucket"]}
            out.update({c: r[c] for c in METRICS})
            w.writerow(out)
    print(f"wrote {path}  ({len(rows)} rows)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    args = ap.parse_args(argv)
    for d in map(Path, args.run_dirs):
        if not d.is_dir():
            print(f"skip (not a dir): {d}"); continue
        rows = []
        for sp in sorted(d.glob("*/summary.json")):
            rows.extend(rows_from_summary(sp))
        if not rows:
            print(f"no breakdowns found in {d}"); continue
        _write_full(rows, d / f"{d.name}.csv")
        _write_split([r for r in rows if r["breakdown"] == "hops"],
                     d / f"{d.name}__hops.csv", "hops")
        _write_split([r for r in rows if r["breakdown"] == "type"],
                     d / f"{d.name}__type.csv", "type")


if __name__ == "__main__":
    main()
