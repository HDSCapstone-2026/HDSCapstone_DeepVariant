#!/usr/bin/env python3
"""Normalize hap.py summary CSVs into benchmark_accuracy.tsv."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
from common import NA, write_tsv
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input", type=Path, required=True); ap.add_argument("--output", type=Path, default=Path("eda/tables/benchmark_accuracy.tsv")); ap.add_argument("--sample", default=NA); args=ap.parse_args()
    with args.input.open(newline="") as h: rows=list(csv.DictReader(h))
    out=[]
    for r in rows:
        typ=r.get("Type", r.get("type", NA)); out.append({"sample_id":args.sample, "variant_class":typ, "tp":r.get("TRUTH.TP", r.get("TP", NA)), "fp":r.get("QUERY.FP", r.get("FP", NA)), "fn":r.get("TRUTH.FN", r.get("FN", NA)), "precision":r.get("METRIC.Precision", r.get("Precision", NA)), "recall":r.get("METRIC.Recall", r.get("Recall", NA)), "f1":r.get("METRIC.F1_Score", r.get("F1", NA))})
    write_tsv(args.output,out,["sample_id","variant_class","tp","fp","fn","precision","recall","f1"]); print(f"benchmark_rows={len(out)}")
if __name__ == "__main__": main()
