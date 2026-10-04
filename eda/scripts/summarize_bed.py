#!/usr/bin/env python3
"""Summarize normalized 0-based, half-open BED intervals."""
from __future__ import annotations
import argparse, statistics
from pathlib import Path
from common import NA, write_tsv

def intervals(path):
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"): continue
        fields=line.split();
        if len(fields)<3: continue
        try: yield fields[0], int(fields[1]), int(fields[2])
        except ValueError: continue

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--bed", type=Path, required=True); ap.add_argument("--fai", type=Path); ap.add_argument("--output", type=Path, default=Path("eda/tables/callable_region_summary.tsv")); args=ap.parse_args()
    vals=list(intervals(args.bed)); lengths=[e-s for _,s,e in vals]; chrom={}
    for c,s,e in vals: chrom[c]=chrom.get(c,0)+(e-s)
    genome=sum(int(line.split("\t")[1]) for line in args.fai.read_text().splitlines() if len(line.split("\t"))>1) if args.fai and args.fai.exists() else None
    rows=[{"scope":"genome", "chromosome":NA, "interval_count":len(vals), "callable_bp":sum(lengths), "callable_fraction":(sum(lengths)/genome if genome else NA), "mean_interval_bp":(statistics.mean(lengths) if lengths else NA), "median_interval_bp":(statistics.median(lengths) if lengths else NA)}]
    rows += [{"scope":"chromosome", "chromosome":c, "interval_count":sum(1 for x,_,_ in vals if x==c), "callable_bp":bp, "callable_fraction":NA, "mean_interval_bp":NA, "median_interval_bp":NA} for c,bp in sorted(chrom.items())]
    write_tsv(args.output, rows, list(rows[0])); print(f"intervals={len(vals)}")
if __name__ == "__main__": main()
