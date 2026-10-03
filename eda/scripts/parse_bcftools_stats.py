#!/usr/bin/env python3
"""Parse bcftools stats text, preserving unavailable fields as NA."""
from __future__ import annotations
import argparse, re
from pathlib import Path
from common import NA, write_tsv
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input", type=Path, required=True); ap.add_argument("--output", type=Path, default=Path("eda/tables/sample_variant_metrics.tsv")); ap.add_argument("--sample", default=NA); args=ap.parse_args()
    text=args.input.read_text(); values={}
    for line in text.splitlines():
        if line.startswith("SN\t"):
            fields=line.split("\t");
            if len(fields)>=4: values[fields[2].strip()] = fields[3].strip()
    row={"sample_id":args.sample, "total_variants":values.get("number of records",NA), "snvs":values.get("number of SNPs",NA), "insertions":values.get("number of indels",NA), "deletions":NA, "multiallelic_sites":values.get("number of multiallelic sites",NA), "heterozygous_calls":NA, "homozygous_alt_calls":NA, "het_hom_ratio":NA, "ti_tv":values.get("ts/tv ratio",NA), "snp_indel_ratio":NA}
    write_tsv(args.output,[row],list(row)); print(f"metrics_sample={args.sample}")
if __name__ == "__main__": main()
