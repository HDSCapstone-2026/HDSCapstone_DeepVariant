#!/usr/bin/env python3
"""Create one canonical row per biological sample from metadata and inventory."""
from __future__ import annotations
import argparse
from pathlib import Path
from common import NA, first, read_tsv, write_tsv

COLUMNS = ["sample_id", "cohort", "source_dataset", "population", "superpopulation", "sex", "family_id", "father_id", "mother_id", "is_trio_child", "is_related", "sequencing_type", "sequencing_platform", "reference_build", "coverage_target", "cram_uri", "cram_size_bytes", "crai_uri", "vcf_uri", "vcf_size_bytes", "gvcf_uri", "callable_bed_uri", "truth_vcf_uri", "truth_bed_uri", "giab_sample_id", "platinum_sample_id", "has_cram", "has_vcf", "has_gvcf", "has_truth", "has_callable_region"]

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--population", type=Path, required=True); ap.add_argument("--family", type=Path); ap.add_argument("--inventory", type=Path, required=True); ap.add_argument("--output", type=Path, default=Path("eda/data/processed/sample_manifest.tsv")); args = ap.parse_args()
    pop = {r.get("sample_id", ""): r for r in read_tsv(args.population)}
    for row in read_tsv(args.family) if args.family else []: pop.setdefault(row.get("sample_id", ""), {}).update(row)
    assets = {}
    for row in read_tsv(args.inventory):
        sid = row.get("candidate_sample_id", NA); assets.setdefault(sid, {}).setdefault(row.get("asset_type", "OTHER"), []).append(row)
    sample_ids = sorted((set(pop) | set(assets)) - {"", NA})
    rows = []
    for sid in sample_ids:
        p = pop.get(sid, {}); a = assets.get(sid, {})
        def uri(kind): return a.get(kind, [{}])[0].get("s3_key", NA)
        def size(kind): return a.get(kind, [{}])[0].get("size_bytes", NA)
        row = {"sample_id": sid, **{c: first(p, c) for c in COLUMNS if c not in {"sample_id"}}}
        row.update({"cram_uri": uri("CRAM"), "cram_size_bytes": size("CRAM"), "crai_uri": uri("CRAI"), "vcf_uri": uri("VCF"), "vcf_size_bytes": size("VCF"), "gvcf_uri": uri("GVCF"), "callable_bed_uri": uri("BED")})
        row.update({"has_cram": str(bool(a.get("CRAM"))).lower(), "has_vcf": str(bool(a.get("VCF"))).lower(), "has_gvcf": str(bool(a.get("GVCF"))).lower(), "has_truth": str(first(p, "truth_vcf_uri") != NA).lower(), "has_callable_region": str(bool(a.get("BED")) or first(p, "callable_bed_uri") != NA).lower()})
        rows.append(row)
    write_tsv(args.output, rows, COLUMNS)
    print(f"manifest_samples={len(rows)} output={args.output}")

if __name__ == "__main__": main()
