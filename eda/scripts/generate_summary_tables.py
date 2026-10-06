#!/usr/bin/env python3
"""Assemble canonical EDA tables and a provenance-aware summary."""
from __future__ import annotations
import argparse, datetime, statistics
from pathlib import Path
from common import NA, read_tsv, write_tsv

REQUIRED = {
 "dataset_inventory.tsv": ["asset_type", "file_count", "total_bytes", "unique_samples"],
 "sample_manifest.tsv": ["sample_id", "cohort", "population", "superpopulation", "sex", "has_cram", "has_vcf", "has_gvcf", "has_truth", "has_callable_region"],
 "population_summary.tsv": ["superpopulation", "sample_count", "male_count", "female_count", "unknown_sex_count"],
 "family_summary.tsv": ["category", "sample_count"],
 "file_size_summary.tsv": ["asset_type", "file_count", "median_size_bytes", "iqr_size_bytes"],
 "callable_region_summary.tsv": ["scope", "chromosome", "interval_count", "callable_bp", "callable_fraction"],
 "benchmark_region_overlap.tsv": ["benchmark", "callable_bp", "benchmark_bp", "intersection_bp", "jaccard"],
 "benchmark_accuracy.tsv": ["sample_id", "variant_class", "tp", "fp", "fn", "precision", "recall", "f1"],
 "sample_variant_metrics.tsv": ["sample_id", "total_variants", "snvs", "insertions", "deletions", "multiallelic_sites", "heterozygous_calls", "homozygous_alt_calls", "het_hom_ratio", "ti_tv", "snp_indel_ratio"],
 "population_variant_metrics.tsv": ["superpopulation", "sample_count", "total_variants", "snvs", "indels", "heterozygous_calls", "homozygous_alt_calls", "het_hom_ratio", "private_variant_count", "private_variant_ratio", "ti_tv"],
 "allele_frequency_spectrum.tsv": ["population", "af_bin", "variant_count", "singleton_count", "private_variant_count", "private_variant_ratio"],
 "genotype_class_balance.tsv": ["scope", "population", "genotype_class", "genotype_count", "percent_all_calls", "percent_called_genotypes"],
 "federated_site_summary.tsv": ["site_id", "sample_id", "split_type", "superpopulation", "family_group", "assignment_seed", "benchmark_excluded", "family_leakage_check"],
}
MANIFEST_COLUMNS = ["sample_id", "cohort", "source_dataset", "population", "superpopulation", "sex", "family_id", "father_id", "mother_id", "is_trio_child", "is_related", "sequencing_type", "sequencing_platform", "reference_build", "coverage_target", "cram_uri", "cram_size_bytes", "crai_uri", "vcf_uri", "vcf_size_bytes", "gvcf_uri", "callable_bed_uri", "truth_vcf_uri", "truth_bed_uri", "giab_sample_id", "platinum_sample_id", "has_cram", "has_vcf", "has_gvcf", "has_truth", "has_callable_region"]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--inventory", type=Path, default=Path("eda/data/interim/s3_inventory.tsv")); ap.add_argument("--manifest", type=Path, default=Path("eda/data/processed/sample_manifest.tsv")); ap.add_argument("--tables", type=Path, default=Path("eda/tables")); ap.add_argument("--summary", type=Path, default=Path("eda/EDA_SUMMARY.md")); args=ap.parse_args(); args.tables.mkdir(parents=True,exist_ok=True)
    inv=read_tsv(args.inventory); manifest=read_tsv(args.manifest); by={}
    for r in inv: by.setdefault(r.get("asset_type",NA),[]).append(r)
    inventory_rows=[]; size_rows=[]
    for asset, rows in sorted(by.items()):
        sizes=[int(r["size_bytes"]) for r in rows if r.get("size_bytes","").isdigit()]; samples={r.get("candidate_sample_id") for r in rows if r.get("candidate_sample_id") not in {"",NA}}
        inventory_rows.append({"asset_type":asset,"file_count":len(rows),"total_bytes":sum(sizes),"unique_samples":len(samples)})
        q=statistics.quantiles(sizes,n=4) if len(sizes)>=2 else [NA,NA,NA]
        size_rows.append({"asset_type":asset,"file_count":len(rows),"median_size_bytes":statistics.median(sizes) if sizes else NA,"iqr_size_bytes":(q[2]-q[0] if sizes and q[0] != NA else NA)})
    write_tsv(args.tables/"dataset_inventory.tsv",inventory_rows,REQUIRED["dataset_inventory.tsv"]); write_tsv(args.tables/"file_size_summary.tsv",size_rows,REQUIRED["file_size_summary.tsv"]); write_tsv(args.tables/"sample_manifest.tsv",manifest,MANIFEST_COLUMNS)
    pops={}
    for r in manifest: pops.setdefault(r.get("superpopulation",NA),[]).append(r)
    pop_rows=[{"superpopulation":p,"sample_count":len(rs),"male_count":sum(r.get("sex") in {"male","M","1"} for r in rs),"female_count":sum(r.get("sex") in {"female","F","2"} for r in rs),"unknown_sex_count":sum(r.get("sex") not in {"male","M","1","female","F","2"} for r in rs)} for p,rs in sorted(pops.items())]
    write_tsv(args.tables/"population_summary.tsv",pop_rows,REQUIRED["population_summary.tsv"])
    cats={"trio_child":sum(r.get("is_trio_child")=="true" for r in manifest),"related":sum(r.get("is_related")=="true" for r in manifest),"unrelated_or_unknown":sum(r.get("is_related")!="true" for r in manifest)}
    write_tsv(args.tables/"family_summary.tsv",[{"category":k,"sample_count":v} for k,v in cats.items()],REQUIRED["family_summary.tsv"])
    missing=[]
    for name, cols in REQUIRED.items():
        path=args.tables/name
        if not path.exists(): write_tsv(path,[],cols); missing.append(name)
    stamp=datetime.datetime.now(datetime.timezone.utc).isoformat(); args.summary.parent.mkdir(parents=True,exist_ok=True); args.summary.write_text(f"# EDA Summary\n\nGenerated: `{stamp}`\n\n- Samples in canonical manifest: **{len(manifest)}**\n- Inventory records: **{len(inv)}**\n- Required tables: **{len(REQUIRED)}**\n- Tables created as unavailable placeholders: **{', '.join(missing) if missing else 'none'}**\n\nAll unavailable analyses remain `NA`; no missing resource is interpreted as zero. See `eda/data/processed/validation_report.json` for validation gates and the table files for provenance-specific outputs.\n")
    print(f"tables={len(REQUIRED)} summary={args.summary}")
if __name__ == "__main__": main()
