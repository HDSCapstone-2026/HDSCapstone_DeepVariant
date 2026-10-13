# Cannon-first EDA

The raw-data inventory and table generation run on Cannon; notebooks consume the resulting TSV files only. Submit the ordered pipeline from the repository root:

```bash
export EDA_SAMPLES=/path/to/igsr_samples.tsv
export EDA_PEDIGREE=/path/to/pedigree.tsv       # optional
export EDA_S3_INVENTORY=/path/to/s3_inventory.txt # optional; otherwise aws is invoked
sbatch eda/scripts/eda_cannon.sbatch
```

The EDA analysis scope is chromosomes 20–22. Prepare the callable and benchmark BEDs with `scripts/prepare_chr20_22_regions.sh` before submission. Optional inputs include `EDA_BED`, `EDA_FAI`, `EDA_BENCHMARK_BED`, `EDA_HAPPY_SUMMARY`, `EDA_BCFTOOLS_STATS`, and `EDA_JOINT_VCF`. Missing optional inputs produce explicit `NA` outputs. The canonical machine-readable outputs are under `eda/tables/`, with validation and provenance under `eda/data/processed/`.
