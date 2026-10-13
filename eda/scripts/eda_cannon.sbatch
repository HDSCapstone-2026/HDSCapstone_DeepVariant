#!/usr/bin/env bash
# Cannon-first, ordered EDA table pipeline.
# EDA_BED and EDA_BENCHMARK_BED must be normalized to the chr20-22 scope.
# Configure paths with EDA_ROOT, EDA_SAMPLES, EDA_PEDIGREE, EDA_BED, EDA_FAI, etc.
#SBATCH --job-name=dragen-eda
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/eda_%j.out
#SBATCH --error=logs/eda_%j.err
set -euo pipefail
: "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$SLURM_SUBMIT_DIR"
root=${EDA_ROOT:-eda}; py=${EDA_PYTHON:-python3}; scripts="$root/scripts"
mkdir -p "$root"/{data/raw_metadata,data/interim,data/processed,external/giab,notebooks,figures,tables} logs

if [[ -n "${EDA_S3_INVENTORY:-}" ]]; then "$py" "$scripts/inventory_s3.py" --input "$EDA_S3_INVENTORY"; else "$py" "$scripts/inventory_s3.py"; fi
if [[ -n "${EDA_PEDIGREE:-}" ]]; then "$py" "$scripts/parse_igsr_metadata.py" --samples "${EDA_SAMPLES:?Set EDA_SAMPLES to IGSR sample metadata TSV}" --pedigree "$EDA_PEDIGREE" --population-output "$root/data/processed/population_metadata.tsv" --family-output "$root/data/processed/family_membership.tsv"; else "$py" "$scripts/parse_igsr_metadata.py" --samples "${EDA_SAMPLES:?Set EDA_SAMPLES to IGSR sample metadata TSV}" --population-output "$root/data/processed/population_metadata.tsv" --family-output "$root/data/processed/family_membership.tsv"; fi
"$py" "$scripts/build_manifest.py" --population "$root/data/processed/population_metadata.tsv" --family "$root/data/processed/family_membership.tsv" --inventory "$root/data/interim/s3_inventory.tsv" --output "$root/data/processed/sample_manifest.tsv"
"$py" "$scripts/validate_headers.py" --manifest "$root/data/processed/sample_manifest.tsv" --output "$root/data/processed/validation_report.json"
"$py" "$scripts/generate_summary_tables.py" --inventory "$root/data/interim/s3_inventory.tsv" --manifest "$root/data/processed/sample_manifest.tsv" --tables "$root/tables" --summary "$root/EDA_SUMMARY.md"
if [[ -n "${EDA_BED:-}" && -s "$EDA_BED" ]]; then if [[ -n "${EDA_FAI:-}" ]]; then "$py" "$scripts/summarize_bed.py" --bed "$EDA_BED" --fai "$EDA_FAI" --output "$root/tables/callable_region_summary.tsv"; else "$py" "$scripts/summarize_bed.py" --bed "$EDA_BED" --output "$root/tables/callable_region_summary.tsv"; fi; fi
if [[ -n "${EDA_BED:-}" && -n "${EDA_BENCHMARK_BED:-}" && -s "$EDA_BENCHMARK_BED" ]]; then "$scripts/intersect_regions.sh" "$EDA_BED" "$EDA_BENCHMARK_BED" "$root/tables/benchmark_region_overlap.tsv"; fi
if [[ -n "${EDA_HAPPY_SUMMARY:-}" && -s "$EDA_HAPPY_SUMMARY" ]]; then "$py" "$scripts/parse_happy.py" --input "$EDA_HAPPY_SUMMARY" --sample "${EDA_BENCHMARK_SAMPLE:-NA12878}" --output "$root/tables/benchmark_accuracy.tsv"; fi
if [[ -n "${EDA_BCFTOOLS_STATS:-}" && -s "$EDA_BCFTOOLS_STATS" ]]; then "$py" "$scripts/parse_bcftools_stats.py" --input "$EDA_BCFTOOLS_STATS" --output "$root/tables/sample_variant_metrics.tsv"; fi
if [[ -n "${EDA_JOINT_VCF:-}" && -s "$EDA_JOINT_VCF" ]]; then "$py" "$scripts/calculate_variant_tables.py" --vcf "$EDA_JOINT_VCF" --manifest "$root/data/processed/sample_manifest.tsv" --sample-output "$root/tables/sample_variant_metrics.tsv" --population-output "$root/tables/population_variant_metrics.tsv" --af-output "$root/tables/allele_frequency_spectrum.tsv"; else "$scripts/calculate_population_af.sh" "" "$root/tables/allele_frequency_spectrum.tsv"; fi
"$py" "$scripts/build_site_splits.py" --manifest "$root/data/processed/sample_manifest.tsv" --output "$root/tables/federated_site_summary.tsv"
"$py" "$scripts/generate_summary_tables.py" --inventory "$root/data/interim/s3_inventory.tsv" --manifest "$root/data/processed/sample_manifest.tsv" --tables "$root/tables" --summary "$root/EDA_SUMMARY.md"
printf 'EDA_PIPELINE_COMPLETE\n'
