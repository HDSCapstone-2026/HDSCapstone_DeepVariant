# Federated Learning and Evaluation for Joint Variant Calling using DeepVariant
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

**Status:** Centralized baselines for DeepVariant and GATK are working end to end on a small test region. Federated components are in development.

## Repository Layout
| Path | Contents |
|---|---|
| `workflows/deepvariant_centralized` | DeepVariant baseline (Nextflow + Slurm) |
| `workflows/gatk_centralized`, `workflows/gatk_joint_vqsr` | GATK baseline and joint genotyping with VQSR |
| `federated_variant_calling` | Flower proof-of-concept for federated learning on HPC |
| `reports` | Result summaries |

## Data and tools

- **Training data:** 1000Genomes DRAGEN reanalysis (version 4.4.7), AWS Open Data
- **Truth sets:** 1000Genomes VCFs for training; GIAB and Platinum Genomes for evaluation
- **Regions:** hg38 callable regions from the [GATK resource bundle](https://gatk.broadinstitute.org/hc/en-us/articles/360035890811-Resource-bundle)
- **Software:** DeepVariant [latest-gpu], GATK, GLnexus [v1.4.3], hap.py, Nextflow
- **Environment:** FASRC (Slurm); storage limited to 100 GB

## Updates (02-Oct-2026)
- **DeepVariant Pipeline:** Added a fine-tuning step using 1000Genomes data, joint genotyping step using GLnexus, and hap.py evaluation 
- **GATK Pipeline:** Added VQSR filtering, joint genotyping step, and hap.py evaluation
- **Preliminary Results:** a comparison of stock DeepVariant, fine-tuned DeepVariant, and GATK + VQSR on GIAB HG001 (NA12878), chr20:1000000-2000000, is in [reports/NA12878_chr20_1mb_comparison.md](./reports/NA12878_chr20_1mb_comparison.md). These are single-sample, single-region results.
- comparison of preliminary results are available [here](./reports/NA12878_baseline_comparison.md)

### GATK baseline
- Workflows and Slurm scripts: [gatk_centralized](./workflows/gatk_centralized/README.md) and [gatk_joint_vqsr](./workflows/gatk_joint_vqsr/README.md).
- The guide explains required analysis-ready BAMs and reference files, submission commands, outputs and verification limits.

### DeepVariant baseline
- Workflow and Slurm scripts: [deepvariant_centralized](./workflows/deepvariant_centralized/README.md).
- Establishes a baseline using GPU-accelerated DeepVariant, tested on a small region of GIAB HG001 (NA12878).
- The guide details how to set up and run the test pipeline on an HPC with a slurm scheduler.

### Federated learning
- Added a [Flower skeleton](./federated_variant_calling/README.md) as a proof of concept for federated learning on HPC, training a small PyTorch classifier on a non-genomic test dataset.

## In Progress
- Fine-tune DeepVariant on larger cohort subset
- Assess compute requirements/availability for full-scale fine-tuning run on centralized pipeline

## Planned
- Federated silo partitioning logic for training and joint genotyping
- Test implementation of DeepVariant across simulated sites using Flower skeleton
