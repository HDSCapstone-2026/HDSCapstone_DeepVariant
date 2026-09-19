# Federated Learning and Evaluation for Joint Variant Calling using DeepVariant
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

## Updates (18-Sep-2026)
- Created baseline nextflow and slurm scripts to orchestrate variant calling pipeline (CRAM -> BAM -> gVCF -> benchmarking)
    - **GATK HPC Baseline Test**
        - The GATK baseline workflow and slurm compute scripts are availalable in [workflows/gatk](./workflows/gatk/README.md).
        - The guide explains required analysis-ready BAMs and reference files, submission commands, outputs and verification limits.
    - **DeepVariant Baseline Test**
        - The DeepVariant baseline workflow and slurm compute scripts are available in [workflows/deepvariant_centralized](./workflows/deepvariant_centralized/README.md).
        - This workflow establishes a baseline for variant calling using a gpu-accelerated version of DeepVariant, and the pipeline was tested on a small region of GIAB HG001 (NA12878).
        - The guide details how to set up and run the test pipeline on an HPC with a slurm scheduler.

## Planned
- Update DeepVariant pipeline to include a fine-tuning step using 1000Genomes data and GIAB
- Joint genotyping step with [GLNexus](https://github.com/dnanexus-rnd)
- Federated silo partitioning logic for training and joint genotyping
