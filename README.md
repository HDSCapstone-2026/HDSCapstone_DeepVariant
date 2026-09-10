# HDSCapstone_DeepVariant
HDSC325 Capstone Project 4: Federated Learning and Evaluation for Joint Variant Calling using DeepVariant

Authors:
Adriana Manjon
Hengyuan Wang

## GATK HPC baseline test

An interval-limited GATK workflow and Slurm compute script are available in
[workflows/gatk](workflows/gatk/README.md). The guide explains required analysis-ready
BAMs and reference files, submission commands, outputs and verification limits.

## Nextflow GATK baseline

[NF_gatk_baseline](NF_gatk_baseline/README.md) provides the GATK baseline as a
Nextflow DSL2 workflow with per-sample Slurm tasks, Singularity support, cohort
genotyping, execution reports and resumable runs.
