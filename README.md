# Federated Learning and Evaluation for Joint Variant Calling using DeepVariant
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang



## Current Status
- CRAM region-streaming from S3 (no local full-file downloads)

### gatk
- [overview]

### deepvariant_centralized
- DeepVariant variant calling (GPU-accelerated via Singularity)
- hap.py/vcfeval accuracy validation against GIAB (NA12878/HG001)
- Region-restricted confident-BED intersection for meaningful accuracy metrics

## Planned
- Joint genotyping step with [GLNexus](https://github.com/dnanexus-rnd)
- DeepVariant fine-tuning on 1000Genomes & GIAB
- Federated silo partitioning logic for training and joint genotyping