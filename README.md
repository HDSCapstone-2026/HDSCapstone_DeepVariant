# Federated Learning and Evaluation for Joint Variant Calling using DeepVariant
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

**Status:** Centralized baselines for DeepVariant and GATK are working end to end on a small test region. Federated components are in development.

## Repository Layout
| Path | Contents |
|---|---|
| `workflows/deepvariant_centralized` | DeepVariant baseline (Nextflow + Slurm) |
| `workflows/deepvariant_federated` | Separate Flower/DeepVariant FedProx implementation with isolated storage; WES and checkpoint compatibility gates remain closed |
| `workflows/gatk_centralized`, `workflows/gatk_joint_vqsr` | GATK baseline and joint genotyping with VQSR |
| `federated_variant_calling` | Flower proof-of-concept for federated learning on HPC |
| `reports` | Result summaries |

## Data and tools

- **Centralized baseline data:** 1000 Genomes DRAGEN reanalysis (version 4.4.7), AWS Open Data; the checked-in regions/manifests are WGS-style.
- **Federated WES candidate:** IGSR Phase 3 exome alignments on GRCh38, with sample-level capture targets and matched labels to be staged and audited before the Cannon pilot. See the [cohort plan](./workflows/deepvariant_federated/config/cohort_sources.example.yaml).
- **Truth sets:** 1000Genomes VCFs for training; GIAB and Platinum Genomes for evaluation
- **Regions:** hg38 callable regions from the [GATK resource bundle](https://gatk.broadinstitute.org/hc/en-us/articles/360035890811-Resource-bundle)
- **Software:** DeepVariant [latest-gpu], GATK, GLnexus [v1.4.3], hap.py, Nextflow
- **Environment:** FASRC (Slurm); storage limited to 100 GB

## Action Items (02-Oct)
1. Adapt NVIDIA proposal for this project and submit request for more compute (Adriana, Alex, & Santiago)
2. Switch to NVIDIA Parabricks container for variant calling to speed up inference (Adriana)
3. EDA and Modeling Plan (for HDSC325 course) (Adriana & Alex)
4. Set up Flower skeleton and explore partitioning logic (Alex)

## Updates (09-Oct-2026)
- **DeepVariant Pipeline:** 
    - Added a fine-tuning step using 1000Genomes data using, joint genotyping step using GLnexus, and hap.py evaluation 
    - Switched from Google to NVIDIA Parabricks container for DeepVariant `make_examples` and `call_variants` steps, set up fine-tuning with GPU-acceleration
- **EDA**
    - Explored ancestry of 1KGP cohort, and established preliminary plan for silo stratification
    - Created `build_population_silos.py` to stratify based on variant distribution across populations (see [Population Siloing Overview](./federated_variant_calling/POPULATION_SILOING_README.md))
- **Federated Learning** 
    - Added [Flower skeleton](./federated_variant_calling/README.md) as a proof of concept for federated learning on HPC, training a small PyTorch classifier on a non-genomic test dataset.
- **Outlined priority and stretch goals for the project** (see below)

## Updates (26-Oct-2026)
- Added site-scoped Flower dispatch, a DeepVariant 1.10 FedProx source hook, strict weighted aggregation, checkpoint bundle helpers, and server-side model inference/hap.py orchestration in the separate [federated workflow](./workflows/deepvariant_federated/README.md).
- The image tags match the centralized setup. The 5-site, 2-round pilot uses its centralized WGS training settings and explicit `mu=0.01`.
- The workflow remains blocked from a real run until the FedProx patch/optimizer behavior and checkpoint/EMA reconstruction are validated on Cannon and the public candidate WES cohort is staged and audited. No federated result is available; see the [comparison status](./reports/happy/deepvariant/federated_comparison_status.md).

## In Progress
- Assess compute requirements/availability for full-scale fine-tuning run on centralized pipeline
- Working with Santiago Romero Brufau to submit application for additional compute

## Planned
- Fine-tune DeepVariant on whole cohort and individual silos as a baseline
- Test implementation of DeepVariant across simulated sites using Flower skeleton

## Project Outline
### Scaling and Validation Strategy
- **Priority 1: Federated Variant Calling with WES Data**
    - Fine-tune DeepVariant with increasing granularity
        1. Start by fine-tuning across fully-centralized cohort (no federation)
        2. Federated fine-tuning across 5 super-population enriched silos (AMR, AFR, EAS, EUR, SAS)
        3. Increase number of silos for fine-tuning (26 population-enriched silos; 1 for each constituent population in 1KGP cohort)
    - Evaluate federated performance against centralized (ceiling) and single-silo performance, evaluating precision, recall, and F1 across populations
- **Priority 2: Federated Variant Calling with WGS Data**
    - Apply the same approach as in Priority 1, but with WGS data
- **Future Extensions**
    - Once we establish a working federated training pipeline, we will explore additional applications, including:
        - Federated joint genotyping and downstream variant quality filtering (e.g., VQSR)
        - Federated variant calling using Oxford Nanopore (ONT) long-read sequencing data.

### Division of Responsibilities
**Adriana**: DeepVariant Fine-Tuning
- Develop and validate the DeepVariant fine-tuning workflow, including training configurations, model evaluation, and adaptation to local silo training

**Alex**: Silo construction & Flower integration
- Build the population-enriched silo creation pipeline, incorporating population composition and family relationships
- Set up the Flower federated learning framework to orchestrate local training and global model aggregation.
