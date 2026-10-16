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

## Action Items (09-Oct)
1. Adapt NVIDIA proposal for this project and submit request for more compute (Adriana, Alex, & Santiago) --> **IN PROGRESS**
2. Create WES fine-tuning and evaluation pipeline; begin centralized fine-tuning (Adriana) --> **COMPLETED**
3. Evaluate Federated aggregation strategies (FedAvg v. FedProx) (Adriana & Alex) --> **COMPLETED**
5. Silo builder logic (Alex)
    - Update silo builder logic in line with previous discussions --> **COMPLETED**
    - Connect with Xun for further discussion and alignment --> **Planned for next week**
4. Validate Flower app implementation on small subset of 1KGP Cohort (Alex) --> **IN PROGRESS**

## Updates (16-Oct-2026)
- **DeepVariant Pipeline:** 
    - Converted the DeepVariant pipeline for compatibility with WES data
    - Sourced WES data for 1KGP cohort and GIAB
    - Currently running fine-tuning step on 1KGP using Parabricks with WES configuration, joint genotyping step using GLnexus, and hap.py evaluation 
- **FedAvg vs. FedProx**
    - ⁠Conducted a first-pass comparison of FedAvg and FedProx
    - ⁠Preliminary findings suggest that *FedProx may be better suited* to our population-enriched, non-IID silo setup due to its ability to mitigate client drift under data heterogeneity.
- **Flower Orchestration Pipeline**
    - ⁠Refined the Flower pipeline structure to incorporate asset preparation and preprocessing steps.
    - ⁠Adapted the pipeline to integrate centralized DeepVariant (DV) execution, silo building, and data distribution.
    - ⁠The updated architecture is conceptually complete, but end-to-end execution has not yet been validated.

## In Progress
- Assess compute requirements/availability for full-scale fine-tuning run on centralized pipeline
- Working with Santiago Romero Brufau to submit application for additional compute
- Fine-tune DeepVariant on whole cohort and individual silos as a baseline

## Planned
- Test implementation of DeepVariant across simulated sites using Flower skeleton.
- ⁠Connect with Xun to review updated silo-building implementation.
- Finalize the FedAvg vs. FedProx assessment on real data
- Complete a successful end-to-end (E2E) test of Flower app by early next week.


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
