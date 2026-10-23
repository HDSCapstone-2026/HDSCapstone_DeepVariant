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
- **Truth sets:** 1000Genomes VCFs for training, validation, and initial test; GIAB and Platinum Genomes for final evaluation
- **Regions:** hg38 callable regions from the [GATK resource bundle](https://gatk.broadinstitute.org/hc/en-us/articles/360035890811-Resource-bundle)
- **Software:** Parabricks [v4.4.7-1], DeepVariant [latest-gpu], GATK, GLnexus [v1.4.3], hap.py, Nextflow
- **Environment:** FASRC (Slurm); storage limited to 100 GB

## Action Items (16-Oct)
1. Adapt NVIDIA proposal for this project and submit request for more compute (Adriana, Alex, & Santiago) --> **COMPLETED**
2. Evaluate WES fine-tuning and evaluation pipeline; begin centralized fine-tuning (Adriana) --> **IN PROGRESS**
3. Complete E2E federated training run across silos (Alex) --> **IN PROGRESS (four-silo aggregation smoke validated; fresh training and evaluation remain)**
5. Connect with Xun to review updated silo-building implementation and finetuning strategy (Adriana & Alex) --> **COMPLETED**

## Updates (23-Oct-2026)
- **Compute Application**
    - Submitted to NVIDIA by Santiago Romero Brufau; awating response
- **DeepVariant Pipeline:** 
    - Explored finetuning performance over several configurations of DeepVariant
    - Finetuning process has been validated, final configuration still to be determined (see [./ft_pilot](./workflows/deepvariant_centralized/ft_pilot) for current findings)
- **Flower Orchestration Pipeline**
    - Completed a one-round `DeepVariantStrictFedAvg` aggregation smoke with four logical 1KGP silos: AFR, AMR, EUR, and SAS. Each used one training sample and one tune/validation sample from chr22:33841715-34841714; EAS was excluded from this bounded run.
    - Flower received four client updates with no failures and committed `global_round_0001`, aggregating 12,101 training examples. The clients replayed previously completed local-update artifacts, so this validated Flower replies, FedAvg aggregation, and checkpoint commit without repeating local training.
    - The orchestration ran as a Flower simulation on Cannon under Slurm. Federated evaluation was disabled (`fraction_evaluate=0.0`), so model performance has not yet been measured. A fresh run that launches training through Flower and evaluation across all five silos remains to be validated.

## In Progress
- Finalize fine-tuning strategy based on early results

## Planned
- Fine-tune DeepVariant on whole cohort and individual silos as a baseline (centralized)
- Compare centralized and federated results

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
