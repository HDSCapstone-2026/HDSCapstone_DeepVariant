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
| `workflows/deepvariant_federated/flower_app` | Flower proof-of-concept for federated learning on HPC |
| `reports` | Result summaries |

## Data and tools

- **Centralized baseline data:** 1000Genomes WES phase 2 (N = 2,553)
- **Federated WES design:** matched 1KGP exome reads and high-coverage WGS genotype labels on chr1–19; the 20% family-disjoint test cohort and WES manifests still require staging and audit. See the [cohort plan](./workflows/deepvariant_federated/config/cohort_sources.example.yaml).
- **Evaluation:** held-out 1KGP WES calls are not independently verified truth; GIAB remain separate benchmarks for performance where applicable.
- **Regions:** Whole exomes from EBI
- **Software:** Parabricks [v4.7.1-1], DeepVariant training [1.10.0-gpu], training-example preparation [deepvariant_train:4.3.2-1], GATK, GLnexus [v1.4.3], hap.py, Nextflow
- **Environment:** Brev (NVIDIA cloud compute)

## Action Items (30-Oct)
1. Evaluate WES fine-tuning configurations over the whole 1KGP cohort (Adriana) --> **IN PROGRESS**
2. Build the post-aggregation evaluation layer and adapt the federated workflow to the WES pipeline. (Alex) --> **COMPLETED**
3. Compare fine-tuning over centralized v. federated setting (Adriana & Alex) --> **IN PROGRESS**

## Updates (06-Nov-2026)
- **Compute Resoources**
    - Ran central & federated pipelines using NVIDIA remote compute
    - CRAM downloads were slower than expected, ~854 examples created from primarily AFR and AMR samples
- **DeepVariant Pipeline:** 
    - Conducted finetuning over 200-sample population from 1KGP
    - Quality score issue persists, QUAL recalibration may be necessary for joint genotyping step
    - Freezing layers during the finetuning process mitigates the previously observed drop in performance, but new training runs suggest model may be too stagnant when training only the classifier head
    - Finetuning process has been validated on new cluster, full-run pending compute resources (see [training_evaluation_results](./workflows/deepvariant_centralized/training_evaluation_results/small_150/) for most recent findings)
- **Flower Orchestration Pipeline**
    - Added site-scoped Flower dispatch, a DeepVariant 1.10 FedProx source hook, strict weighted aggregation, checkpoint bundle helpers, and server-side model inference/hap.py orchestration in the separate [federated workflow](./workflows/deepvariant_federated/README.md).
    - The image tags match the centralized setup. The 5-site, 2-round pilot uses its centralized WES training settings and explicit `mu=0.01`.
    - The workflow remains blocked from a real run until the FedProx patch/optimizer behavior and checkpoint/EMA reconstruction are validated on Cannon and the public candidate WES cohort is staged and audited. No federated result is available; see the [comparison status](./reports/happy/deepvariant/federated_comparison_status.md).

## In Progress
- Create new cloud compute instances for full run; transition to CPU-only node for downloads and transfer remaining cohort data
- Assess potential for increased compute resources to complete all evaluation and benchmarking steps 

## Planned
- Finetune DeepVariant on whole cohort and individual silos as a baseline (centralized)
- Complete all benchmarking 
- Assess deployment needs and ensure all requirements are met for MVP

## Project Outline
### Scaling and Validation Strategy
- **Priority 1: Federated Variant Calling with WES Data**
    - Fine-tune DeepVariant with increasing granularity
        1. Start by fine-tuning across fully-centralized cohort (no federation)
        2. Federated fine-tuning across 5 super-population enriched silos (AMR, AFR, EAS, EUR, SAS)
        3. Increase number of silos for fine-tuning (26 population-enriched silos; 1 for each constituent population in 1KGP cohort)
- **Benchmarking & Stress Testing**
    - Evaluate federated performance against centralized (ceiling) and single-silo performance, evaluating precision, recall, and F1 across populations
    - Compare performance over increasing number of silos (2 --> ~30), varying silo population-enrichment setups
- **Maintenance & Deployment**
    - Containerize federated pipeline for deployment on St. Jude Cloud
    - Establish guardrails, including safeguards to protect against performance degradation and data drift
- **Future Extensions**
    - Once we establish a working federated training pipeline, we will explore additional applications, including:
        - Federated joint genotyping and downstream variant quality filtering (e.g. VQSR)
        - Federated variant calling using Oxford Nanopore (ONT) long-read sequencing data and WGS.

### Division of Responsibilities
**Adriana**: DeepVariant Fine-Tuning
- Develop and validate the DeepVariant fine-tuning workflow, including training configurations, model evaluation, and adaptation to local silo training

**Alex**: Silo construction & Flower integration
- Build the population-enriched silo creation pipeline, incorporating population composition and family relationships
- Set up the Flower federated learning framework to orchestrate local training and global model aggregation.
