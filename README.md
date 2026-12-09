# Federated Learning and Evaluation for Joint Variant Calling using DeepVariant
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Alex Wang

This project fine-tunes Google's DeepVariant on population-diverse whole-exome sequencing (WES) data from the 1000 Genomes Project (1KGP) and tests whether federated fine-tuning across population-enriched silos (Flower + FedProx) can match centralized fine-tuning without pooling raw genomic data.

## Current Status (08-Dec-2026)
- **Centralized fine-tuning:** Four full fine-tuning runs completed on the 1,000-exome training cohort, each evaluated on 50 held-out 1KGP exomes and on GIAB HG001–HG007
    - Training only the classifier head keeps accuracy at the stock level on GIAB (F1 within ±0.001) and gives a small gain against 1KGP labels (SNP F1 +0.002–0.003). Learning-rate schedule, a longer warmup (15,000 steps) and longer training (6 epochs) made no meaningful difference
    - Also unfreezing the last Inception block (`mixed10`) improves agreement with the 1KGP labels (INDEL F1 +0.09) but loses accuracy on GIAB truth (INDEL F1 −0.22)
- **Open issue, call quality (QUAL):** Every fine-tuned model calls with much lower confidence than the stock model (median QUAL ~10–14 vs 24.8), so a standard QUAL >= 10 filter removes many true calls. The drop happens before the first validation checkpoint (step 2,560), even with a learning rate below 2e-5, and no schedule or training length changes it. The most likely cause is the 1KGP labels' missing variants, which train as hom-ref (inferred, not yet tested)
- **Federated fine-tuning:** The run1050 containerized Flower/FedProx pilot completed two rounds for a balanced and an imbalanced five-silo assignment (classifier head only). Both federated models are within ~0.1 percentage points of the centralized head-only model's pooled F1 on the 1KGP test set
- **Compute:** Centralized runs now execute on the St. Jude Slurm HPC; the federated pilot ran on Brev (NVIDIA cloud compute)

## Key Results
*Table 1: F1 by test set (hap.py on each sample's whole-exome VCF, pooled over samples; no joint genotyping)*
| Model | Trainable layers | 1KGP SNP | 1KGP INDEL | GIAB SNP | GIAB INDEL | Median QUAL |
|---|---|---|---|---|---|---|
| Stock DeepVariant 1.10 WES | – | 0.8994 | 0.4860 | 0.9888 | 0.9567 | 24.8 |
| Centralized, constant LR | head | 0.9019 | 0.4892 | 0.9885 | 0.9574 | ~10 |
| Centralized, short warmup + decay | head | 0.9014 | 0.4879 | 0.9887 | 0.9579 | ~10 |
| Centralized, long warmup + decay, 6 epochs | head | 0.9020 | 0.4894 | 0.9884 | 0.9570 | ~10 |
| Centralized, long warmup + decay, 3 epochs | head + `mixed10` | 0.9255 | 0.5742 | 0.9685 | 0.7356 | ~14 |
| Federated FedProx, balanced silos (round 2) | head | 0.9007 | 0.4878 | – | – | – |
| Federated FedProx, imbalanced silos (round 2) | head | 0.9008 | 0.4877 | – | – | – |

- **1KGP** = 50 held-out exomes scored against 1KGP labels. These labels are not independent truth and likely miss many real variants (est. ~50% of exome indels), which explains the low INDEL F1 for every model
- **GIAB** = HG001–HG007 scored against NIST v4.2.1 truth (the gold-standard benchmark)
- The federated models have not yet been evaluated on GIAB or for QUAL. The federated pilot used one seed, two rounds and an unaudited family map, so its comparison is descriptive

**Sources:**
- Centralized fine-tuning: [training_evaluation_results](./workflows/deepvariant_centralized/training_evaluation_results/README.md); the three-run comparison including the long-warmup run is in [comparison_headonly](./workflows/deepvariant_centralized/training_evaluation_results/comparison_headonly/)
- Federated pilot: [run1050 round 2 report](./reports/run1050_round2_balanced_mixed_centralized_2026-11-15.md)

## Repository Layout
| Path | Contents |
|---|---|
| `workflows/deepvariant_centralized` | Centralized DeepVariant fine-tuning and evaluation (Nextflow + Slurm; profiles for FASRC Cannon, Brev and St. Jude HPC) |
| `workflows/deepvariant_centralized/training_evaluation_results` | Per-run notes, validation curves and cross-run comparisons |
| `workflows/deepvariant_federated` | Flower/FedProx federated DeepVariant workflow: configs, manifests, schemas and Brev runners |
| `workflows/deepvariant_federated/flower_app` | Installable Flower app (`federated_variant_calling`) with tests |
| `workflows/gatk_centralized`, `workflows/gatk_joint_vqsr` | GATK baseline and joint genotyping with VQSR |
| `reports` | Result summaries, including the federated pilot reports |
| `docs` | Design specs, Flower architecture and runbook, and the Flower integration audit |
| `eda` | Exploratory analysis of the cohort and manifest-building scripts |
| `slurm`, `scripts`, `tests` | Cluster smoke tests, data download helper and GATK pipeline tests |

## Data and Tools
- **Cohort:** 1KGP phase 3 exomes (WES) from EBI, split by sample and balanced by superpopulation (AFR, AMR, EAS, EUR, SAS)
    - Train: 1,000 exomes (200 per superpopulation)
    - Validation: 50 exomes (10 per superpopulation)
    - Test: 50 exomes (10 per superpopulation), plus GIAB HG001–HG007
    - The federated pilot splits the same 1,000/50 development cohort across five silos and uses the same 50-exome test set (see the [federated README](./workflows/deepvariant_federated/README.md))
- **Labels:** 1KGP phase 3 GRCh38 callset restricted to the exome targets (training labels and 1KGP test comparator); GIAB NIST v4.2.1 (truth benchmark)
- **Regions:** Agilent capture targets on chr1–22 for calling; training examples and 1KGP scoring use Agilent ∩ 1KGP exome targets; GIAB scoring uses Agilent and the NIST high-confidence regions
- **Software:** Parabricks [v4.7.1-1], DeepVariant training [1.10.0-gpu], training-example preparation [deepvariant_train:4.3.2-1], Flower, GATK, GLnexus [v1.4.3], hap.py, Nextflow
- **Compute:** St. Jude Slurm HPC (current centralized runs), Brev (NVIDIA cloud compute; federated pilot and earlier centralized runs), FASRC Cannon (early development)

## Future Directions
- Identify the mechanism behind the drop in QUAL after fine-tuning, and whether QUAL recalibration or a lower QUAL threshold is needed for joint genotyping
- Explore more imbalanced silo setups, including FedProx vs FedAvg and an extreme imbalance (one silo holding 80% of training samples) as outlined in the [federated experiment plan](./workflows/deepvariant_federated/README.md#125-experiment-plan)
- Extend the methods to whole-genome sequencing (WGS) and Oxford Nanopore (ONT) long-read data
- Federated joint genotyping and downstream variant quality filtering (e.g. VQSR)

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

### Division of Responsibilities
**Adriana Manjon**: DeepVariant Fine-Tuning
- Develop and validate the DeepVariant fine-tuning workflow, including training configurations, model evaluation, and adaptation to local silo training

**Alex Wang**: Silo construction & Flower integration
- Build the population-enriched silo creation pipeline, incorporating population composition and family relationships
- Set up the Flower federated learning framework to orchestrate local training and global model aggregation.
