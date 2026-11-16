# RUN1050 Round 2: Balanced, Imbalanced-Mixed, and Centralized Comparison

**Status:** Completed. The federated evaluations use round-2 FedProx checkpoints and the same locked 50-sample test cohort as the centralized comparison. The evaluation completed on 2026-11-15 Eastern Time (2026-11-16 UTC).

## Cohort and run definitions

The development cohort contains 1,050 samples: 1,000 training and 50 tuning samples. The held-out evaluation cohort contains 50 1KGP exomes. The sample-ID SHA-256 is identical in all three result sets: `89fcadf78d2f8d6fe441b79e6c62ae8cbbbab575417dd48c4256d4a34da57e4f`.

| Arm | Training setup | Round-2 checkpoint |
| --- | --- | --- |
| Balanced FedProx | Five silos; 200 training and 10 tuning people per silo | `fedprox-round-0002-8dbc3d09202e7439` |
| Imbalanced-mixed FedProx | Five silos; S1–S5 have 100/100/200/300/300 training and 5/5/10/15/15 tuning people | `fedprox-round-0002-0a56111068039a4c` |
| Centralized | Centralized fine-tuned WES model from run600; selected at validation step 43,520 | Centralized fine-tuned checkpoint |

The two federated arms use seed 17, the same default centralized WES initialization, and two FedProx rounds with person-count-weighted aggregation. Each silo retains the same 20% mix of each superpopulation in both federated assignments. Thus, balanced versus imbalanced-mixed compares silo size imbalance; it does not compare population-composition differences across silos. The centralized checkpoint comes from a different training procedure and is a descriptive comparator.

## Concordance results

Scores are percentages. Pooled metrics sum TP, FP, and FN counts before calculating precision, recall, and F1. Macro metrics first combine SNP and INDEL counts within each sample, calculate each sample's score, and average equally across the 50 samples. For these calculations, only hap.py `ALL` rows are included; nested `PASS` rows are excluded to prevent double counting.

| Metric | Centralized fine-tuned | Balanced FedProx round 2 | Imbalanced-mixed FedProx round 2 |
| --- | ---: | ---: | ---: |
| Pooled precision, SNP + INDEL | 89.04% | 88.77% | 88.78% |
| Pooled recall, SNP + INDEL | 90.17% | 90.20% | 90.21% |
| **Pooled F1, SNP + INDEL** | **89.60%** | **89.48%** | **89.49%** |
| Macro sample precision, SNP + INDEL | 88.96% | 88.68% | 88.69% |
| Macro sample recall, SNP + INDEL | 89.99% | 90.01% | 90.02% |
| **Macro sample F1, SNP + INDEL** | **89.35%** | **89.23%** | **89.24%** |

| Variant class | Metric | Centralized fine-tuned | Balanced FedProx round 2 | Imbalanced-mixed FedProx round 2 |
| --- | --- | ---: | ---: | ---: |
| SNP | Precision | 89.69% | 89.43% | 89.44% |
| SNP | Recall | 90.70% | 90.72% | 90.74% |
| SNP | F1 | 90.19% | 90.07% | 90.08% |
| INDEL | Precision | 46.31% | 45.94% | 45.94% |
| INDEL | Recall | 51.83% | 51.99% | 51.98% |
| INDEL | F1 | 48.92% | 48.78% | 48.77% |

Using unrounded scores, imbalanced-mixed minus balanced pooled F1 is **+0.01 percentage points**; the macro sample F1 difference is also **+0.01 pp**. The SNP F1 difference is +0.01 pp and the INDEL F1 difference is −0.01 pp. The two assignments therefore produced nearly identical round-2 concordance on this test cohort.

Relative to the centralized fine-tuned model, imbalanced-mixed pooled F1 is **−0.11 pp** and macro sample F1 is **−0.11 pp**. Its SNP F1 is −0.11 pp and INDEL F1 is −0.14 pp. No inferential test or equivalence margin was prespecified, so these small differences do not establish equivalence.

## Evaluation and provenance

The imbalanced-mixed round-2 checkpoint produced variant calls for all 50 locked test samples and 200 normalized hap.py metric rows. The evaluator reused 49 validated BAMs and converted the one missing sample, HG00121, from its resident CRAM; that BAM was then added to the cache. No sample data were downloaded. Evaluation ran with four GPU IDs (0–3) and up to eight worker tasks. Brev reports `dv-wes-full` as `STOPPED` after result collection.

The metric files include both `ALL` and nested `PASS` strata. They are retained here for reproducibility:

- [Balanced FedProx normalized metrics](run1050_round2_balanced_fedprox_metrics_2026-11-15.csv)
- [Imbalanced-mixed FedProx normalized metrics](run1050_round2_mixed_fedprox_metrics_2026-11-15.csv)
- [Centralized run600 per-sample metrics](../workflows/deepvariant_centralized/training_evaluation_results/run600/happy_run600_1kgp.csv)
- [Centralized run600 description](../workflows/deepvariant_centralized/training_evaluation_results/run600/README.md)
- [Earlier balanced round-2 interim report](run1050_round2_fedprox_vs_centralized_interim_2026-11-15.md)

Both federated scores and the centralized score are **WES-to-WGS concordance**, not independent truth-based accuracy. This comparison does not include the seven GIAB truth-based samples. The family map was not audited for this pilot (assignment audit status: `NOT_AUDITED`), so these results should not be interpreted as a family-held-out study. This is one seed and two rounds; it does not estimate run-to-run variability.
