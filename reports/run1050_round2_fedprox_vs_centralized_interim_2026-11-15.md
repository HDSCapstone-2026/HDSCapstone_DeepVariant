# RUN1050 FedProx Round-2 vs Centralized WES Results

**Status:** Interim comparison. This report covers the balanced-mixed FedProx global model after two federated rounds. It is not the final five-round balanced/imbalanced comparison.

## Cohort and provenance

The repository's corresponding centralized result is labeled `run600`. Its README describes 1,000 training exomes plus 50 validation exomes (1,050 development samples), and a held-out test set of 50 1KGP exomes. The federated round-2 evaluator also scored 50 1KGP samples. The sorted sample-ID SHA-256 computed from the two result files matches (`89fcadf78d2f8d6fe441b79e6c62ae8cbbbab575417dd48c4256d4a34da57e4f`), confirming the same test cohort.

- Central run description: [`run600/README.md`](../workflows/deepvariant_centralized/training_evaluation_results/run600/README.md)
- Central per-sample metrics: [`happy_run600_1kgp.csv`](../workflows/deepvariant_centralized/training_evaluation_results/run600/happy_run600_1kgp.csv)
- Central pooled comparison: [`run600_pooled.csv`](../workflows/deepvariant_centralized/training_evaluation_results/run600/run600_pooled.csv)
- Central run record: [`run_notes.txt`](../workflows/deepvariant_centralized/training_evaluation_results/run600/run_notes.txt)
- Federated evaluator output: VM path `~/run1050_private/runs/balanced_mixed_seed17_containerized_fedprox/server_output/evaluator_artifacts/evaluation_round2_parallel/hap.py/normalized_metrics.csv`

The centralized fine-tuned checkpoint was selected at validation step 43,520 in a two-epoch run. The federated model is the round-2 aggregate, `fedprox-round-0002-8dbc3d09202e7439`, from the balanced-mixed seed-17 run. The centralized stock model is included as a reference below. These are descriptive comparisons; checkpoint selection and training procedures differ.

## Metric calculation

Both result sets use hap.py on per-sample WES calls against the 1KGP WGS comparator. The federated CSV contains 200 rows: two variant classes and two filter strata for each of 50 samples. This comparison uses only the `ALL` filter rows, avoiding duplicate counting of the nested `PASS` rows.

Pooled precision, recall, and F1 are computed from summed TP, FP, and FN counts. Macro metrics combine SNP and INDEL counts within each sample, calculate the sample-level metric, then average equally over the 50 samples. Variant-class metrics are pooled separately by class.

## Results

Percentages are rounded to two decimal places. Differences are FedProx round 2 minus centralized fine-tuned, in percentage points.

| Metric | Centralized fine-tuned | FedProx round 2 | Difference |
|---|---:|---:|---:|
| Pooled precision, SNP + INDEL | 89.04% | 88.77% | −0.27 pp |
| Pooled recall, SNP + INDEL | 90.17% | 90.20% | +0.03 pp |
| Pooled F1, SNP + INDEL | 89.60% | 89.48% | −0.12 pp |
| Macro sample precision, SNP + INDEL | 88.96% | 88.68% | −0.28 pp |
| Macro sample recall, SNP + INDEL | 89.99% | 90.01% | +0.03 pp |
| Macro sample F1, SNP + INDEL | 89.35% | 89.23% | −0.13 pp |
| SNP precision | 89.69% | 89.43% | −0.26 pp |
| SNP recall | 90.70% | 90.72% | +0.02 pp |
| SNP F1 | 90.19% | 90.07% | −0.12 pp |
| INDEL precision | 46.31% | 45.94% | −0.37 pp |
| INDEL recall | 51.83% | 51.99% | +0.16 pp |
| INDEL F1 | 48.92% | 48.78% | −0.13 pp |

For context, the centralized stock model's pooled F1 across combined SNP and INDEL counts is 89.34%, compared with 89.48% for the federated round-2 model. The round-2 federated result is therefore 0.14 pp above stock on this combined count-weighted measure.

## Interpretation and limits

The round-2 FedProx and centralized fine-tuned results are close on this 50-sample test cohort. Federated recall is slightly higher and precision slightly lower; the F1 differences are about 0.1 percentage point for both SNPs and INDELs. No inferential test or equivalence margin was prespecified, so this should not be interpreted as evidence of equivalence.

These are **WES-to-WGS genotype concordance** results, not independent truth-based accuracy. The 1KGP comparator can omit real variants. This table does not include the seven GIAB samples; those are a separate truth-based evaluation.

## E2E status when this interim report was written

The first round-3 attempt stopped during dataset preparation because its generated shell script placed the cached-count arguments on a separate command line. No round-3 client update was committed; the server's round-2 checkpoint remained intact. The pipeline command was corrected and copied to the VM, and the run was relaunched with `--resume` at 2026-11-15 18:47 UTC. The existing round-3 attempt IDs were retained. At 18:49 UTC, S1–S4 were training with GPU utilization observed on all four devices; their generated train/tune dataset counts matched their existing validated cache attestations. S5 was waiting for the scheduler to grant a released GPU. The imbalanced-mixed run and final five-round comparison remain outstanding.
