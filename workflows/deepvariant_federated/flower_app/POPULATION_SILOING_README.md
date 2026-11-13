# Population-enriched siloing strategy

> **1KGP WES pilot:** do not use this generic tool's default 70/10/20
> train/validation/test assignment. The pilot first holds out a family-safe
> 20% test partition, then splits the remaining 80% into 60% central
> pretraining and 40% federated data. The centralized comparator uses the full
> 80% development pool. No client receives test data. Use
> `workflows/deepvariant_federated/scripts/build_1kgp_cohort_assignments.py`
> and `build_1kgp_manifests.py` for that experiment.

This document defines how the federated silos are constructed and which data-distribution criteria are controlled or reported. The objective is to create silos that are relatively homogeneous within a silo and heterogeneous across silos, with ancestry as the primary intentional source of heterogeneity.

## Silo definition

The default design creates one silo per 1000 Genomes superpopulation:

| Silo | Superpopulation |
|---|---|
| `silo_AFR` | AFR |
| `silo_AMR` | AMR |
| `silo_EAS` | EAS |
| `silo_EUR` | EUR |
| `silo_SAS` | SAS |

The 3,202-sample release is expected to have approximately 893 AFR, 490 AMR, 601 EAS, 633 EUR, and 585 SAS samples. These are sanity-check expectations, not quotas; the script reports observed counts from the supplied manifest.

## Hard assignment criteria

### Population enrichment with controlled mixing

Each sample group has a primary silo matching its superpopulation. By default, 80% of assignment groups remain in that primary silo and 20% are deterministically assigned to one of the other four population silos. The cross-population fraction is configurable with `--cross-population-fraction`; use `0` to recover pure population silos.

The 20% is applied at the assignment-group level so families and qualifying related groups are never split. Therefore, observed sample percentages may differ slightly from 80/20 when groups have different sizes. The destination among the four alternate silos is selected deterministically and approximately uniformly. Unknown superpopulation labels cause the script to fail instead of being silently assigned.

### Family integrity

The unit of assignment is a connected assignment group built from `family_id`, parent-child links, and optional qualifying relatedness edges. If family metadata is absent, the sample ID is provisionally used as a singleton and the missing metadata is recorded. All members of a group receive the same silo and split.

By default, a group containing samples from multiple superpopulations causes an error. Use `--allow-mixed-families` only after documenting the exception; such groups remain in `silo_MIXED` and are not subject to the ordinary cross-population mixing rule.

### Deterministic train/test split

Groups are assigned to `train`, `validation`, or `test` using a recorded SHA-256 seed. The default target is 70% train, 10% validation, and 20% test. These are expected fractions, not exact quotas. Role overrides reserve benchmark-only groups for test, keep EDA-only groups out of supervised training, and keep `validation_test_only` groups out of training. The test set is fixed before training and must remain untouched for all experiments.

### Data roles

The manifest should include `data_role` with one of `train_validation_test`, `validation_test_only`, `benchmark_test_only`, or `eda_only`. For an explicitly documented legacy manifest without this column, pass `--default-data-role`; otherwise missing roles fail closed.

## Controlled or reported distribution metrics

The script summarizes these metrics when the corresponding fields are available:

| Criterion | Treatment |
|---|---|
| Sample count | Reported per silo; used to interpret FedAvg weighting. Not artificially equalized. |
| Family count | Reported; families are never split. |
| Sex composition | Male/female counts are reported. Large differences must be documented. |
| Callability and resources | Counts of `has_callable_region` and `has_truth` are reported. Reference build, regions, caller, and filters must be identical across silos. |
| Variant burden | Mean and sum of total variants, SNVs, insertions, deletions, heterozygous calls, and homozygous-alternate calls are reported. |
| Genotype balance | Mean heterozygous/homozygous-alternate ratio is reported. Full genotype-class balance should be calculated from the joint VCF. |
| Missingness/call rate | `call_rate` or `missing_genotype_rate` is summarized when present. Missing fields remain `NA`. |
| SNV/indel composition | SNVs and indels are summarized separately; silos must use the same variant filters. |
| Ti/Tv | Mean Ti/Tv is reported as a mutation-spectrum and QC diagnostic. |
| Allele-frequency spectrum | Rare/singleton and common-variant proportions should be calculated from the VCF and compared by silo. |
| Shared/private variants | Private-variant proportions should be calculated from training data only. They are private to the sampled dataset, not necessarily exclusive to an ancestry group. |

Training eligibility is separate from descriptive EDA. A sample may be present in a silo summary but remain ineligible for supervised training if reads, labels, reference compatibility, or confident regions are missing. A benchmark sample requires an independent truth VCF and confident-region BED; a population callset is not automatically benchmark truth.

Rare/private variant proportions are diagnostics rather than assignment targets. They depend on sample size, callable regions, filtering, and the number of chromosomes observed. Do not claim that a dataset-private variant is biologically population-exclusive.

## Usage

Build assignments and a silo summary:

```bash
python3 workflows/deepvariant_federated/flower_app/scripts/build_population_silos.py \\
  --manifest /path/to/sample_manifest.tsv \\
  --family /path/to/family_membership.tsv \\
  --relatedness /path/to/relatedness_edges.tsv \\
  --sample-metrics /path/to/sample_variant_metrics.tsv \\
  --population-metrics /path/to/population_variant_metrics.tsv \\
  --output workflows/deepvariant_federated/flower_app/outputs/population_silo_assignments.tsv \\
  --summary-output workflows/deepvariant_federated/flower_app/outputs/population_silo_summary.tsv \\
  --relatedness-audit-output workflows/deepvariant_federated/flower_app/outputs/relatedness_audit.tsv \\
  --diagnostics-output workflows/deepvariant_federated/flower_app/outputs/population_silo_diagnostics.json \\
  --seed 20261007 \\
  --cross-population-fraction 0.20 \\
  --validation-fraction 0.10 \\
  --test-fraction 0.20
```

The relatedness, sample-metrics, and population-metrics inputs are optional. Metrics enrich diagnostics but do not move samples between silos. Assignment groups determine both cross-population mixing and train/validation/test splitting. Use `--default-data-role train_validation_test` only for a legacy manifest whose data role has been separately documented.

## Required experiment controls

Hold these constant across silos and experiments:

- reference genome and contig naming;
- genomic intervals and callable-region definition;
- variant caller, model version, filtering, and quality thresholds;
- truth set, benchmark BED, and evaluation engine;
- assignment-group split and random seed;
- preprocessing and feature representation;
- federated aggregation and round configuration;
- model initialization, optimizer, local steps, rounds, stopping rule, and example budget.

## Evaluation matrix

1. Train each local model and evaluate it on all five fixed population test sets, not only its own silo.
2. Train a centralized pooled comparator using the same eligible training examples.
3. Train a federated model using all silo training partitions and evaluate separately on every silo test set.
4. Repeat five leave-one-population-out runs, each time excluding one silo from federated training.
5. Add the excluded silo's training partition in an N+1-silo run; compare against a matched continued-training four-silo control.
6. Run an IID/random-silo control with the same assignment groups and compute budget.
7. Report SNP and INDEL precision, recall, and F1 overall and by shared, silo-private, unseen, and unclassifiable variant categories.

Variant categories must be derived from training partitions only to prevent test-set leakage.

## Outputs

- `population_silo_assignments.tsv`: one row per sample with silo and split assignment, including the primary silo, whether cross-population mixing occurred, and the mixing hash;
- `population_silo_summary.tsv`: counts and available distribution diagnostics by silo and effective split;
- `relatedness_audit.tsv`: related-pair boundary checks;
- `population_silo_diagnostics.json`: assignment criteria, seed, mixed-family checks, and provenance.
