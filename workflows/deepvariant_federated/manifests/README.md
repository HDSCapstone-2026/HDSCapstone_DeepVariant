# 1KGP WES manifest contract

The manifest builders consume audited 1KGP assignments plus a staged
sample/region inventory. No data rows or private paths are checked in.
The row contracts are recorded in `schemas/cohort_assignment.schema.json` and
`schemas/wes_manifest_row.schema.json`; `validate_manifest.py` enforces the
path, index, role, interval, and family checks at runtime.

## Required source inventory

The assignment metadata has one row per eligible sample and must contain
`sample_id`, `individual_id`, `family_id`, `father_id`, `mother_id`,
`population`, and `superpopulation`. Eligibility means both the WES CRAM/CRAI
and matching 1KGP high-coverage WGS genotype callset are available. A nonempty
pairwise relatedness edge file is mandatory. The splitter keeps the transitive
family/close-relatedness component in one allocation and one role.

The file inventory has one row per sample and evaluated interval:

- identity: `sample_id`, `region`, `data_source_id`;
- build/assay: `reference_build`, sample-specific `capture_kit`, `target_bed`;
- WES input: `cram_path`, `cram_index_path`;
- matched 1KGP label: `truth_vcf`, `truth_vcf_index`;
- interval confidence: `confident_bed`.

The inventory's `region` must already be intersected with that sample's WES
target and matched WGS callable/confident regions, and limited to chromosomes
1 through 19. Coordinates use `contig:start-end` (1-based, closed); BED files
use 0-based, half-open coordinates. Every path is checked against the relevant
site allowlist by `validate_manifest.py`.

## Role allocation

`build_1kgp_cohort_assignments.py` first assigns family/relatedness components
to a development pool (80%) or locked test (20%), stratified by
superpopulation. It then divides the development pool into 60% central
pretraining and 40% federated allocations. The centralized comparator uses the
entire development pool. Centralized and central-pretraining train/validation
roles are 90/10; each federated site is split 90/10 into local train and
validation. The locked test is selected before the central/federated split.
Because related families are indivisible, achieved sample percentages may
differ from targets; inspect `cohort_diagnostics.json` before accepting the
assignment.

`build_1kgp_manifests.py` writes fifteen manifests:

- `centralized_train.csv` and `centralized_validation.csv` for the
  centralized comparator trained on the full 80% development pool;
- `central_train.csv` and `central_validation.csv` for hybrid-arm central
  pretraining on 60% of the development pool;
- `AFR_train.csv` / `AFR_validation.csv`, and matching pairs for AMR, EAS,
  EUR, SAS;
- `server_eval_test.csv`, containing the family-disjoint 20% test partition.

The centralized comparator receives pooled development train/validation
manifests. Hybrid pretraining receives only the central subset; each client
receives only its own train/validation manifests. No training action receives
the server test manifest. Its matched 30x WGS VCF is a genotype comparator, so
the report describes WES-to-WGS concordance and does not label it independent
truth accuracy.

Example artifact-generation commands:

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_cohort_assignments.py \
  --metadata /staged/1kgp/eligible_samples.tsv \
  --relatedness /staged/1kgp/relatedness_edges.tsv \
  --config workflows/deepvariant_federated/config/federation.yaml \
  --output-dir /staged/1kgp/audits/assignment_v2

python3 workflows/deepvariant_federated/scripts/build_1kgp_manifests.py \
  --inventory /staged/1kgp/sample_region_inventory.tsv \
  --assignments /staged/1kgp/audits/assignment_v2/cohort_assignments.tsv \
  --output-dir /staged/1kgp/manifests/v2

python3 workflows/deepvariant_federated/scripts/filter_site_cohort_audits.py \
  --site-id AFR \
  --assignments /staged/1kgp/audits/assignment_v2/cohort_assignments.tsv \
  --relatedness-audit /staged/1kgp/audits/assignment_v2/relatedness_audit.tsv \
  --diagnostics /staged/1kgp/audits/assignment_v2/cohort_diagnostics.json \
  --output-dir /site-local/AFR/inputs/audits/cohort_v1
```

Validate pooled comparator manifests with
`--purpose central_baseline --expected-site-id CENTRAL`; validate hybrid
pretraining manifests with `--purpose central --expected-site-id CENTRAL`,
client manifests with `--purpose client --expected-site-id <SITE>`, and the
locked test with `--purpose server`. Create each client’s redacted audit bundle
with `scripts/filter_site_cohort_audits.py`; it retains only that site's
assignment rows and pairwise edges and writes the required status/count
diagnostics. The central and server evaluators may use the full audit artifacts.

The checked-in centralized WGS region manifests are not WES manifests and
must not be reused as this cohort's file inventory.
