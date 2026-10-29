# 1KGP WES manifest contract

The pilot contract is an exact 70-person roster: 30 train, 20 validation, and
20 locked `server_eval_test`. Family/close-relatedness components cannot cross
roles. HG001/NA12878 and its connected component are reserved for test when
the exact role counts remain feasible; otherwise the component must be
excluded and replacements selected before the roster is frozen.

## Assignment

The source metadata contains one row per eligible sample with stable sample
and individual IDs, family/parent IDs, population/superpopulation, and audited
relatedness edges. Eligibility requires identity-matched GRCh38 WES CRAM/CRAI,
matched 1KGP high-coverage WGS genotype labels, sample-specific capture kit
and target, and callable/confident-region evidence.

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_cohort_assignments.py \
  --metadata /staged/1kgp/eligible_70.tsv \
  --relatedness /staged/1kgp/relatedness_edges.tsv \
  --config workflows/deepvariant_federated/config/federation.yaml \
  --output-dir /staged/1kgp/audits/assignment_v1
```

The builder fails if exact roles cannot be allocated without splitting a
relatedness component. It assigns train and validation families to AFR, AMR,
EAS, EUR, and SAS using each component's majority superpopulation, with
documented cross-population placement where needed to populate sites. Review
the diagnostics and freeze the assignment before training or test evaluation.

## Root-specific path inventories

Build separate path-bearing inventories after staging each allocation's
files. All referenced files must exist below that allocation's root. Each
inventory has one row per sample/region and these columns:

- identity/interval: `sample_id`, `region`, `data_source_id`;
- build/assay: `reference_build`, `capture_kit`, `target_bed`;
- WES reads: `cram_path`, `cram_index_path`;
- matched WGS labels: `truth_vcf`, `truth_vcf_index`;
- callable evidence: `confident_bed`;
- lowercase SHA-256 columns for every target, CRAM/index, truth VCF/index, and confident BED.

The region must be the intersection of the sample's capture targets, matched
WGS callable/confident regions, and configured supported contigs. The current
pilot config lists chr1–chr22 autosomes; X/Y remain excluded unless support is
validated per sample. Coordinates use `contig:start-end` (1-based, closed),
while BED files use 0-based, half-open coordinates.

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_manifests.py \
  --assignments /staged/1kgp/audits/assignment_v1/cohort_assignments.tsv \
  --storage-input-roots /private/config/storage_input_roots.json \
  --central-inventory /central-baseline/inputs/inventory.tsv \
  --site-inventory-dir /site-inventories \
  --test-inventory /server-eval/inputs/inventory.tsv
```

The root map contains exactly `CENTRAL_BASELINE`, `AFR`, `AMR`, `EAS`, `EUR`,
`SAS`, and `SERVER_EVAL`, with non-overlapping roots. The central inventory
contains the pooled train/validation people; each site inventory contains
only that site's assigned train/validation people; the test inventory contains
only the locked 20. The builder requires exact role counts and exact
sample-region-role equality between central and union-of-site manifests. It
writes central manifests inside the central root, site manifests inside each
site root, and the locked test manifest inside the server evaluation root.

The generated manifest files are:

- central: `centralized_train.csv`, `centralized_validation.csv`;
- each site: `<SITE>_train.csv`, `<SITE>_validation.csv`;
- server evaluator: `server_eval_test.csv`.

## Separate stage-35 roster

The full protocol above remains 70 people (30/20/20). A distinct 35-person
stage pilot is available under `stage35_population_enriched/` and uses
`../config/federation.stage35.yaml`: five train, one validation, and one test
person per superpopulation (25/5/5 overall). The committed CSVs are provisional
sample assignments. They contain no verified family metadata or usable file
paths. The stage35 config explicitly waives family screening and records the
roster as `NOT_AUDITED`; this is not a family-safety finding. On Cannon, retain
the fixed roles using `scripts/audit_stage35_assignments.py --skip-family-audit`;
generate blank site and server-test inventories with
`scripts/create_stage35_inventory_templates.py`; populate them from the staged
site and server roots; then build manifests with the same builder and
`--config workflows/deepvariant_federated/config/federation.stage35.yaml`.
This federated-only E2E needs 10 client manifests and one server-test manifest.
For a separate centralized comparator, add a `CENTRAL_BASELINE` root, generate
the optional central template with `--include-central-baseline`, and pass its
completed inventory as `--central-inventory`.

`build_1kgp_manifests.py` validates cohort counts from the selected config and
checks each staged file's SHA-256 against the inventory before writing final
manifests. The assignment ledger and manifest diagnostics preserve
`NOT_AUDITED`; they do not claim relatives were separated. Blank inventory
templates are not runnable manifests.

Run `scripts/filter_site_cohort_audits.py --config ...` to make site-local
redacted assignment/relatedness status bundles. For every manifest, invoke
`validate_manifest.py` with the matching root as `--input-allowlist-root`, the
same federation config, matching audit bundle, and the appropriate purpose:
`central_baseline`, `client`, or `server`. The validator checks configured
contigs against the reference FAI, sample roles/site assignment, indexes,
root containment, target coverage, callable interval bounds, and test
isolation. Under the stage35 waiver it cannot certify family separation. The root/path checks are not operating-system access
controls; Cannon ACL or contained-mount denial probes remain mandatory.

WGS labels are concordance comparators, not independent truth. Report the
endpoint as WES-to-WGS genotype concordance unless an independent truth
benchmark is also analyzed.

The checked-in centralized WGS region manifests are not WES manifests and
must not be used as the 70-person inventory.
