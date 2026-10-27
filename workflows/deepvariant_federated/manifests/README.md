# Federated WES manifests

Manifests are versioned, headered CSV (comma) or TSV (tab) files. The example
files are headers only and contain no cohort data. `validate_manifest.py`
requires sample and individual identity, a `contig:start-end` region, split,
source identifier, reference build, capture kit and target BED, CRAM and index,
truth VCF and index, and a confident BED already restricted to the evaluated
region. Client rows also require `site_id`. `family_id` may be blank only when
genuinely unknown; WES readiness requires audited family/relatedness provenance.

Use `train` and `validation` only in client manifests. Use
`server_eval_validation` and `server_eval_test` only in server manifests. The
validator rejects cross-role individual/family leakage, overlapping
cross-split intervals, unsupported reference contigs/coordinates, missing
files or indexes, duplicate sample/region/split rows, and a confident BED that
extends outside the row's interval. All coordinates in `region` are 1-based,
closed; BED coordinates are 0-based, half-open.

Example validation:

```bash
python3 workflows/deepvariant_federated/scripts/validate_manifest.py \
  /site-local/inputs/site_manifest.csv --purpose client \
  --expected-site-id AFR \
  --fai /site-local/inputs/refs/GRCh38.fa.fai \
  --reference-build GRCh38 --input-allowlist-root /site-local/inputs \
  --silo-assignments /site-local/inputs/audits/population_silo_assignments.tsv \
  --relatedness-audit /site-local/inputs/audits/relatedness_audit.tsv \
  --silo-diagnostics /site-local/inputs/audits/population_silo_diagnostics.json
```

The checked-in WGS manifests under `workflows/deepvariant_centralized/src/`
are not WES input. A validated WES manifest must record the actual capture
kit, target intervals, truth source, confidence policy, and family/relatedness
audit before this workflow can be described as WES-ready.
