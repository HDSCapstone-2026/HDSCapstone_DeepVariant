# Provisional 35-sample population-enriched stage allocation

This allocation implements five training and one validation individual per superpopulation silo (AFR, AMR, EAS, EUR, SAS), plus the five unchanged held-out test individuals from `workflows/deepvariant_centralized/src/wes/manifest_stage_test.csv`. Total: 25 train, 5 validation, 5 test.

The existing 20 train and 5 tune rows were retained. One additional sample per superpopulation was selected from `train_manifest_cohort.csv` rows with `split=train`, required to exist in `1kg_exome_crams.tsv`, and chosen by the lexicographically smallest SHA-256 of `stage35-v1|20261028|<superpopulation>|<sample_id>`. Additions: `AFR=NA20412`, `AMR=HG01052`, `EAS=HG00701`, `EUR=NA20813`, `SAS=HG04029`. The central WES manifest uses `tune` for its validation role because that Nextflow process expects `train`/`tune`; client lists use `validation`.

Files here are sample/region assignments, not execution-ready path-bearing manifests. They do not establish WES/WGS identity, local file availability, family-safe splits, or OS-level silo isolation. The selected five additions are cohort-train candidates present in the CRAM URL map; the listed URLs do not prove that Cannon has downloaded, indexed, or identity-validated those files.

## Stage-35 preparation on Cannon

Use the separate `config/federation.stage35.yaml`; the default `federation.yaml` remains the distinct 70-person 30/20/20 protocol. For the stage-35 pilot, the user has explicitly waived pedigree/relatedness screening. The fixed assignment will be retained and marked `NOT_AUDITED`; it must not be described as family-safe. This waiver is stage-35-only. The 70-person protocol still requires a complete family audit.

```bash
REPO="$HOME/HDSCapstone_DeepVariant"
PY="$HOME/.conda/envs/dvfed-controller-py311/bin/python"
FED="$REPO/workflows/deepvariant_federated"
ASSIGN="$FED/manifests/stage35_population_enriched"
PRIVATE="$HOME/.local/share/dvfed/stage35"
umask 077
mkdir -p "$PRIVATE"

"$PY" "$FED/scripts/validate_config.py" "$FED/config/federation.stage35.yaml"
"$PY" "$FED/scripts/audit_stage35_assignments.py" \
  --provisional-assignments "$ASSIGN/cohort_assignments.provisional.csv" \
  --config "$FED/config/federation.stage35.yaml" \
  --skip-family-audit \
  --output-dir "$PRIVATE/audits/assignment_fixed_unverified_v1"
"$PY" "$FED/scripts/create_stage35_inventory_templates.py" \
  --assignments "$PRIVATE/audits/assignment_fixed_unverified_v1/cohort_assignments.tsv" \
  --config "$FED/config/federation.stage35.yaml" \
  --output-dir "$PRIVATE/inventory_v1"
```

Fill the generated central, five site, and test inventory templates with one row per validated target/callable interval. Every row needs actual absolute paths under that owner's input root and SHA-256 values for its target BED, CRAM/index, WGS VCF/index, and restricted confident BED. Confirm the sample-specific capture kit/targets and data identity; do not use `region=exome` as a genomic interval. The manifests builder then writes final path-bearing manifests into the seven separated roots:

```bash
for site in AFR AMR EAS EUR SAS; do
  mv "$PRIVATE/inventory_v1/site_inventory_dir/$site.template.tsv" \
     "$PRIVATE/inventory_v1/site_inventory_dir/$site.tsv"
done
cp "$FED/config/storage_input_roots.stage35.example.json" "$PRIVATE/storage_input_roots.json"
# Edit storage_input_roots.json with the seven distinct, real Cannon input roots.
"$PY" "$FED/scripts/build_1kgp_manifests.py" \
  --assignments "$PRIVATE/audits/assignment_fixed_unverified_v1/cohort_assignments.tsv" \
  --storage-input-roots "$PRIVATE/storage_input_roots.json" \
  --central-inventory "$PRIVATE/inventory_v1/central_inventory.template.tsv" \
  --site-inventory-dir "$PRIVATE/inventory_v1/site_inventory_dir" \
  --test-inventory "$PRIVATE/inventory_v1/test_inventory.template.tsv" \
  --config "$FED/config/federation.stage35.yaml"
```

The metadata and relatedness templates are not used under the explicit stage-35 waiver. The assignment utility still checks the fixed 25/5/5 counts and the five train/one validation composition per silo. It writes `family_leakage_check=NOT_AUDITED`, diagnostics status `NOT_AUDITED`, and no fabricated pair classifications. Copy those assignment/diagnostic outputs to the central and server roots. Create redacted client records with `scripts/filter_site_cohort_audits.py --config config/federation.stage35.yaml` for each site. Validate generated manifests with `scripts/validate_manifest.py` using the stage-35 config, matching root, FAI, and appropriate assignment/relatedness/diagnostic files. Validation confirms the roles, paths, checksums, intervals, and isolation metadata; it does not establish family safety.

The generated manifests are real only after the inventory rows contain staged paths and checksums and the assignment ledger is generated. The family status remains `NOT_AUDITED`; checkpoint restore passed on Cannon, while FedProx, Flower dispatch/aggregation, and server-side model inference still require their separate runtime gates. Do not start E2E from blank templates.

For server evaluation, copy `config/evaluation_runtime.stage35.example.yaml` to the private server input root and set `federation_config` to that root's `federation.stage35.yaml`. Both the checkpoint inference controller and hap.py evaluator pass this selected config into manifest validation and verify that its canonical config hash matches the requested run. Do not use the default 70-person evaluation runtime config for this stage pilot.
