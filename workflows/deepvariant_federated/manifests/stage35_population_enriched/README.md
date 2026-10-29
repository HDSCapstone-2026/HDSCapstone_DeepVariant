# Provisional 35-sample population-enriched stage allocation

This allocation implements five training and one validation individual per superpopulation silo (AFR, AMR, EAS, EUR, SAS), plus the five unchanged held-out test individuals from `workflows/deepvariant_centralized/src/wes/manifest_stage_test.csv`. Total: 25 train, 5 validation, 5 test.

The existing 20 train and 5 tune rows were retained. One additional sample per superpopulation was selected from `train_manifest_cohort.csv` rows with `split=train`, required to exist in `1kg_exome_crams.tsv`, and chosen by the lexicographically smallest SHA-256 of `stage35-v1|20261028|<superpopulation>|<sample_id>`. Additions: `AFR=NA20412`, `AMR=HG01052`, `EAS=HG00701`, `EUR=NA20813`, `SAS=HG04029`. The central WES manifest uses `tune` for its validation role because that Nextflow process expects `train`/`tune`; client lists use `validation`.

Files here are sample/region assignments, not execution-ready path-bearing manifests. They do not establish WES/WGS identity, local file availability, family-safe splits, or OS-level silo isolation. The selected five additions are cohort-train candidates present in the CRAM URL map; the listed URLs do not prove that Cannon has downloaded, indexed, or identity-validated those files.

## Stage-35 preparation on Cannon

Use the separate `config/federation.stage35.yaml`; the default `federation.yaml` remains the distinct 70-person 30/20/20 protocol. For the stage-35 pilot, the user has explicitly waived pedigree/relatedness screening. The fixed assignment will be retained and marked `NOT_AUDITED`; it must not be described as family-safe. This waiver is stage-35-only. The 70-person protocol still requires a complete family audit.

This E2E is federated-only: it does not train or evaluate a centralized fine-tuned model. It uses six isolated roots (five site input roots plus the server test root), creates 10 client manifests plus 1 server test manifest, and evaluates the stock WES seed alongside the final federated checkpoint. The separate full 70-person protocol retains its central-baseline arm.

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
```

### Stage inputs without training or test evaluation

The centralized WES `wes_cohort` profile is not used for this staging task:
its normal workflow continues through training, calls the samples in
`params.samples`, and evaluates them. Use the federated workflow's
`stage35_inputs` action instead. It reuses the centralized WES files as
read-only references and runs the staging helper from the federated workflow.
This action fetches only the 35 assigned CRAMs, extracts each assigned
sample's genotype from the already staged chr1-22 1KGP label VCFs, copies
owner-specific inputs into the five client roots and one server-test root, and writes path-bearing inventory
tables. It does not create examples, train, call variants, or evaluate the
locked test.

To move quickly, stage-35 now follows the **same interval choices as the
centralized `wes_cohort` profile**. It uses the shared Agilent BED as the
capture target, the shared `1kg_exome_targets.grch38.bed` for 1KGP label
extraction, and their intersection as the confident/evaluation interval. It
also uses the centralized `1kg_exome_crams.tsv` URL map and same sample ID in
the CRAM read group and 1KGP label VCF. This reproduces the current centralized
pipeline's call setup; it does not verify each sample's actual capture kit,
WGS callable regions, or biological WES/WGS identity. The outputs and report
must label those choices as assumptions and WES-to-WGS concordance as
exploratory.

The helper below fills the 35 metadata rows from those two centralized BEDs.
It marks each row `CENTRALIZED_WES_PROFILE_DEFAULT_UNVERIFIED`, and records the
assumption in the staging audit. The only manual inputs are the existing BED
paths; do not substitute different BEDs for this first software E2E run:

```bash
REPO="$HOME/HDSCapstone_DeepVariant"
PY="$HOME/.conda/envs/dvfed-controller-py311/bin/python"
FED="$REPO/workflows/deepvariant_federated"
DV="$REPO/workflows/deepvariant_centralized"
PRIVATE="$HOME/.local/share/dvfed/stage35"
ASSIGN="$PRIVATE/audits/assignment_fixed_unverified_v1/cohort_assignments.tsv"
TARGET_BED="$DV/training_config/agilent.targets.grch38.bed"
EXOME_BED="$DV/training_config/1kg_exome_targets.grch38.bed"
for bed in "$TARGET_BED" "$EXOME_BED"; do
  test -s "$bed" || { echo "Missing centralized-profile BED: $bed"; exit 1; }
done
umask 077
"$PY" "$FED/scripts/create_stage35_capture_metadata_template.py" \
  --assignments "$ASSIGN" \
  --target-bed "$TARGET_BED" \
  --callable-bed "$EXOME_BED" \
  --output "$PRIVATE/capture_metadata.centralized_defaults.tsv"
cp "$FED/config/storage_input_roots.stage35.example.json" \
   "$PRIVATE/storage_input_roots.json"
# Replace all six placeholder paths in storage_input_roots.json with distinct
# Cannon roots; provision the roots and restricted ACLs before staging.
# Create those six roots first and configure their restricted owner groups,
# setgid/default ACLs, and denial for every other account.
```

If either BED is missing, these are the exact setup recipes used by
`environment_setup_fasrc.sh` (run from the repository root on Cannon):

```bash
mkdir -p "$DV/training_config"
test -s "$TARGET_BED" || curl -fsSL \
  https://storage.googleapis.com/brain-genomics-public/research/sequencing/grch38/bed/agilent.targets.grch38.bed \
  -o "$TARGET_BED"
if ! test -s "$EXOME_BED"; then
  curl -fsSL \
    https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/working/20190125_coords_exon_target/output_1000G_Exome.v1.bed \
    | cut -f1-3 | sort -k1,1 -k2,2n \
    | singularity exec "$DV/containers/bedtools_v2.31.1.sif" bedtools merge \
    > "$EXOME_BED"
fi
test -s "$TARGET_BED" && test -s "$EXOME_BED" || exit 1
sha256sum "$TARGET_BED" "$EXOME_BED"
```

Before staging, create all six input roots in the private root map. Assign
each root to a restricted group for its one intended reader (one site or server
evaluation), configure setgid/default ACLs, and deny
access to other accounts. The staging operator needs write access. The script
refuses to create missing roots; it makes child directories owner/group
traversable and files owner/group readable, with no permissions for other
accounts. Configure root directories as mode `2750` with root-specific groups
and default ACLs for the one intended reader. The script checks setgid, group
read/traverse, no access for others, and stager write access; it cannot verify
which identities are in the group. ACL probes still must be checked under each
actual Cannon job identity. Never use a shared group that grants all clients
access to each other's roots.

Confirm the two BEDs and centralized reference files exist, configure the root
ACLs, and confirm the 22 chr1-22 label VCFs/indexes. Then run the staging-only action from a
Slurm compute allocation. Set `DV_SCRATCH` to the writable Cannon scratch
location already used for the labels. Keep `stage35_scratch_dir` private; it
temporarily holds full downloaded CRAMs. Two concurrent CRAMs are used by
default (about 8-10 GB of CRAM scratch, plus filtered copies and references).

```bash
export DV_SCRATCH="/n/netscratch/<approved-lab>/Lab/$USER/dv_central"
REPO="$HOME/HDSCapstone_DeepVariant"
PY="$HOME/.conda/envs/dvfed-controller-py311/bin/python"
FED="$REPO/workflows/deepvariant_federated"
DV="$REPO/workflows/deepvariant_centralized"
PRIVATE="$HOME/.local/share/dvfed/stage35"
ASSIGN="$PRIVATE/audits/assignment_fixed_unverified_v1/cohort_assignments.tsv"
ROOTS="$PRIVATE/storage_input_roots.json"
STAGE_PUBLISH="$PRIVATE/published_stage35_inputs_v1"
STAGE_SCRATCH="$DV_SCRATCH/stage35_private_work"
SINGULARITY="$(command -v singularity || command -v apptainer)"
mkdir -p "$STAGE_SCRATCH" "$STAGE_PUBLISH"

nextflow run "$FED/dv_federated_pipeline.nf" \
  -c "$FED/nextflow.config" -profile slurm \
  --action stage35_inputs \
  --stage35_federation_config "$FED/config/federation.stage35.yaml" \
  --stage35_assignments "$ASSIGN" \
  --stage35_capture_metadata "$PRIVATE/capture_metadata.centralized_defaults.tsv" \
  --stage35_storage_roots "$ROOTS" \
  --stage35_cram_map "$DV/src/wes/1kg_exome_crams.tsv" \
  --stage35_label_pattern "$DV_SCRATCH/1kg_labels/ALL.{chrom}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz" \
  --stage35_reference "$DV/refs/GRCh38_full.fa" \
  --stage35_reference_fai "$DV/refs/GRCh38_full.fa.fai" \
  --stage35_parabricks_reference "$DV/refs/GRCh38_pb.fa" \
  --stage35_parabricks_reference_fai "$DV/refs/GRCh38_pb.fa.fai" \
  --stage35_samtools_image "$DV/containers/samtools_latest.sif" \
  --stage35_bcftools_image "$DV/containers/bcftools.sif" \
  --stage35_scratch_dir "$STAGE_SCRATCH" \
  --stage35_output_dir "$STAGE_PUBLISH" \
  --stage35_python "$PY" \
  --stage35_singularity "$SINGULARITY" \
  --stage35_workers 2 \
  --stage35_window_size 5000000 \
  --stage35_container_bind /n:/n
```

The published directory contains five site TSVs, `test_inventory.tsv`, and
`staging_audit.json`. No pooled central-baseline copy is created for this E2E.
Region rows use bounded 5 Mb
execution windows; each row's capture-target BED is intersected with the shared
exome BED for its confident/evaluation BED. Gaps are allowed. The manifest
validator checks that both BEDs stay within the window and that every
confident base is covered by the sample target. This keeps the inventory
manageable while preserving exact target/callable restrictions.

Build manifests from those owner-specific inventories. The builder writes ten
site-local manifests and the locked test manifest directly inside their roots:

```bash
STAGE_OUT="$(find "$STAGE_PUBLISH" -type f -name test_inventory.tsv -printf '%h\n' -quit)"
test -s "$STAGE_OUT/test_inventory.tsv" || { echo "Staging inventory output is missing"; exit 1; }
"$PY" "$FED/scripts/build_1kgp_manifests.py" \
  --assignments "$PRIVATE/audits/assignment_fixed_unverified_v1/cohort_assignments.tsv" \
  --storage-input-roots "$ROOTS" \
  --site-inventory-dir "$STAGE_OUT/site_inventory_dir" \
  --test-inventory "$STAGE_OUT/test_inventory.tsv" \
  --config "$FED/config/federation.stage35.yaml"
```

The assignment utility still checks the fixed 25/5/5 counts and five-train/one-validation composition per silo. It writes `family_leakage_check=NOT_AUDITED`, diagnostics status `NOT_AUDITED`, and no fabricated pair classifications. Copy the global assignment, empty relatedness audit, and diagnostics under the server-test root; create a redacted audit under each site root. Then validate every manifest with the stage-35 config and that owner's FAI/input root. The staging script cannot grant or prove filesystem isolation; Cannon ACL or contained-controller probes remain required for every foreign root.

Use this after the builder succeeds to create the audit files and validate all
11 manifests (ten client, one locked test):

```bash
root_for() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$ROOTS" "$1"; }
AUDIT_SRC="$PRIVATE/audits/assignment_fixed_unverified_v1"
SERVER_ROOT="$(root_for SERVER_EVAL)"
mkdir -p "$SERVER_ROOT/audits/stage35"
cp "$AUDIT_SRC/cohort_assignments.tsv" "$AUDIT_SRC/relatedness_audit.tsv" \
   "$AUDIT_SRC/cohort_diagnostics.json" "$SERVER_ROOT/audits/stage35/"
chmod 2750 "$SERVER_ROOT/audits" "$SERVER_ROOT/audits/stage35"
chmod 0440 "$SERVER_ROOT/audits/stage35/"*

for site in AFR AMR EAS EUR SAS; do
  SITE_ROOT="$(root_for "$site")"
  mkdir -p "$SITE_ROOT/audits"
  "$PY" "$FED/scripts/filter_site_cohort_audits.py" \
    --site-id "$site" --assignments "$AUDIT_SRC/cohort_assignments.tsv" \
    --relatedness-audit "$AUDIT_SRC/relatedness_audit.tsv" \
    --diagnostics "$AUDIT_SRC/cohort_diagnostics.json" \
    --config "$FED/config/federation.stage35.yaml" \
    --output-dir "$SITE_ROOT/audits/stage35_site_local"
  chmod 2750 "$SITE_ROOT/audits" "$SITE_ROOT/audits/stage35_site_local"
  chmod 0440 "$SITE_ROOT/audits/stage35_site_local/"*
  for role in train validation; do
    "$PY" "$FED/scripts/validate_manifest.py" \
      "$SITE_ROOT/manifests/${site}_${role}.csv" \
      --fai "$SITE_ROOT/reference/GRCh38_full.fa.fai" \
      --purpose client --expected-site-id "$site" \
      --silo-assignments "$SITE_ROOT/audits/stage35_site_local/cohort_assignments.site_local.tsv" \
      --relatedness-audit "$SITE_ROOT/audits/stage35_site_local/relatedness_audit.site_local.tsv" \
      --silo-diagnostics "$SITE_ROOT/audits/stage35_site_local/cohort_diagnostics.site_local.json" \
      --input-allowlist-root "$SITE_ROOT" --reference-build GRCh38 \
      --config "$FED/config/federation.stage35.yaml"
  done
done

"$PY" "$FED/scripts/validate_manifest.py" \
  "$SERVER_ROOT/manifests/server_eval_test.csv" \
  --fai "$SERVER_ROOT/reference/GRCh38_full.fa.fai" --purpose server \
  --silo-assignments "$SERVER_ROOT/audits/stage35/cohort_assignments.tsv" \
  --relatedness-audit "$SERVER_ROOT/audits/stage35/relatedness_audit.tsv" \
  --silo-diagnostics "$SERVER_ROOT/audits/stage35/cohort_diagnostics.json" \
  --input-allowlist-root "$SERVER_ROOT" --reference-build GRCh38 \
  --config "$FED/config/federation.stage35.yaml"
```

The staging action emits path-bearing inventories and a `staging_audit.json`;
the manifest builder verifies the staged files, checksums, owner roots, and
assignment sets. The family status remains `NOT_AUDITED`; checkpoint restore
passed on Cannon, while FedProx, Flower dispatch/aggregation, server-side
model inference, and the actual Cannon access-denial probes remain separate
runtime gates. Do not start E2E until these gates pass.

For server evaluation, copy `config/evaluation_runtime.stage35.example.yaml` to the private server input root and set `federation_config` to that root's `federation.stage35.yaml`. Both the checkpoint inference controller and hap.py evaluator pass this selected config into manifest validation and verify that its canonical config hash matches the requested run. The Nextflow `action=evaluate` path requires the same model set as the runtime file; for stage-35 pass `--required_models 'stock federated_final'`. `dv_federated_pipeline.nf` forwards these IDs as `--required-models` to `run_server_evaluation.py`. Do not use the default 70-person evaluation runtime config for this stage pilot.
