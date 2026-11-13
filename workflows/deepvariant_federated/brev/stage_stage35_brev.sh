#!/usr/bin/env bash
set -euo pipefail

# Stage the fixed stage-35 cohort on a single Brev VM, build ten site
# manifests plus one locked-test manifest, and validate every manifest.
# This is explicitly not a multi-organization or privacy-isolated deployment.

REPO="${REPO:-$HOME/workspace/HDSCapstone_DeepVariant}"
PRIVATE_ROOT="${PRIVATE_ROOT:-$HOME/workspace/dvfed-stage35}"
REPO="$(cd "$REPO" && pwd -P)"
mkdir -p "$PRIVATE_ROOT"
PRIVATE_ROOT="$(cd "$PRIVATE_ROOT" && pwd -P)"
FED="$REPO/workflows/deepvariant_federated"
DV="$REPO/workflows/deepvariant_centralized"
PY="$PRIVATE_ROOT/runtime/controller/bin/python"
NEXTFLOW="$PRIVATE_ROOT/runtime/bin/nextflow"
RUNTIME="$PRIVATE_ROOT/runtime"
BOOTSTRAP="$PRIVATE_ROOT/bootstrap"
export PATH="$RUNTIME/controller/bin:$RUNTIME/bin:$PATH"
ASSIGN_DIR="$PRIVATE_ROOT/audits/assignment_fixed_unverified_brev_v5"
ASSIGN="$ASSIGN_DIR/cohort_assignments.tsv"
CAPTURE="$PRIVATE_ROOT/capture_metadata.centralized_defaults.tsv"
STAGE_PUBLISH="$PRIVATE_ROOT/published_stage35_inputs_v1"
STAGE_SCRATCH="$PRIVATE_ROOT/scratch/staging"
ROOTS="$PRIVATE_ROOT/storage_input_roots.json"

for path in "$PY" "$NEXTFLOW" "$RUNTIME/bin/singularity_wrapper" \
  "$RUNTIME/images/samtools_1.22.1.tar" "$RUNTIME/images/bcftools_1.24.tar" \
  "$BOOTSTRAP/reference/GRCh38_full.fa" "$BOOTSTRAP/reference/GRCh38_full.fa.fai" \
  "$BOOTSTRAP/reference/GRCh38_pb.fa" "$BOOTSTRAP/reference/GRCh38_pb.fa.fai" \
  "$BOOTSTRAP/agilent.targets.grch38.bed" "$BOOTSTRAP/1kg_exome_targets.grch38.bed" \
  "$DV/src/wes/1kg_exome_crams.tsv"; do
  [[ -s "$path" ]] || { echo "Required Brev stage-35 input is missing: $path" >&2; exit 1; }
done
[[ -x "$PY" && -x "$NEXTFLOW" ]] || { echo "Controller Python or Nextflow is not executable" >&2; exit 1; }

"$PY" "$REPO/workflows/deepvariant_federated/brev/prepare_stage35_brev.py" initialize \
  --repo "$REPO" --private-root "$PRIVATE_ROOT"
"$PY" "$FED/scripts/validate_config.py" \
  "$PRIVATE_ROOT/roots/SERVER_EVAL/inputs/config/federation.stage35.yaml"

if [[ ! -s "$ASSIGN" ]]; then
  "$PY" "$FED/scripts/audit_stage35_assignments.py" \
    --provisional-assignments "$FED/manifests/stage35_population_enriched/cohort_assignments.provisional.csv" \
    --config "$PRIVATE_ROOT/roots/SERVER_EVAL/inputs/config/federation.stage35.yaml" \
    --skip-family-audit --output-dir "$ASSIGN_DIR"
fi
if [[ ! -s "$CAPTURE" ]]; then
  "$PY" "$FED/scripts/create_stage35_capture_metadata_template.py" \
    --assignments "$ASSIGN" \
    --target-bed "$BOOTSTRAP/agilent.targets.grch38.bed" \
    --callable-bed "$BOOTSTRAP/1kg_exome_targets.grch38.bed" \
    --output "$CAPTURE"
fi
[[ ! -e "$STAGE_PUBLISH" ]] || { echo "Staging output already exists; choose a new STAGE_PUBLISH first: $STAGE_PUBLISH" >&2; exit 1; }
mkdir -p "$STAGE_SCRATCH" "$(dirname "$STAGE_PUBLISH")" "$PRIVATE_ROOT/nextflow"
export NXF_HOME="$PRIVATE_ROOT/nextflow/nxf_home"
export NXF_TEMP="$PRIVATE_ROOT/nextflow/tmp"
mkdir -p "$NXF_HOME" "$NXF_TEMP"

"$NEXTFLOW" run "$FED/dv_federated_pipeline.nf" \
  -c "$FED/nextflow.config" \
  -work-dir "$PRIVATE_ROOT/nextflow/stage35_work" \
  --action stage35_inputs \
  --stage35_federation_config "$PRIVATE_ROOT/roots/SERVER_EVAL/inputs/config/federation.stage35.yaml" \
  --stage35_assignments "$ASSIGN" \
  --stage35_capture_metadata "$CAPTURE" \
  --stage35_storage_roots "$ROOTS" \
  --stage35_cram_map "$DV/src/wes/1kg_exome_crams.tsv" \
  --stage35_label_pattern "$BOOTSTRAP/1kg_labels/ALL.{chrom}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz" \
  --stage35_reference "$BOOTSTRAP/reference/GRCh38_full.fa" \
  --stage35_reference_fai "$BOOTSTRAP/reference/GRCh38_full.fa.fai" \
  --stage35_parabricks_reference "$BOOTSTRAP/reference/GRCh38_pb.fa" \
  --stage35_parabricks_reference_fai "$BOOTSTRAP/reference/GRCh38_pb.fa.fai" \
  --stage35_samtools_image "$RUNTIME/images/samtools_1.22.1.tar" \
  --stage35_bcftools_image "$RUNTIME/images/bcftools_1.24.tar" \
  --stage35_scratch_dir "$STAGE_SCRATCH" \
  --stage35_output_dir "$STAGE_PUBLISH" \
  --stage35_python "$PY" \
  --stage35_singularity "$RUNTIME/bin/singularity_wrapper" \
  --stage35_workers 4 \
  --stage35_window_size 5000000 \
  --stage35_container_bind "$PRIVATE_ROOT:$PRIVATE_ROOT,$REPO:$REPO"

STAGE_OUT="$(find "$STAGE_PUBLISH" -type f -name test_inventory.tsv -printf '%h\n' -quit)"
[[ -s "$STAGE_OUT/test_inventory.tsv" ]] || { echo "Staging completed without test_inventory.tsv" >&2; exit 1; }
"$PY" "$FED/scripts/build_1kgp_manifests.py" \
  --assignments "$ASSIGN" --storage-input-roots "$ROOTS" \
  --site-inventory-dir "$STAGE_OUT/site_inventory_dir" \
  --test-inventory "$STAGE_OUT/test_inventory.tsv" \
  --config "$PRIVATE_ROOT/roots/SERVER_EVAL/inputs/config/federation.stage35.yaml"
"$PY" "$REPO/workflows/deepvariant_federated/brev/prepare_stage35_brev.py" audit \
  --repo "$REPO" --private-root "$PRIVATE_ROOT" \
  --stage-out "$STAGE_OUT" --audit-dir "$ASSIGN_DIR"

echo "All 11 stage-35 manifests validated. This one-host run is not silo-isolated."
echo "Continue with: workflows/deepvariant_federated/brev/validate_stage35_compatibility.sh"
