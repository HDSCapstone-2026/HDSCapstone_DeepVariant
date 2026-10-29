#!/usr/bin/env bash
set -euo pipefail

# Validate the stock WES seed and FedProx patch against the exact DeepVariant
# Docker archive staged on this Brev VM. Outputs are immutable and run-scoped.

REPO="${REPO:-$HOME/workspace/HDSCapstone_DeepVariant}"
PRIVATE_ROOT="${PRIVATE_ROOT:-$HOME/workspace/dvfed-stage35}"
REPO="$(cd "$REPO" && pwd -P)"
PRIVATE_ROOT="$(cd "$PRIVATE_ROOT" && pwd -P)"
FED="$REPO/workflows/deepvariant_federated"
PY="$PRIVATE_ROOT/runtime/controller/bin/python"
WRAPPER="$PRIVATE_ROOT/runtime/bin/singularity_wrapper"
TRAINING_IMAGE="$PRIVATE_ROOT/runtime/images/deepvariant_1.10.0-gpu.tar"
SERVER_ROOT="$PRIVATE_ROOT/roots/SERVER_EVAL/inputs"
CONFIG="$SERVER_ROOT/config/federation.stage35.yaml"
CHECKPOINT="$SERVER_ROOT/checkpoints/wes_pretrained"
RUNTIME_CONFIG="$SERVER_ROOT/checkpoint_validation_runtime.stage35.yaml"
MODEL_ROOT="$PRIVATE_ROOT/experiments/wes_deepvariant_fedprox_stage35_v1/server/global_models"
PROBE_ROOT="$PRIVATE_ROOT/compatibility_gates/fedprox"
EVIDENCE_DIR="$PRIVATE_ROOT/scratch/wes_deepvariant_fedprox_stage35_v1/checkpoint_validation"

for path in "$PY" "$WRAPPER" "$TRAINING_IMAGE" "$CONFIG" "$RUNTIME_CONFIG" \
  "$CHECKPOINT/deepvariant.wes.ckpt.index" \
  "$CHECKPOINT/deepvariant.wes.ckpt.data-00000-of-00001" \
  "$CHECKPOINT/model.example_info.json" "$CHECKPOINT/dv_config.py"; do
  [[ -s "$path" ]] || { echo "Missing checkpoint-gate input: $path" >&2; exit 1; }
done
mkdir -p "$MODEL_ROOT" "$PROBE_ROOT" "$EVIDENCE_DIR"
TRAIN_SHA="$(sha256sum "$TRAINING_IMAGE" | awk '{print $1}')"
CHECKPOINT_STATUS="$("$PY" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["checkpoint"]["gate_status"])' "$CONFIG")"
FEDPROX_STATUS="$("$PY" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["training"]["fedprox_hook_status"])' "$CONFIG")"

if [[ "$CHECKPOINT_STATUS" == validated ]]; then
  FINAL_SCHEMA="$CHECKPOINT/federated_schema.json"
  if [[ ! -s "$FINAL_SCHEMA" ]]; then
    FINAL_SCHEMA="$("$PY" - "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

checkpoint = Path(sys.argv[1])
schemas = []
for path in checkpoint.glob("federated_schema.draft_*.json"):
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    if schema.get("compatibility_gate", {}).get("status") == "passed":
        schemas.append((path.stat().st_mtime_ns, path))
if schemas:
    print(max(schemas, key=lambda item: item[0])[1])
PY
)"
    [[ -s "$FINAL_SCHEMA" ]] || {
      echo "Config says checkpoint validated, but no promoted schema was found." >&2
      exit 1
    }
    install -m 440 "$FINAL_SCHEMA" "$CHECKPOINT/federated_schema.json"
    FINAL_SCHEMA="$CHECKPOINT/federated_schema.json"
  fi
  SCHEMA="$FINAL_SCHEMA"
  CANDIDATE="$("$PY" - "$MODEL_ROOT" "$SCHEMA" <<'PY'
import json
import sys
from pathlib import Path

root, schema_path = map(Path, sys.argv[1:])
schema = json.loads(schema_path.read_text(encoding="utf-8"))
candidates = []
for manifest_path in root.glob("official_wes_seed_stage35_candidate_*/manifest.json"):
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    if (manifest.get("status") == "validated"
            and manifest.get("bundle_type") == "global_checkpoint"
            and manifest.get("schema_hash") == schema.get("schema_hash")
            and manifest.get("checkpoint_id") == "official_deepvariant_1.10.0_wes_stage35_seed"):
        candidates.append((manifest_path.stat().st_mtime_ns, manifest_path.parent))
if candidates:
    print(max(candidates, key=lambda item: item[0])[1])
PY
)"
  [[ -n "$CANDIDATE" && -s "$CANDIDATE/manifest.json" ]] || {
    echo "No validated seed bundle matches $SCHEMA under $MODEL_ROOT" >&2
    exit 1
  }
  if [[ "$FEDPROX_STATUS" == validated ]]; then
    "$PY" "$FED/scripts/validate_config.py" "$CONFIG"
    echo "Checkpoint and FedProx gates were already validated for this Brev runtime."
    exit 0
  fi
else
  RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
  SCHEMA="$CHECKPOINT/federated_schema.draft_${RUN_ID}.json"
  CANDIDATE="$MODEL_ROOT/official_wes_seed_stage35_candidate_${RUN_ID}"
  EVIDENCE="$EVIDENCE_DIR/official_wes_seed_stage35_${RUN_ID}.json"
  [[ ! -e "$SCHEMA" && ! -e "$CANDIDATE" && ! -e "$EVIDENCE" ]] || {
    echo "Compatibility run paths already exist; wait one second and retry." >&2
    exit 1
  }

  "$WRAPPER" exec --nv --bind "$REPO:$REPO" --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" \
    "$TRAINING_IMAGE" python3 "$FED/scripts/draft_checkpoint_schema.py" \
    --checkpoint-prefix "$CHECKPOINT/deepvariant.wes.ckpt" \
    --example-info "$CHECKPOINT/model.example_info.json" \
    --dv-config "$CHECKPOINT/dv_config.py" \
    --container-image-digest "sha256:$TRAIN_SHA" \
    --reference-build GRCh38 --output "$SCHEMA" --input-allowlist-root "$SERVER_ROOT"

  PROVENANCE="$CHECKPOINT/seed_provenance.json"
  if [[ ! -s "$PROVENANCE" ]]; then
    "$PY" "$FED/scripts/make_initial_checkpoint_provenance.py" \
      --config "$CONFIG" --checkpoint-id official_deepvariant_1.10.0_wes_stage35_seed \
      --output "$PROVENANCE"
  fi
  "$WRAPPER" exec --bind "$REPO:$REPO" --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" \
    "$TRAINING_IMAGE" python3 "$FED/scripts/export_checkpoint_bundle.py" \
    --checkpoint-prefix "$CHECKPOINT/deepvariant.wes.ckpt" --schema "$SCHEMA" \
    --provenance "$PROVENANCE" --output "$CANDIDATE" \
    --input-allowlist-root "$SERVER_ROOT" --checkpoint-allowlist-root "$SERVER_ROOT" \
    --metadata-allowlist-root "$SERVER_ROOT" --output-allowlist-root "$MODEL_ROOT" \
    --candidate-for-validation

  "$PY" "$FED/scripts/validate_global_checkpoint.py" \
    --runtime-config "$RUNTIME_CONFIG" --candidate-bundle "$CANDIDATE" \
    --schema "$SCHEMA" --evidence-output "$EVIDENCE"
  "$PY" "$FED/scripts/promote_checkpoint_gate.py" \
    --schema "$SCHEMA" --candidate-bundle "$CANDIDATE" --evidence "$EVIDENCE" \
    --federation-config "$CONFIG"

  FINAL_SCHEMA="$CHECKPOINT/federated_schema.json"
  if [[ -e "$FINAL_SCHEMA" ]]; then
    cmp -s "$SCHEMA" "$FINAL_SCHEMA" || { echo "Existing promoted schema differs: $FINAL_SCHEMA" >&2; exit 1; }
  else
    install -m 440 "$SCHEMA" "$FINAL_SCHEMA"
  fi
  SCHEMA="$FINAL_SCHEMA"
fi

if [[ "$FEDPROX_STATUS" != validated ]]; then
  RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
  PROBE="$PROBE_ROOT/run_${RUN_ID}"
  mkdir -p "$PROBE"
  "$WRAPPER" exec --bind "$REPO:$REPO" --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" \
    "$TRAINING_IMAGE" cat /opt/deepvariant/bin/train.zip > "$PROBE/train.zip"
  "$PY" "$FED/scripts/patch_deepvariant_fedprox.py" \
    --train-zip "$PROBE/train.zip" --source-root "$PROBE/source" \
    --metadata "$PROBE/fedprox_hook.json"
  TRAIN_PY="$(find "$PROBE/source" -type f -path '*/deepvariant/train.py' -print -quit)"
  OBJECTIVE="$(find "$PROBE/source" -type f -path '*/deepvariant/fedprox_objective.py' -print -quit)"
  [[ -s "$TRAIN_PY" && -s "$OBJECTIVE" ]] || { echo "FedProx patch output is incomplete" >&2; exit 1; }
  FEDPROX_EVIDENCE="$PROBE/fedprox_hook_evidence.json"
  "$WRAPPER" exec --nv --bind "$REPO:$REPO" --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" \
    "$TRAINING_IMAGE" python3 "$FED/scripts/validate_fedprox_hook.py" \
    --patched-train-py "$TRAIN_PY" --objective-module "$OBJECTIVE" \
    --patch-metadata "$PROBE/fedprox_hook.json" --schema "$SCHEMA" \
    --initial-bundle "$CANDIDATE" --training-image-sha256 "$TRAIN_SHA" \
    --output "$FEDPROX_EVIDENCE"
  "$PY" "$FED/scripts/promote_fedprox_hook.py" \
    --config "$CONFIG" --schema "$SCHEMA" --initial-bundle "$CANDIDATE" \
    --evidence "$FEDPROX_EVIDENCE" --patch-metadata "$PROBE/fedprox_hook.json" \
    --patched-train-py "$TRAIN_PY" --objective-module "$OBJECTIVE"
fi

"$PY" "$FED/scripts/validate_config.py" "$CONFIG"
grep -A3 '^checkpoint:' "$CONFIG"
grep 'fedprox_hook_status:' "$CONFIG"
echo "Checkpoint and FedProx gates validated against training image sha256:$TRAIN_SHA"
