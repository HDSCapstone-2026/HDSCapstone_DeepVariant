#!/usr/bin/env bash
set -euo pipefail

# Finalize the private stage-35 runtime and launch the actual five-client,
# two-round DeepVariant FedProx run followed by locked-test evaluation.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="${REPO:-$(cd "$SCRIPT_DIR/../../.." && pwd -P)}"
PRIVATE_ROOT="${PRIVATE_ROOT:-$HOME/workspace/dvfed-stage35}"
REPO="$(cd "$REPO" && pwd -P)"
PRIVATE_ROOT="$(cd "$PRIVATE_ROOT" && pwd -P)"
FED="$REPO/workflows/deepvariant_federated"
PY="$PRIVATE_ROOT/runtime/controller/bin/python"
ASSIGN_DIR="$PRIVATE_ROOT/audits/assignment_fixed_unverified_brev_v5"
STAGE_PUBLISH="$PRIVATE_ROOT/published_stage35_inputs_v1"
STAGE_OUT="$(find "$STAGE_PUBLISH" -type f -name test_inventory.tsv -printf '%h\n' -quit)"
SERVER_ROOT="$PRIVATE_ROOT/roots/SERVER_EVAL/inputs"
SCHEMA="$SERVER_ROOT/checkpoints/wes_pretrained/federated_schema.json"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$PRIVATE_ROOT/runs/stage35_brev_$RUN_ID"

[[ -x "$PY" ]] || { echo "Controller environment is missing: $PY" >&2; exit 1; }
[[ -s "$STAGE_OUT/test_inventory.tsv" ]] || { echo "Run stage_stage35_brev.sh first" >&2; exit 1; }
[[ -s "$SCHEMA" ]] || { echo "Validated checkpoint schema is missing; run validate_stage35_compatibility.sh" >&2; exit 1; }
mkdir -p "$(dirname "$RUN_DIR")"

"$PY" "$REPO/workflows/deepvariant_federated/brev/prepare_stage35_brev.py" finalize \
  --repo "$REPO" --private-root "$PRIVATE_ROOT" \
  --stage-out "$STAGE_OUT" --audit-dir "$ASSIGN_DIR" \
  --checkpoint-source "$SERVER_ROOT/checkpoints/wes_pretrained" --schema "$SCHEMA"

"$PY" "$REPO/workflows/deepvariant_federated/brev/run_stage35_brev.py" \
  --server-config "$PRIVATE_ROOT/server-config/server.stage35.json" \
  --site-config-dir "$PRIVATE_ROOT/site-configs" \
  --repo "$REPO" --python "$PY" --run-dir "$RUN_DIR" \
  --max-hours "${DVFED_BREV_MAX_HOURS:-36}"

echo "E2E report: $RUN_DIR/e2e_result.json"
