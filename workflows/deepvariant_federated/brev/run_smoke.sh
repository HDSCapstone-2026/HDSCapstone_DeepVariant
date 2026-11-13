#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${1:?usage: run_smoke.sh REPO_ROOT RUNS_ROOT}"
RUNS_ROOT="${2:?usage: run_smoke.sh REPO_ROOT RUNS_ROOT}"
REPO_ROOT="$(realpath "$REPO_ROOT")"
RUNS_ROOT="$(realpath -m "$RUNS_ROOT")"
FED_PROJECT="$REPO_ROOT/workflows/deepvariant_federated/flower_app"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_ID="brev_flower_$(date -u +%Y%m%dT%H%M%SZ)"
RUN_ROOT="$RUNS_ROOT/$RUN_ID"

test -d "$FED_PROJECT/src/federated_variant_calling" || {
  echo "Missing Flower project source under $REPO_ROOT/workflows/deepvariant_federated/flower_app" >&2
  exit 2
}
mkdir -p "$RUN_ROOT" "${HOME:?}/.cache"

echo "== GPU visibility =="
command -v nvidia-smi >/dev/null || {
  echo "nvidia-smi is missing inside the container; run Docker with --gpus all" >&2
  exit 2
}
nvidia-smi
python "$SCRIPT_DIR/gpu_probe.py" --output "$RUN_ROOT/gpu_probe.json"

echo "== Prepare isolated synthetic Flower app =="
python "$SCRIPT_DIR/prepare_flower_smoke.py" \
  --source-project "$FED_PROJECT" \
  --run-root "$RUN_ROOT"

export FLWR_HOME="${FLWR_HOME:-$RUNS_ROOT/.flwr}"
mkdir -p "$FLWR_HOME"

echo "== Run five-client, three-round Flower simulation =="
cd "$RUN_ROOT/flower_app"
flwr run . local-simulation --stream

CHECKPOINTS="$RUN_ROOT/flower_output/checkpoints"
for round_id in 000 001 002 003; do
  test -s "$CHECKPOINTS/global_round_${round_id}.pt" || {
    echo "Missing committed Flower smoke checkpoint for round $round_id" >&2
    exit 1
  }
  test -s "$CHECKPOINTS/global_round_${round_id}.json" || {
    echo "Missing checkpoint record for Flower smoke round $round_id" >&2
    exit 1
  }
done

python - "$CHECKPOINTS" <<'PY'
import json
import sys
from pathlib import Path

checkpoints = Path(sys.argv[1])
for round_id in (1, 2, 3):
    record = json.loads((checkpoints / f"global_round_{round_id:03d}.json").read_text())
    participants = record.get("participant_ids", [])
    counts = record.get("example_counts", {})
    if len(participants) != 5 or len(set(participants)) != 5:
        raise SystemExit(f"round {round_id} did not commit five distinct client updates")
    if set(counts) != set(participants) or any(int(value) <= 0 for value in counts.values()):
        raise SystemExit(f"round {round_id} has invalid per-client example counts")
print("Verified three committed rounds with five distinct client updates each.")
PY

python - "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
metadata = json.loads((root / "smoke_metadata.json").read_text())
metadata["status"] = "passed"
metadata["gpu_probe"] = str(root / "gpu_probe.json")
metadata["checkpoint_dir"] = str(root / "flower_output/checkpoints")
(root / "smoke_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
print(json.dumps(metadata, indent=2, sort_keys=True))
PY

echo "Brev smoke passed. Artifacts: $RUN_ROOT"
