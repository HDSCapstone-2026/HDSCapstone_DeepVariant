#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from federated_variant_calling.data import generate_synthetic_data
generate_synthetic_data()
PY
pytest -q
python - <<'PY'
import yaml
from federated_variant_calling.server_app import run_federated
with open("configs/test.yaml") as f: config = yaml.safe_load(f)
run_federated(config)
PY
python - <<'PY'
import yaml
from federated_variant_calling.baselines import run_baselines
with open("configs/test.yaml") as f: config = yaml.safe_load(f)
run_baselines("data", "outputs", config)
PY
python scripts/validate_results.py
