#!/bin/bash
# Supply PROJECT_ROOT and optionally ENVIRONMENT. No account or partition is assumed.
#SBATCH --job-name=flower_test
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/flower_%j.out
#SBATCH --error=logs/flower_%j.err
set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT to this checkout}"
if [[ -n "${ENVIRONMENT:-}" ]]; then source "$ENVIRONMENT"; fi
cd "$PROJECT_ROOT/workflows/deepvariant_federated/flower_app"
bash scripts/run_local_test.sh
