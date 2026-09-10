#!/usr/bin/env bash
#SBATCH --job-name=capstone_smoke
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

# Select a verified accessible partition on the sbatch command line.
# Load an existing environment before submission, or export PYTHON_MODULE
# with the exact module name confirmed on Cannon.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through sbatch; do not run directly}"
: "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
: "${LOGIN_HOSTNAME:?Export LOGIN_HOSTNAME from the login node before submitting}"
cd "$SLURM_SUBMIT_DIR"
compute_hostname=$(hostname)
if [[ "$compute_hostname" == "$LOGIN_HOSTNAME" ]]; then
    echo 'ERROR: job hostname matches the login node' >&2
    exit 1
fi
if [[ -n "${PYTHON_MODULE:-}" ]]; then
    module load "$PYTHON_MODULE"
fi
python_executable=${PYTHON_EXECUTABLE:-python3}
command -v "$python_executable"
printf 'Date: %s\nHostname: %s\nUser: %s\nWorking directory: %s\nJob ID: %s\nCPUs: %s\n' \
    "$(date -u)" "$compute_hostname" "$(whoami)" "$PWD" "$SLURM_JOB_ID" "${SLURM_CPUS_PER_TASK:-unknown}"
if type module >/dev/null 2>&1; then module list; fi
"$python_executable" --version
"$python_executable" - <<'PY'
import os
import socket
import sys
print('Python executable:', sys.executable)
print('Python version:', sys.version)
print('Compute hostname:', socket.gethostname())
print('SLURM_JOB_ID:', os.environ['SLURM_JOB_ID'])
print('Smoke test passed.')
PY
printf 'SMOKE_TEST_SUCCESS\n=== SUCCESS ===\n'
