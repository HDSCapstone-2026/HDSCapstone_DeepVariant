#!/usr/bin/env bash
#SBATCH --job-name=gatk-gendb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/gendb-%A_%a.out
#SBATCH --error=logs/gendb-%A_%a.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/lib.sh"
for v in ACCOUNT PARTITION REFERENCE SAMPLE_MAP INTERVALS WORK_ROOT; do require_var "$v"; done
INTERVAL="$(interval_at "${SLURM_ARRAY_TASK_ID:?}")"
[[ -n "$INTERVAL" ]] || { echo "No interval for array index" >&2; exit 1; }
WORKSPACE="$WORK_ROOT/genomicsdb/${INTERVAL//:/_}"
mkdir -p "$WORK_ROOT/genomicsdb"
[[ ! -e "$WORKSPACE/.gatk_joint_complete" ]] || { echo "Already complete: $WORKSPACE"; exit 0; }
[[ ! -e "$WORKSPACE/callset.json" ]] || { echo "Existing workspace requires manual review: $WORKSPACE" >&2; exit 1; }
run_gatk --java-options "-DGATK_STACKTRACE_ON_USER_EXCEPTION=true -Xmx${MEM_IMPORT_GB}g" GenomicsDBImport \
  --genomicsdb-workspace-path "$WORKSPACE" --sample-name-map "$SAMPLE_MAP" \
  --reader-threads "$CPUS_IMPORT" -L "$INTERVAL"
touch "$WORKSPACE/.gatk_joint_complete"
