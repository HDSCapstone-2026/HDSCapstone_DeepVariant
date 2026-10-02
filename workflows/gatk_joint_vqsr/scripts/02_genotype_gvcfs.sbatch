#!/usr/bin/env bash
#SBATCH --job-name=gatk-genotype
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/genotype-%A_%a.out
#SBATCH --error=logs/genotype-%A_%a.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/lib.sh"
for v in REFERENCE INTERVALS WORK_ROOT RESULTS_ROOT; do require_var "$v"; done
INTERVAL="$(interval_at "${SLURM_ARRAY_TASK_ID:?}")"
WORKSPACE="$WORK_ROOT/genomicsdb/${INTERVAL//:/_}"
[[ -e "$WORKSPACE/.gatk_joint_complete" ]] || { echo "GenomicsDB incomplete: $INTERVAL" >&2; exit 1; }
OUT="$RESULTS_ROOT/raw/$INTERVAL.vcf.gz"
mkdir -p "$RESULTS_ROOT/raw" "$RESULTS_ROOT/status"
run_gatk --java-options "-Xmx${MEM_GENOTYPE_GB}g" GenotypeGVCFs -R "$REFERENCE" -V "gendb://$WORKSPACE" -O "$OUT"
[[ -s "$OUT" && -s "$OUT.tbi" ]] || { echo "Missing genotype output: $OUT" >&2; exit 1; }
touch "$RESULTS_ROOT/status/genotype.$INTERVAL.complete"
