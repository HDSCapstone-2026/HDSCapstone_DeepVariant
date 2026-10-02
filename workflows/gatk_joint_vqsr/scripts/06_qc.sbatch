#!/usr/bin/env bash
#SBATCH --job-name=gatk-qc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/qc-%j.out
#SBATCH --error=logs/qc-%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/lib.sh"
for v in REFERENCE RESULTS_ROOT; do require_var "$v"; done
[[ -e "$RESULTS_ROOT/status/vqsr.indel.complete" ]] || { echo "INDEL VQSR incomplete" >&2; exit 1; }
FINAL="$RESULTS_ROOT/recalibrated/cohort.vqsr.snp.indel.vcf.gz"
[[ -s "$FINAL" && -s "$FINAL.tbi" ]] || exit 1
mkdir -p "$RESULTS_ROOT/qc"
{
  printf 'date_utc=%s\nfinal_vcf=%s\n' "$(date -u +%FT%TZ)" "$FINAL"
  run_gatk --version
  "$BCFTOOLS_BIN" query -l "$FINAL"
  "$BCFTOOLS_BIN" stats "$FINAL"
} > "$RESULTS_ROOT/qc/final_stats.txt"
printf '%s\n' "$(date -u +%FT%TZ)" > "$RESULTS_ROOT/qc/COMPLETE"
