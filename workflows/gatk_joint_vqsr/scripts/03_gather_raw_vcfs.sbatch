#!/usr/bin/env bash
#SBATCH --job-name=gatk-gather
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/gather-%j.out
#SBATCH --error=logs/gather-%j.err
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$PWD}/scripts/lib.sh"
for v in REFERENCE INTERVALS RESULTS_ROOT TABIX_BIN; do require_var "$v"; done
args=()
while IFS= read -r interval; do
  [[ -z "$interval" || "$interval" == \#* ]] && continue
  [[ -e "$RESULTS_ROOT/status/genotype.$interval.complete" ]] || { echo "Missing interval: $interval" >&2; exit 1; }
  args+=(--INPUT "$RESULTS_ROOT/raw/$interval.vcf.gz")
done < "$INTERVALS"
mkdir -p "$RESULTS_ROOT/raw" "$RESULTS_ROOT/status"
run_gatk GatherVcfs "${args[@]}" --OUTPUT "$RESULTS_ROOT/raw/cohort.raw.vcf.gz"
"$TABIX_BIN" -f -p vcf "$RESULTS_ROOT/raw/cohort.raw.vcf.gz"
[[ -s "$RESULTS_ROOT/raw/cohort.raw.vcf.gz" && -s "$RESULTS_ROOT/raw/cohort.raw.vcf.gz.tbi" ]] || exit 1
touch "$RESULTS_ROOT/status/gather.complete"
