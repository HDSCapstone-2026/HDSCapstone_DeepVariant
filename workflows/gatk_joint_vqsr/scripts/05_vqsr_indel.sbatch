#!/usr/bin/env bash
#SBATCH --job-name=gatk-vqsr-indel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/vqsr-indel-%j.out
#SBATCH --error=logs/vqsr-indel-%j.err
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/lib.sh"
for v in REFERENCE RESULTS_ROOT INDEL_MILLS INDEL_AXIOM INDEL_DBSNP; do require_var "$v"; done
[[ -e "$RESULTS_ROOT/status/vqsr.snp.complete" ]] || { echo "SNP VQSR incomplete" >&2; exit 1; }
mkdir -p "$RESULTS_ROOT/recalibrated" "$RESULTS_ROOT/status"
RAW="$RESULTS_ROOT/recalibrated/cohort.vqsr.snp.vcf.gz"
RECAL="$RESULTS_ROOT/recalibrated/cohort.indel.recal"
TRANCHES="$RESULTS_ROOT/recalibrated/cohort.indel.tranches"
OUT="$RESULTS_ROOT/recalibrated/cohort.vqsr.snp.indel.vcf.gz"
resources=(
  "--resource:mills,known=$INDEL_MILLS_KNOWN,training=$INDEL_MILLS_TRAINING,truth=$INDEL_MILLS_TRUTH,prior=$INDEL_MILLS_PRIOR" "$INDEL_MILLS"
  "--resource:axiom,known=$INDEL_AXIOM_KNOWN,training=$INDEL_AXIOM_TRAINING,truth=$INDEL_AXIOM_TRUTH,prior=$INDEL_AXIOM_PRIOR" "$INDEL_AXIOM"
  "--resource:dbsnp,known=$INDEL_DBSNP_KNOWN,training=$INDEL_DBSNP_TRAINING,truth=$INDEL_DBSNP_TRUTH,prior=$INDEL_DBSNP_PRIOR" "$INDEL_DBSNP"
)
annotations=(); for a in $INDEL_ANNOTATIONS; do annotations+=(--annotation "$a"); done
model_args=(); [[ -n "$INDEL_MAX_GAUSSIANS" ]] && model_args+=(--max-gaussians "$INDEL_MAX_GAUSSIANS")
run_gatk --java-options "-Xmx${MEM_VQSR_GB}g" VariantRecalibrator -R "$REFERENCE" -V "$RAW" -mode INDEL "${resources[@]}" "${annotations[@]}" "${model_args[@]}" --recal-file "$RECAL" --tranches-file "$TRANCHES" --rscript-file "$RESULTS_ROOT/recalibrated/cohort.indel.plots.R"
run_gatk --java-options "-Xmx${MEM_VQSR_GB}g" ApplyVQSR -R "$REFERENCE" -V "$RAW" -mode INDEL --recal-file "$RECAL" --tranches-file "$TRANCHES" --tranches-filter-level "$INDEL_TRANCHE_FILTER_LEVEL" -O "$OUT"
[[ -s "$OUT" && -s "$OUT.tbi" ]] || exit 1
touch "$RESULTS_ROOT/status/vqsr.indel.complete"
