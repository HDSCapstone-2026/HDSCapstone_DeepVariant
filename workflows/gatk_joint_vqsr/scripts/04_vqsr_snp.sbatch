#!/usr/bin/env bash
#SBATCH --job-name=gatk-vqsr-snp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/vqsr-snp-%j.out
#SBATCH --error=logs/vqsr-snp-%j.err
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/lib.sh"
for v in REFERENCE RESULTS_ROOT SNP_HAPMAP SNP_OMNI SNP_1000G SNP_DBSNP; do require_var "$v"; done
[[ -e "$RESULTS_ROOT/status/gather.complete" ]] || { echo "Gather step incomplete" >&2; exit 1; }
mkdir -p "$RESULTS_ROOT/recalibrated" "$RESULTS_ROOT/status"
RAW="$RESULTS_ROOT/raw/cohort.raw.vcf.gz"
RECAL="$RESULTS_ROOT/recalibrated/cohort.snp.recal"
TRANCHES="$RESULTS_ROOT/recalibrated/cohort.snp.tranches"
OUT="$RESULTS_ROOT/recalibrated/cohort.vqsr.snp.vcf.gz"
resources=(
  "--resource:hapmap,known=$SNP_HAPMAP_KNOWN,training=$SNP_HAPMAP_TRAINING,truth=$SNP_HAPMAP_TRUTH,prior=$SNP_HAPMAP_PRIOR" "$SNP_HAPMAP"
  "--resource:omni,known=$SNP_OMNI_KNOWN,training=$SNP_OMNI_TRAINING,truth=$SNP_OMNI_TRUTH,prior=$SNP_OMNI_PRIOR" "$SNP_OMNI"
  "--resource:1000G,known=$SNP_1000G_KNOWN,training=$SNP_1000G_TRAINING,truth=$SNP_1000G_TRUTH,prior=$SNP_1000G_PRIOR" "$SNP_1000G"
  "--resource:dbsnp,known=$SNP_DBSNP_KNOWN,training=$SNP_DBSNP_TRAINING,truth=$SNP_DBSNP_TRUTH,prior=$SNP_DBSNP_PRIOR" "$SNP_DBSNP"
)
annotations=(); for a in $SNP_ANNOTATIONS; do annotations+=(--annotation "$a"); done
model_args=(); [[ -n "$SNP_MAX_GAUSSIANS" ]] && model_args+=(--max-gaussians "$SNP_MAX_GAUSSIANS")
run_gatk --java-options "-Xmx${MEM_VQSR_GB}g" VariantRecalibrator -R "$REFERENCE" -V "$RAW" -mode SNP "${resources[@]}" "${annotations[@]}" "${model_args[@]}" --recal-file "$RECAL" --tranches-file "$TRANCHES" --rscript-file "$RESULTS_ROOT/recalibrated/cohort.snp.plots.R"
run_gatk --java-options "-Xmx${MEM_VQSR_GB}g" ApplyVQSR -R "$REFERENCE" -V "$RAW" -mode SNP --recal-file "$RECAL" --tranches-file "$TRANCHES" --tranches-filter-level "$SNP_TRANCHE_FILTER_LEVEL" -O "$OUT"
[[ -s "$OUT" && -s "$OUT.tbi" ]] || exit 1
touch "$RESULTS_ROOT/status/vqsr.snp.complete"
