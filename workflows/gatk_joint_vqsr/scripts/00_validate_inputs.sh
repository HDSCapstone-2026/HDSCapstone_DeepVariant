#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/lib.sh"
for v in ACCOUNT PARTITION REFERENCE SAMPLE_MAP INTERVALS WORK_ROOT RESULTS_ROOT GATK_IMAGE; do require_var "$v"; done
require_native_tool "$BCFTOOLS_BIN"
require_native_tool "$TABIX_BIN"
[[ -s "$REFERENCE" && -s "$REFERENCE.fai" && -s "${REFERENCE%.*}.dict" ]] || { echo "Reference or sidecar missing" >&2; exit 1; }
[[ -s "$SAMPLE_MAP" && -s "$INTERVALS" ]] || { echo "Sample map or intervals missing" >&2; exit 1; }
if ! command -v "$GATK_BIN" >/dev/null 2>&1; then [[ -s "$GATK_IMAGE" ]] || { echo "GATK image missing" >&2; exit 1; }; fi
mkdir -p "$WORK_ROOT" "$RESULTS_ROOT/qc"
REPORT="$RESULTS_ROOT/qc/input_validation.txt"
exec > >(tee "$REPORT")
echo "Input validation: $(date -u +%FT%TZ)"
run_gatk --version
"$BCFTOOLS_BIN" --version | head -1
"$TABIX_BIN" --version 2>&1 | head -1 || true
declare -A seen=()
sample_count=0
while IFS=$'\t' read -r sample vcf extra; do
  [[ -z "${sample:-}" || "$sample" == \#* ]] && continue
  [[ -z "${vcf:-}" || -n "${extra:-}" ]] && { echo "Invalid sample-map row: $sample" >&2; exit 1; }
  [[ "$sample" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Unsafe sample ID: $sample" >&2; exit 1; }
  [[ -z "${seen[$sample]:-}" ]] || { echo "Duplicate sample: $sample" >&2; exit 1; }
  seen[$sample]=1
  [[ "$vcf" = /* && -s "$vcf" && -s "$vcf.tbi" ]] || { echo "Missing absolute gVCF/index for $sample" >&2; exit 1; }
  "$BCFTOOLS_BIN" query -l "$vcf" | grep -Fxq "$sample" || { echo "Sample mismatch: $sample vs $vcf" >&2; exit 1; }
  sample_count=$((sample_count + 1))
done < "$SAMPLE_MAP"
(( sample_count > 0 )) || { echo "Sample map contains no samples" >&2; exit 1; }
while IFS= read -r interval; do
  [[ -z "$interval" || "$interval" == \#* ]] && continue
  grep -Fq -w "${interval%%:*}" "$REFERENCE.fai" || { echo "Contig absent from reference: ${interval%%:*}" >&2; exit 1; }
done < "$INTERVALS"
for resource in "$SNP_HAPMAP" "$SNP_OMNI" "$SNP_1000G" "$SNP_DBSNP" "$INDEL_MILLS" "$INDEL_AXIOM" "$INDEL_DBSNP"; do
  [[ -s "$resource" && -s "$resource.tbi" ]] || { echo "Missing VQSR resource/index: $resource" >&2; exit 1; }
done
write_run_config
echo "Validated samples=$sample_count intervals=$(interval_count)"
echo "INPUT_VALIDATION_PASSED"
