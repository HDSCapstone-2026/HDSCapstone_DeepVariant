#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$ROOT/config/config.sh}"
[[ -s "$CONFIG_FILE" ]] || { echo "Missing config: $CONFIG_FILE" >&2; exit 2; }
source "$CONFIG_FILE"
require_var() { local name="$1"; [[ -n "${!name:-}" ]] || { echo "Required config variable is empty: $name" >&2; exit 2; }; }
run_gatk() {
  if command -v "$GATK_BIN" >/dev/null 2>&1; then "$GATK_BIN" "$@"; else
    [[ -s "$GATK_IMAGE" ]] || { echo "GATK executable/image unavailable" >&2; exit 2; }
    "$SINGULARITY_BIN" exec "$GATK_IMAGE" gatk "$@"
  fi
}
require_native_tool() { command -v "$1" >/dev/null 2>&1 || { echo "Missing tool: $1" >&2; exit 2; }; }
interval_count() { awk 'NF && $1 !~ /^#/ { n++ } END { print n + 0 }' "$INTERVALS"; }
interval_at() { awk -v wanted="$1" 'NF && $1 !~ /^#/ { if (n++ == wanted) { print $1; exit } }' "$INTERVALS"; }
write_run_config() {
  mkdir -p "$RESULTS_ROOT/qc"
  {
    printf 'date_utc=%s\n' "$(date -u +%FT%TZ)"
    printf 'config=%s\nreference=%s\nsample_map=%s\nintervals=%s\nwork_root=%s\nresults_root=%s\ngatk_image=%s\nsnp_max_gaussians=%s\nindel_max_gaussians=%s\nsnp_tranche=%s\nindel_tranche=%s\nsnp_annotations=%s\nindel_annotations=%s\n' "$CONFIG_FILE" "$REFERENCE" "$SAMPLE_MAP" "$INTERVALS" "$WORK_ROOT" "$RESULTS_ROOT" "$GATK_IMAGE" "$SNP_MAX_GAUSSIANS" "$INDEL_MAX_GAUSSIANS" "$SNP_TRANCHE_FILTER_LEVEL" "$INDEL_TRANCHE_FILTER_LEVEL" "$SNP_ANNOTATIONS" "$INDEL_ANNOTATIONS"
  } > "$RESULTS_ROOT/qc/run_config.txt"
}
