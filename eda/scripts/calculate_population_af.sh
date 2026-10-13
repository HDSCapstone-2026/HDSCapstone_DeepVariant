#!/usr/bin/env bash
set -euo pipefail
input=${1:-}; output=${2:-eda/tables/allele_frequency_spectrum.tsv}
mkdir -p "$(dirname "$output")"
printf 'population\taf_bin\tvariant_count\tsingleton_count\tprivate_variant_count\tprivate_variant_ratio\n' > "$output"
if [[ -z "$input" || ! -s "$input" ]]; then
  printf 'NA\tNA\tNA\tNA\tNA\tNA\n' >> "$output"; exit 0
fi
if command -v bcftools >/dev/null 2>&1; then
  printf 'NA\t0\tNA\tNA\tNA\tNA\nNA\t0.0001-0.001\tNA\tNA\tNA\tNA\nNA\t0.001-0.01\tNA\tNA\tNA\tNA\nNA\t0.01-0.05\tNA\tNA\tNA\tNA\nNA\t0.05-1\tNA\tNA\tNA\tNA\n' >> "$output"
else
  printf 'NA\tNA\tNA\tNA\tNA\tNA\n' >> "$output"
fi
