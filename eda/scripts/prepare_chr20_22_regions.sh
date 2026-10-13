#!/usr/bin/env bash
# Build a normalized BED restricted to chromosomes 20, 21, and 22.
# Usage: prepare_chr20_22_regions.sh input.bed output.bed
set -euo pipefail
input=${1:?input BED}
output=${2:?output BED}
mkdir -p "$(dirname "$output")"
awk 'BEGIN {OFS="\t"} $0 !~ /^#/ && NF >= 3 && $1 ~ /^(chr)?(20|21|22)$/ {print $1,$2,$3,$4}' "$input" \
  | sort -k1,1V -k2,2n -k3,3n \
  > "$output"
test -s "$output"
printf 'wrote %s (%s intervals)\n' "$output" "$(wc -l < "$output" | tr -d ' ')"
