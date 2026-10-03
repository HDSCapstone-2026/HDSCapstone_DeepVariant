#!/usr/bin/env bash
set -euo pipefail
callable=${1:?callable BED}; benchmark=${2:?benchmark BED}; output=${3:-eda/tables/benchmark_region_overlap.tsv}
mkdir -p "$(dirname "$output")"
printf 'benchmark\tcallable_bp\tbenchmark_bp\tintersection_bp\tjaccard\n' > "$output"
if command -v bedtools >/dev/null 2>&1; then
  c=$(awk '{n += $3-$2} END {print n+0}' "$callable"); b=$(awk '{n += $3-$2} END {print n+0}' "$benchmark")
  i=$(bedtools intersect -a "$callable" -b "$benchmark" | awk '{n += $3-$2} END {print n+0}')
  j=$(awk -v i="$i" -v c="$c" -v b="$b" 'BEGIN {d=c+b-i; if(d==0) print "NA"; else print i/d}')
  printf 'benchmark\t%s\t%s\t%s\t%s\n' "$c" "$b" "$i" "$j" >> "$output"
else
  printf 'benchmark\tNA\tNA\tNA\tNA\n' >> "$output"
fi
