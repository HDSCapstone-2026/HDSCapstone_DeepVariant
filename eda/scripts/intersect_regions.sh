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
  c=$(awk '{n += $3-$2} END {print n+0}' "$callable"); b=$(awk '{n += $3-$2} END {print n+0}' "$benchmark")
  i=$(awk 'NR==FNR {if ($0 !~ /^#/ && NF>=3) {n++; bc[n]=$1; bs[n]=$2; be[n]=$3} next} $0 !~ /^#/ && NF>=3 {for (j=1;j<=n;j++) if (bc[j]==$1 && bs[j]<$3 && be[j]>$2) {x=(bs[j]>$2?bs[j]:$2); y=(be[j]<$3?be[j]:$3); if(y>x) z+=y-x}} END {print z+0}' "$benchmark" "$callable")
  j=$(awk -v i="$i" -v c="$c" -v b="$b" 'BEGIN {d=c+b-i; if(d==0) print "NA"; else print i/d}')
  printf 'benchmark\t%s\t%s\t%s\t%s\n' "$c" "$b" "$i" "$j" >> "$output"
fi
