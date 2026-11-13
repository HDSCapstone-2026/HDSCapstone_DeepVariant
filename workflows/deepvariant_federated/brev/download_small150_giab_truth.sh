#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-$HOME/workspace/dvfed-small150}"
DEST="$ROOT/bootstrap/giab_truth"
BASE=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release
mkdir -p "$DEST"

fetch_one() {
  local sample="$1" relative="$2"
  local base dir stem name
  base="$BASE/$relative/NISTv4.2.1/GRCh38"
  dir="$DEST/$sample"
  stem="${sample}_GRCh38_1_22_v4.2.1_benchmark"
  mkdir -p "$dir"
  for name in "$stem.vcf.gz" "$stem.vcf.gz.tbi" "$stem.bed" "${stem}_noinconsistent.bed"; do
    if curl -fsSI --max-time 30 "$base/$name" >/dev/null; then
      curl -fL --retry 5 --retry-all-errors --retry-delay 5 -C - \
        -o "$dir/$name" "$base/$name"
    fi
  done
  test -s "$dir/$stem.vcf.gz"
  test -s "$dir/$stem.vcf.gz.tbi"
  test -s "$dir/$stem.bed" || test -s "$dir/${stem}_noinconsistent.bed"
  echo "$sample complete"
}

export -f fetch_one
export ROOT DEST BASE
printf '%s\t%s\n' \
  HG001 NA12878_HG001 \
  HG002 AshkenazimTrio/HG002_NA24385_son \
  HG003 AshkenazimTrio/HG003_NA24149_father \
  HG004 AshkenazimTrio/HG004_NA24143_mother \
  HG005 ChineseTrio/HG005_NA24631_son \
  HG006 ChineseTrio/HG006_NA24694_father \
  HG007 ChineseTrio/HG007_NA24695_mother \
  | xargs -P 7 -n 2 bash -c 'set -euo pipefail; fetch_one "$1" "$2"' _
