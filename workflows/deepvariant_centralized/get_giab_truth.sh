#!/bin/bash
# Download NIST GIAB v4.2.1 GRCh38 benchmark files (truth VCF + index + high-confidence BED)
# into giab_truth/HG00X/, matching your existing giab_truth/HG001/ layout.
# Run from your pipeline folder on a login or compute node with internet access.
set -euo pipefail
BASE=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release

declare -A DIRS=(
  [HG001]=NA12878_HG001
  [HG002]=AshkenazimTrio/HG002_NA24385_son
  [HG003]=AshkenazimTrio/HG003_NA24149_father
  [HG004]=AshkenazimTrio/HG004_NA24143_mother
  [HG005]=ChineseTrio/HG005_NA24631_son
  [HG006]=ChineseTrio/HG006_NA24694_father
  [HG007]=ChineseTrio/HG007_NA24695_mother
)

for s in "${!DIRS[@]}"; do
  url="$BASE/${DIRS[$s]}/NISTv4.2.1/GRCh38/"
  echo "== $s  ($url)"
  mkdir -p giab_truth/$s
  # Grab only this sample's benchmark VCF, its index and BED(s); skip everything else in the folder
  wget -q -r -l1 -np -nd -e robots=off -P giab_truth/$s \
       -A "${s}_GRCh38_1_22_v4.2.1_benchmark*" "$url"
  ls -lh giab_truth/$s
done

