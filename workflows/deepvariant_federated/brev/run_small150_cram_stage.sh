#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PRIVATE_ROOT="${DVFED_SMALL150_ROOT:-$HOME/workspace/dvfed-small150}"
export NXF_HOME="$PRIVATE_ROOT/nextflow_home"
mkdir -p "$NXF_HOME" "$PRIVATE_ROOT/nextflow_work" "$PRIVATE_ROOT/logs" "$PRIVATE_ROOT/raw_cache"
cd "$REPO"

"$PRIVATE_ROOT/runtime/bin/nextflow" run \
  -ansi-log false \
  "$REPO/workflows/deepvariant_federated/brev/prepare_small150_brev.nf" \
  -c "$REPO/workflows/deepvariant_federated/brev/nextflow.small150.config" \
  -work-dir "$PRIVATE_ROOT/nextflow_work" \
  -resume \
  --cram_only true \
  --plan "$PRIVATE_ROOT/small150_plan.tsv" \
  --input_root "$PRIVATE_ROOT/inputs" \
  --example_root "$PRIVATE_ROOT/examples" \
  --capture_bed "$PRIVATE_ROOT/bootstrap/agilent.targets.grch38.bed" \
  --reference "$PRIVATE_ROOT/bootstrap/reference/GRCh38_full.fa" \
  --raw_cache_dir "$PRIVATE_ROOT/raw_cache" \
  --samtools_image quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
  --bedtools_image quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
