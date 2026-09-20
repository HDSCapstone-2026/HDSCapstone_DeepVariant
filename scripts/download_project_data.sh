#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-$HOME/HDSCapstone_data}"
REF_DIR="$DATA_ROOT/refs"
GIAB_DIR="$DATA_ROOT/giab_truth/HG001"

mkdir -p "$REF_DIR" "$GIAB_DIR"

module load ncf/1.0.0-fasrc01
module load awscli/2.13.25-linux_x64-ncf

SAMTOOLS_IMAGE="${SAMTOOLS_IMAGE:-$DATA_ROOT/containers/samtools-1.22.1.sif}"

if command -v samtools >/dev/null 2>&1; then
    SAMTOOLS=(samtools)
elif command -v singularity >/dev/null 2>&1; then
    mkdir -p "$(dirname "$SAMTOOLS_IMAGE")"
    if [[ ! -s "$SAMTOOLS_IMAGE" ]]; then
        echo "Pulling samtools container: $SAMTOOLS_IMAGE"
        singularity pull "${SAMTOOLS_IMAGE}.partial" \
            docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0
        mv "${SAMTOOLS_IMAGE}.partial" "$SAMTOOLS_IMAGE"
    fi
    SAMTOOLS=(singularity exec "$SAMTOOLS_IMAGE" samtools)
else
    echo "Neither native samtools nor Singularity is available." >&2
    exit 1
fi

download_if_missing() {
    local url="$1"
    local output="$2"

    if [[ -s "$output" ]]; then
        echo "Already exists: $output"
        return
    fi

    echo "Downloading: $output"
    curl --fail --location --retry 3 --output "${output}.partial" "$url"
    mv "${output}.partial" "$output"
}

echo "Checking 1000 Genomes DRAGEN access..."

CRAM_PREFIX="s3://1000genomes-dragen-v4-4-7/data/individuals/hg38-alt_masked.cnv.graph.hla.methyl_cg.rna-11-r5.0-2/NA12878"
aws s3 ls --no-sign-request "$CRAM_PREFIX/" > "$DATA_ROOT/NA12878_s3_listing.txt"

echo "NA12878 remote files:"
cat "$DATA_ROOT/NA12878_s3_listing.txt"

echo "Downloading GRCh38 reference..."

REFERENCE_URL="https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa"
REFERENCE="$REF_DIR/GRCh38_full.fa"

download_if_missing "$REFERENCE_URL" "$REFERENCE"

if [[ ! -s "${REFERENCE}.fai" ]]; then
    "${SAMTOOLS[@]}" faidx "$REFERENCE"
fi

echo "Downloading GIAB HG001/NA12878 truth files..."

GIAB_BASE="https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/NA12878_HG001/NISTv4.2.1/GRCh38"

download_if_missing \
    "$GIAB_BASE/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz" \
    "$GIAB_DIR/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"

download_if_missing \
    "$GIAB_BASE/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz.tbi" \
    "$GIAB_DIR/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz.tbi"

download_if_missing \
    "$GIAB_BASE/HG001_GRCh38_1_22_v4.2.1_benchmark.bed" \
    "$GIAB_DIR/HG001_GRCh38_1_22_v4.2.1_benchmark.bed"

echo
echo "Data setup complete."
echo
find "$DATA_ROOT" -type f -printf '%p\t%s bytes\n'
