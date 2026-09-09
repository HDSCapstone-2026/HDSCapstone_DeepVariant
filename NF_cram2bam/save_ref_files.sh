#!/bin/bash
set -euo pipefail

# --- Config ---
SIF="$HOME/containers/samtools_latest.sif"
REF_DIR="$HOME/refs"
REF_FASTA="${REF_DIR}/GRCh38_full.fa"
REF_URL="https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa"

# --- Dependency check: samtools via Singularity container ---
check_samtools() {
    if [[ ! -f "$SIF" ]]; then
        echo "ERROR: samtools Singularity image not found at $SIF" >&2
        echo "Pull it first with:" >&2
        echo "  singularity pull $SIF docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0" >&2
        exit 1
    fi

    if ! command -v singularity &> /dev/null; then
        echo "ERROR: singularity command not found — is the module loaded?" >&2
        echo "Try: module load singularity" >&2
        exit 1
    fi

    if ! singularity exec "$SIF" samtools --version &> /dev/null; then
        echo "ERROR: samtools inside $SIF failed to run — image may be corrupt or incompatible" >&2
        exit 1
    fi

    echo "samtools dependency check passed: $(singularity exec "$SIF" samtools --version | head -1)"
}

check_samtools

# --- Download and index reference ---
mkdir -p "$REF_DIR"

if [[ -f "$REF_FASTA" && -f "${REF_FASTA}.fai" ]]; then
    echo "Reference already present and indexed at $REF_FASTA — skipping download."
    exit 0
fi

echo "Downloading reference genome..."
curl -L -o "$REF_FASTA" "$REF_URL"

echo "Indexing reference genome..."
singularity exec "$SIF" samtools faidx "$REF_FASTA"

echo "Done. Reference ready at $REF_FASTA"
