#!/usr/bin/env bash
#SBATCH --job-name=gatk-assets
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gatk-assets_%j.out
#SBATCH --error=logs/gatk-assets_%j.err

# Download reusable software/reference assets on a compute node. Do not run this
# on a login node. Downloads are written to temporary names and moved into place
# only after their corresponding command succeeds.
set -euo pipefail

: "${SLURM_JOB_ID:?Submit with sbatch; do not run directly}"
: "${SLURM_SUBMIT_DIR:?Submit from the Cannon project root}"

asset_root="${GATK_ASSET_ROOT:-/n/netscratch/sromerobrufau_lab/Lab/hwang1/gatk-baseline}"
gatk_version="${GATK_VERSION:-4.6.2.0}"
reference_url="${REFERENCE_URL:-https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa}"

container_dir="$asset_root/containers"
reference_dir="$asset_root/refs"
mkdir -p "$container_dir" "$reference_dir"

gatk_image="$container_dir/gatk-${gatk_version}.sif"
samtools_image="$container_dir/samtools-1.22.1.sif"
reference="$reference_dir/GRCh38_full.fa"

pull_image() {
    local source="$1"
    local target="$2"
    if [[ -s "$target" ]]; then
        return
    fi
    local partial="${target}.partial-${SLURM_JOB_ID}"
    rm -f "$partial"
    singularity pull "$partial" "$source"
    mv "$partial" "$target"
}

pull_image "docker://broadinstitute/gatk:${gatk_version}" "$gatk_image"
pull_image "docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0" "$samtools_image"

singularity exec "$gatk_image" gatk --version
singularity exec "$gatk_image" python3 --version
singularity exec "$samtools_image" samtools --version | head -1

if [[ ! -s "$reference" ]]; then
    partial="${reference}.partial-${SLURM_JOB_ID}"
    rm -f "$partial"
    curl --fail --location --retry 3 --retry-delay 5 --output "$partial" "$reference_url"
    mv "$partial" "$reference"
fi

if [[ ! -s "${reference}.fai" ]]; then
    singularity exec "$samtools_image" samtools faidx "$reference"
fi

dictionary="${reference%.fa}.dict"
if [[ ! -s "$dictionary" ]]; then
    singularity exec "$gatk_image" gatk CreateSequenceDictionary -R "$reference" -O "$dictionary"
fi

test -s "$reference"
test -s "${reference}.fai"
test -s "$dictionary"

cat > "$asset_root/gatk-assets.env" <<EOF
export GATK_ASSET_ROOT='$asset_root'
export GATK_CONTAINER='$gatk_image'
export SAMTOOLS_CONTAINER='$samtools_image'
export REFERENCE='$reference'
EOF

printf 'GATK_ASSETS_READY\n'
printf 'Reference: %s\nGATK image: %s\nSamtools image: %s\n' "$reference" "$gatk_image" "$samtools_image"
