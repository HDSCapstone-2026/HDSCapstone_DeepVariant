#!/usr/bin/env bash
#SBATCH --job-name=gatk-nextflow
#SBATCH --output=gatk-nextflow-%j.out
#SBATCH --error=gatk-nextflow-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${REFERENCE:?Set REFERENCE to the indexed FASTA}"
: "${SAMPLES:?Set SAMPLES to the sample TSV}"
: "${INTERVAL:?Set INTERVAL to contig:start-end}"
: "${OUTPUT:?Set OUTPUT to the results directory}"
: "${GATK_CONTAINER:?Set GATK_CONTAINER to a versioned local SIF containing GATK and Python3}"
: "${WORK_DIR:?Set WORK_DIR to persistent shared Nextflow work storage}"
for tool in nextflow singularity; do command -v "$tool" >/dev/null; done
[[ -s "$GATK_CONTAINER" ]] || { echo 'Missing GATK_CONTAINER' >&2; exit 1; }
export NXF_OPTS="${NXF_OPTS:-} -Xmx3g"
args=()
[[ -z "${PARTITION:-}" ]] || args+=(--partition "$PARTITION")
[[ -z "${ACCOUNT:-}" ]] || args+=(--account "$ACCOUNT")
[[ "${RESUME:-0}" != 1 ]] || args+=(-resume)
nextflow run NF_gatk_baseline/gatk_baseline.nf -profile slurm \
    --reference "$REFERENCE" --samples "$SAMPLES" --interval "$INTERVAL" \
    --outdir "$OUTPUT" --gatk_container "$GATK_CONTAINER" \
    -work-dir "$WORK_DIR" "${args[@]}"
