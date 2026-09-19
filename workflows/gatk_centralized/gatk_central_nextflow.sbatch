#!/bin/bash
#SBATCH -J gatk_centralized
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH --time=08:00:00

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${SCRIPT_DIR}/logs"
module load jdk/26-fasrc01 2>/dev/null || module load jdk 2>/dev/null || true

: "${NEXTFLOW:=nextflow}"
: "${PARTITION:=serial_requeue}"
: "${ACCOUNT:=}"
: "${OUTDIR:=${SCRIPT_DIR}/results}"
: "${WORKDIR:=${SCRIPT_DIR}/work}"
: "${REFERENCE:?Set REFERENCE to the GRCh38 FASTA}"
: "${REFERENCE_FAI:?Set REFERENCE_FAI}"
: "${REFERENCE_DICT:?Set REFERENCE_DICT}"
: "${TRUTH_VCF:?Set TRUTH_VCF}"
: "${TRUTH_VCF_TBI:?Set TRUTH_VCF_TBI}"
: "${CONFIDENT_BED:?Set CONFIDENT_BED}"
: "${RTG_SDF:?Set RTG_SDF}"
: "${SAMPLES:=${SCRIPT_DIR}/src/manifest.csv}"
: "${CRAM_BASE:=https://1000genomes-dragen-v4-4-7.s3.amazonaws.com/data/individuals/hg38-alt_masked.cnv.graph.hla.methyl_cg.rna-11-r5.0-2}"
: "${GATK_IMAGE:=${SCRIPT_DIR}/containers/gatk-4.6.1.0.sif}"
: "${SAMTOOLS_IMAGE:=${SCRIPT_DIR}/containers/samtools_1.22.1.sif}"
: "${BEDTOOLS_IMAGE:=${SCRIPT_DIR}/containers/bedtools_2.31.1.sif}"
: "${CERT_PATH:=${HOME}/certs/ca-bundle.crt}"
export SINGULARITYENV_SSL_CERT_FILE="${CERT_PATH}"
export SINGULARITYENV_CURL_CA_BUNDLE="${CERT_PATH}"

cd "${SCRIPT_DIR}"
"${NEXTFLOW}" run gatk_central_pipeline.nf -profile slurm -resume \
  --partition "${PARTITION}" --account "${ACCOUNT}" --outdir "${OUTDIR}" -work-dir "${WORKDIR}" \
  --reference "${REFERENCE}" --reference_fai "${REFERENCE_FAI}" --reference_dict "${REFERENCE_DICT}" \
  --truth_vcf "${TRUTH_VCF}" --truth_vcf_tbi "${TRUTH_VCF_TBI}" --confident_bed "${CONFIDENT_BED}" \
  --rtg_sdf "${RTG_SDF}" --samples "${SAMPLES}" --cram_base "${CRAM_BASE}" \
  --gatk_image "${GATK_IMAGE}" --samtools_image "${SAMTOOLS_IMAGE}" --bedtools_image "${BEDTOOLS_IMAGE}"
