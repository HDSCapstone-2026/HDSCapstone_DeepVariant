#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${ROOT}/refs" "${ROOT}/containers" "${ROOT}/certs" "${ROOT}/giab_truth/HG001" "${ROOT}/bin"

command -v nextflow >/dev/null || { curl -fsSL https://get.nextflow.io -o "${ROOT}/bin/nextflow"; chmod +x "${ROOT}/bin/nextflow"; }
command -v singularity >/dev/null || command -v apptainer >/dev/null || echo 'WARNING: install Singularity/Apptainer before running real tasks.' >&2

PULL="${SINGULARITY:-${APPTAINER:-singularity}}"
pull_if_missing() { [[ -s "$1" ]] || "$PULL" pull "$1" "$2"; }
pull_if_missing "${ROOT}/containers/samtools_1.22.1.sif" docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0
pull_if_missing "${ROOT}/containers/bedtools_2.31.1.sif" docker://quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
pull_if_missing "${ROOT}/containers/gatk-4.6.1.0.sif" docker://us.gcr.io/broad-gatk/gatk:4.6.1.0

if [[ -f /etc/pki/tls/certs/ca-bundle.crt && ! -s "${ROOT}/certs/ca-bundle.crt" ]]; then cp /etc/pki/tls/certs/ca-bundle.crt "${ROOT}/certs/ca-bundle.crt"; fi
if [[ -f /etc/ssl/certs/ca-certificates.crt && ! -s "${ROOT}/certs/ca-bundle.crt" ]]; then cp /etc/ssl/certs/ca-certificates.crt "${ROOT}/certs/ca-bundle.crt"; fi

if command -v conda >/dev/null && ! conda env list | awk '{print $1}' | grep -qx happy_eval; then
  if command -v mamba >/dev/null; then mamba create -n happy_eval -c conda-forge -c bioconda hap.py rtg-tools matplotlib pandas -y; else conda create -n happy_eval -c conda-forge -c bioconda hap.py rtg-tools matplotlib pandas -y; fi
fi

REF="${ROOT}/refs/GRCh38_full.fa"
if [[ ! -s "${REF}" ]]; then curl -fL -o "${REF}.part" 'https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa' && mv "${REF}.part" "${REF}"; fi
[[ -s "${REF}.fai" ]] || samtools faidx "${REF}"
[[ -s "${REF%.fa}.dict" ]] || { command -v gatk >/dev/null && gatk CreateSequenceDictionary -R "${REF}" -O "${REF%.fa}.dict"; }
[[ -d "${ROOT}/refs/GRCh38_full.sdf" ]] || rtg format -o "${ROOT}/refs/GRCh38_full.sdf" "${REF}"

BASE='https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/NA12878_HG001/NISTv4.2.1/GRCh38'
for asset in HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz.tbi HG001_GRCh38_1_22_v4.2.1_benchmark.bed; do
  if [[ ! -s "${ROOT}/giab_truth/HG001/${asset}" ]]; then
    curl -fL -o "${ROOT}/giab_truth/HG001/${asset}.part" "${BASE}/${asset}"
    mv "${ROOT}/giab_truth/HG001/${asset}.part" "${ROOT}/giab_truth/HG001/${asset}"
  fi
done
echo "Setup complete. Activate happy_eval directly inside HapPyEval tasks."
