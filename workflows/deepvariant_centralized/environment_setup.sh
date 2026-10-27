#!/bin/bash
set -euo pipefail

mkdir -p ./refs ./containers ./certs ./giab_truth/HG001 ./training_config ./checkpoints/wgs_pretrained

# Pull containers
echo "Pulling Docker containers..."
singularity pull ./containers/samtools_latest.sif docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0
singularity pull ./containers/deepvariant_latest-gpu.sif docker://google/deepvariant:1.10.0-gpu
singularity pull ./containers/bedtools_v2.31.1.sif docker://quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
singularity pull ./containers/bcftools.sif docker://quay.io/biocontainers/bcftools:1.24--h118bc1c_2
singularity pull ./containers/parabricks_4.7.1-1.sif docker://nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1
singularity pull ./containers/pb_train_4.3.2-1.sif docker://nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1
# TensorRT container: pick the NGC tag whose release notes list TensorRT 10.14.x (to match Parabricks 4.7.1)
singularity pull ./containers/tensorrt_10.14.sif docker://nvcr.io/nvidia/tensorrt:26.01-py3

# tf2onnx env; pin tensorflow to the version inside the DV container so the SavedModel loads cleanly
DV_TF=$(singularity exec ./containers/deepvariant_latest-gpu.sif python3 -c "import tensorflow as tf; print(tf.__version__)")
mamba create -y -n dv_onnx python=3.10
conda activate dv_onnx
pip install "tensorflow-cpu==${DV_TF}" "tf2onnx==1.16.1" "onnx==1.16.2"   # newer onnx needs ml_dtypes>=0.5, which TF pins lower
conda deactivate


# set up nextflow
setup_nextflow() {
    mkdir -p ./bin
    if [[ -x ./bin/nextflow ]]; then
        echo "Nextflow already installed at ./bin/nextflow — skipping."
        return
    fi
    module load jdk
    cd ./bin
    curl -s https://get.nextflow.io | bash
    cd ..
    echo "Nextflow installed at ./bin/nextflow — add this to your PATH or call it directly."
}

setup_nextflow

# locate host's CA bundle 
setup_certs() {
    if [[ -f /etc/pki/tls/certs/ca-bundle.crt ]]; then
        cp /etc/pki/tls/certs/ca-bundle.crt ./certs/ca-bundle.crt
    elif [[ -f /etc/ssl/certs/ca-certificates.crt ]]; then
        cp /etc/ssl/certs/ca-certificates.crt ./certs/ca-bundle.crt
    else
        echo "WARNING: could not find a system CA bundle automatically." >&2
        echo "Set SSL_CERT_FILE manually or locate one with: find /etc -iname '*ca-bundle*' -o -iname '*ca-certificates*'" >&2
    fi
    echo "CA bundle ready at ./certs/ca-bundle.crt"
}

setup_certs

# Set up conda env for hap.py/rtg-tools
if ! conda info --envs | grep -q happy_eval; then
    echo "Creating conda virtual environment for hap.py..."
    mamba create -n happy_eval -c bioconda -c conda-forge hap.py=0.3.14 rtg-tools matplotlib -y
fi

RTG_CFG=$(find ~/.conda/envs/happy_eval -name "rtg.cfg" 2>/dev/null | head -1)
    if [[ -n "$RTG_CFG" ]] && ! grep -q "^RTG_MEM=" "$RTG_CFG"; then
        echo "RTG_MEM=20G" >> "$RTG_CFG"
    fi

# Set up conda env for dv_shuffle
if ! conda info --envs | grep -q dv_shuffle; then
    echo "Creating dv_shuffle conda environment..."
    mamba create -n dv_shuffle -c conda-forge python=3.10 tensorflow-cpu apache-beam -y
    /n/sw/Miniforge3-26.1.0-0/bin/pip install --python "$(find ~/.conda/envs/dv_shuffle -name python3.10 | head -1)" "apache-beam[tfrecord]"
fi

# Download reference genome
if [[ ! -f ./refs/GRCh38_full.fa ]]; then
    echo "Downloading reference genome..."
    echo "NOTE: fasta (.fa) and index (.fai ) files will be stored locally to prevent repeated pulls."
    curl -L -o ./refs/GRCh38_full.fa "https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa"
    singularity exec ./containers/samtools_latest.sif samtools faidx ./refs/GRCh38_full.fa
else
    echo "Reference genome files already exist - skipping download."
fi

# NOTE: must call rtg directly (not via `conda run`) - conda run triggers errors
# the Java path for this environment. See README troubleshooting section.
build_sdf() {
    if [[ -d ./refs/GRCh38_full.sdf ]]; then
        echo "SDF template already exists — skipping."
        return
    fi
    echo "Building vcfeval SDF template (this can take a while)..."
    HAPPY_ENV_BIN=$(dirname "$(find ~/.conda/envs/happy_eval -maxdepth 2 -name "rtg" -type f 2>/dev/null | head -1)")
    "${HAPPY_ENV_BIN}/rtg" format -o ./refs/GRCh38_full.sdf ./refs/GRCh38_full.fa
}

build_sdf

echo "Reference genome files saved to ./refs directory."

# fetch GIAB truth files
echo "Saving GIAB truth VCF, gVCF, and high-confidence BED..."
BASE_URL="https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release/NA12878_HG001/NISTv4.2.1/GRCh38"

(
    cd ./giab_truth/HG001

    if [[ ! -f HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz ]]; then
        curl -L -O "${BASE_URL}/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"
    fi

    if [[ ! -f HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz.tbi ]]; then
        curl -L -O "${BASE_URL}/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz.tbi"
    fi

    if [[ ! -f HG001_GRCh38_1_22_v4.2.1_benchmark.bed ]]; then
        curl -L -O "${BASE_URL}/HG001_GRCh38_1_22_v4.2.1_benchmark.bed"
    fi
)

echo "GIAB files saved to ./giab_truth/HG001 directory."

# --- DeepVariant training config artifacts ---
# These are sourced directly from the DeepVariant GitHub repo, since they aren't
# bundled in the Docker/Singularity image itself. Needed for the `train` binary
# (fine-tuning step) — see README's training section for context.

DV_CONFIG_URL="https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/deepvariant/dv_config.py"
DV_PROTO_URL="https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/deepvariant/protos/deepvariant.proto"
SHUFFLE_URL="https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/tools/shuffle_tfrecords_beam.py"
WGS_CKPT_BASE_URL="https://storage.googleapis.com/deepvariant/models/DeepVariant/1.10.0/checkpoints/wgs/deepvariant.wgs.ckpt"
WGS_CKPT_IDX_URL="${WGS_CKPT_BASE_URL}.index"
WGS_CKPT_DATA_URL="${WGS_CKPT_BASE_URL}.data-00000-of-00001"
EXAMPLE_INFO_URL="https://storage.googleapis.com/download/storage/v1/b/deepvariant/o/models%2FDeepVariant%2F1.10.0%2Fcheckpoints%2Fwgs%2Fmodel.example_info.json?generation=1770670458828807&alt=media"


if [[ ! -f training_config/dv_config.py ]]; then
    curl -L -o training_config/dv_config.py "$DV_CONFIG_URL"
else
    echo "dv_config.py already present — skipping."
fi

if [[ ! -f training_config/deepvariant.proto ]]; then
    curl -L -o training_config/deepvariant.proto "$DV_PROTO_URL"
else
    echo "deepvariant.proto already present — skipping."
fi

cat > src/example_info_template.json << 'EOF'
{
  "version": "1.10.0",
  "shape": [100, 221, 7],
  "channels": [1, 2, 3, 4, 5, 6, 19]
}
EOF

if [[ ! -f src/shuffle_tfrecords_beam.py ]]; then
    curl -L -o src/shuffle_tfrecords_beam.py "$SHUFFLE_URL"
else
    echo "shuffle_tf_records_beam.py already present — skipping."
fi

if [[ ! -f training_config/wgs_calling_regions.hg38.bed ]]; then
    curl -L -o training_config/wgs_calling_regions.hg38.interval_list \
    "https://storage.googleapis.com/gcp-public-data--broad-references/hg38/v0/wgs_calling_regions.hg38.interval_list"
    grep -v "^@" training_config/wgs_calling_regions.hg38.interval_list | \
    awk -F'\t' 'BEGIN{OFS="\t"} {print $1, $2-1, $3}' > training_config/wgs_calling_regions.hg38.bed
else 
    echo "wgs_calling_regions.hg38.bed already present - skipping."
fi

echo "Training config artifacts ready in ./training_config/"

if [[ ! -f checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.index ]]; then
    curl --fail --location --retry 3 -o checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.index.tmp "$WGS_CKPT_IDX_URL"
    mv checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.index.tmp checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.index
fi

if [[ ! -f checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.data-00000-of-00001 ]]; then
    curl --fail --location --retry 3 -o checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.data-00000-of-00001.tmp "$WGS_CKPT_DATA_URL"
    mv checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.data-00000-of-00001.tmp checkpoints/wgs_pretrained/deepvariant.wgs.ckpt.data-00000-of-00001
fi

if [[ ! -f checkpoints/wgs_pretrained/model.example_info.json ]]; then
    curl --fail --location --retry 3 -o checkpoints/wgs_pretrained/model.example_info.json.tmp "$EXAMPLE_INFO_URL"
    mv checkpoints/wgs_pretrained/model.example_info.json.tmp checkpoints/wgs_pretrained/model.example_info.json
else
    echo "model.example_info.json already present - skipping."
fi

echo "Pretrained model (WGS) checkpoints loaded."

echo "Setup complete!"
