#!/bin/bash
set -euo pipefail

# ---- prerequisites for the new Slurm HPC (skipped if already installed) ----
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)          # deepvariant_centralized folder (repo clone)
BIG=/research/rgs01/home/clusterHome/amanjon/dv_capstone    # Nextflow, Miniforge, caches
LUSTRE=/lustre_scratch/user_scratch/amanjon/dv              # Nextflow work dir only (big, purgeable)
MF=$BIG/miniforge3
mkdir -p $BIG/bin $BIG/cache/apptainer $BIG/cache/apptainer_tmp $BIG/cache/nxf_tmp $BIG/cache/conda_pkgs $LUSTRE

# Nextflow (system Java 17 is fine)
if [ ! -x $BIG/bin/nextflow ]; then
    (cd $BIG/bin && curl -s https://get.nextflow.io | bash && chmod +x nextflow)
fi
# Miniforge (cluster conda modules are too old)
if [ ! -x "$MF/bin/conda" ]; then
    (cd $BIG && curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
        && bash Miniforge3-Linux-x86_64.sh -b -p "$MF")
fi

# Java 17 for Nextflow (compute nodes only have Java 8 in /usr/bin)
if [ ! -x "$MF/envs/java17/bin/java" ]; then
    "$MF/bin/conda" create -y -n java17 -c conda-forge openjdk=17
fi
JH=$(dirname "$(dirname "$(readlink -f $MF/envs/java17/bin/java)")")
export NXF_JAVA_HOME=$JH JAVA_HOME=$JH
grep -q NXF_JAVA_HOME ~/.bashrc || echo "export NXF_JAVA_HOME=$JH JAVA_HOME=$JH" >> ~/.bashrc


if ! grep -q '# >>> dv_wes >>>' ~/.bashrc; then
    cat >> ~/.bashrc <<EOB
# >>> dv_wes >>>
export DV_SCRATCH=$HERE
export DV_WORK=$LUSTRE
export DV_CONDA_SH=$MF/etc/profile.d/conda.sh
export PATH=$BIG/bin:$MF/bin:\$PATH
export NXF_HOME=$BIG/.nextflow
export APPTAINER_CACHEDIR=$BIG/cache/apptainer SINGULARITY_CACHEDIR=$BIG/cache/apptainer
export APPTAINER_TMPDIR=$BIG/cache/apptainer_tmp
export NXF_TEMP=$BIG/cache/nxf_tmp
# <<< dv_wes <<<
EOB
fi
export DV_SCRATCH=$HERE DV_WORK=$LUSTRE DV_CONDA_SH=$MF/etc/profile.d/conda.sh PATH=$BIG/bin:$MF/bin:$PATH
export NXF_HOME=$BIG/.nextflow NXF_TEMP=$BIG/cache/nxf_tmp
export APPTAINER_CACHEDIR=$BIG/cache/apptainer SINGULARITY_CACHEDIR=$BIG/cache/apptainer APPTAINER_TMPDIR=$BIG/cache/apptainer_tmp

SCRATCH_DIR="$DV_SCRATCH"; CONDA_SH="$DV_CONDA_SH"
source "$CONDA_SH"; ENVS=$(conda info --base)/envs
conda config --add pkgs_dirs $BIG/cache/conda_pkgs
cd "$SCRATCH_DIR"

$JH/bin/java -version 2>&1 | head -1; nextflow -version | grep version; apptainer --version
# ---------------------------------------------------------------------------

mkdir -p $SCRATCH_DIR/refs $SCRATCH_DIR/containers $SCRATCH_DIR/certs $SCRATCH_DIR/bin $SCRATCH_DIR/src/wes $SCRATCH_DIR/training_config $SCRATCH_DIR/giab_truth $SCRATCH_DIR/checkpoints/wgs_pretrained $SCRATCH_DIR/checkpoints/wes_pretrained

# Pull containers
pull() { [[ -f ./containers/$1 ]] && echo "$1 present - skipping." || singularity pull ./containers/$1 $2; }

echo "Pulling Docker containers..."

pull samtools_latest.sif       docker://quay.io/biocontainers/samtools:1.22.1--h96c455f_0
pull deepvariant_latest-gpu.sif docker://google/deepvariant:1.10.0-gpu
pull bedtools_v2.31.1.sif      docker://quay.io/biocontainers/bedtools:2.31.1--h13024bc_3
pull bcftools.sif              docker://quay.io/biocontainers/bcftools:1.24--h118bc1c_2
pull parabricks_4.7.1-1.sif    docker://nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1
pull pb_train_4.3.2-1.sif      docker://nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1
pull tensorrt_10.14.sif        docker://nvcr.io/nvidia/tensorrt:26.01-py3     # must report TensorRT 10.14.x (BuildPbEngine checks)
pull glnexus_v1.4.3.sif        docker://ghcr.io/dnanexus-rnd/glnexus:v1.4.3

# tf2onnx env; pin tensorflow to the version inside the DV container so the SavedModel loads cleanly
if ! conda info --envs | grep -q dv_onnx; then
    DV_TF=$(singularity exec ./containers/deepvariant_latest-gpu.sif python3 -c "import tensorflow as tf; print(tf.__version__)")
    mamba create -y -n dv_onnx python=3.10
    conda activate dv_onnx
    pip install "tensorflow-cpu==${DV_TF}" "tf2onnx==1.16.1" "onnx==1.16.2"   # newer onnx needs ml_dtypes>=0.5, which TF pins lower
    conda deactivate
fi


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

RTG_CFG=$(find $ENVS/happy_eval -name "rtg.cfg" 2>/dev/null | head -1)
    if [[ -n "$RTG_CFG" ]] && ! grep -q "^RTG_MEM=" "$RTG_CFG"; then
        echo "RTG_MEM=20G" >> "$RTG_CFG"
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

if [[ ! -f ./refs/GRCh38_pb.fa ]]; then
    sed 's/^\(>[^[:space:]]*\).*/\1/' ./refs/GRCh38_full.fa > ./refs/GRCh38_pb.fa     # Parabricks rejects ">chr1  AC:... LN:..."
    singularity exec ./containers/samtools_latest.sif samtools faidx ./refs/GRCh38_pb.fa
fi

# NOTE: must call rtg directly (not via `conda run`) - conda run triggers errors
# the Java path for this environment. See README troubleshooting section.
build_sdf() {
    if [[ -d ./refs/GRCh38_full.sdf ]]; then
        echo "SDF template already exists — skipping."
        return
    fi
    echo "Building vcfeval SDF template (this can take a while)..."
    HAPPY_ENV_BIN=$ENVS/happy_eval/bin
    "${HAPPY_ENV_BIN}/rtg" format -o ./refs/GRCh38_full.sdf ./refs/GRCh38_full.fa
}

build_sdf

echo "Reference genome files saved to ./refs directory."

echo "Fetching GIAB v4.2.1 truth (HG001-HG007)..."
GIAB=https://ftp-trace.ncbi.nlm.nih.gov/ReferenceSamples/giab/release
declare -A GIAB_DIR=(
  [HG001]=NA12878_HG001
  [HG002]=AshkenazimTrio/HG002_NA24385_son
  [HG003]=AshkenazimTrio/HG003_NA24149_father
  [HG004]=AshkenazimTrio/HG004_NA24143_mother
  [HG005]=ChineseTrio/HG005_NA24631_son
  [HG006]=ChineseTrio/HG006_NA24694_father
  [HG007]=ChineseTrio/HG007_NA24695_mother
)
for s in "${!GIAB_DIR[@]}"; do
    mkdir -p ./giab_truth/$s
    for suf in .vcf.gz .vcf.gz.tbi .bed _noinconsistent.bed; do
        f=./giab_truth/$s/${s}_GRCh38_1_22_v4.2.1_benchmark${suf}
        [[ -s $f ]] || curl -fsSL -o $f "$GIAB/${GIAB_DIR[$s]}/NISTv4.2.1/GRCh38/$(basename $f)" || rm -f $f   # not every sample has every BED
    done
    ls ./giab_truth/$s/*.vcf.gz >/dev/null 2>&1 || echo "WARNING: no truth VCF for $s" >&2
done

#  WES: Agilent capture targets (GIAB samples)
[[ -f training_config/agilent.targets.grch38.bed ]] || curl -fsSL -o training_config/agilent.targets.grch38.bed \
  https://storage.googleapis.com/brain-genomics-public/research/sequencing/grch38/bed/agilent.targets.grch38.bed

# WES: 1000 Genomes exome targets (1000G samples), lifted to GRCh38; keep 3 columns, sort, merge
if [[ ! -f training_config/1kg_exome_targets.grch38.bed ]]; then
    curl -fsSL https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/working/20190125_coords_exon_target/output_1000G_Exome.v1.bed \
      | cut -f1-3 | sort -k1,1 -k2,2n \
      | singularity exec ./containers/bedtools_v2.31.1.sif bedtools merge > training_config/1kg_exome_targets.grch38.bed
fi

# sample -> exome CRAM URL (Part E)
if [[ ! -s src/wes/1kg_exome_crams.tsv ]]; then
    curl -fsSL https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/1000genomes.exome.GRCh38DH.alignment.index \
      | grep -v '^#' | cut -f1 | grep '\.cram$' | awk '
        { u=$1; sub(/^ftp:\/+/, "https://", u)
          if (u ~ /^data\//) u = "data_collections/1000_genomes_project/" u
          if (u !~ /^https?:/) u = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/" u
          n = split(u, a, "/"); split(a[n], b, "."); print b[1] "\t" u }' > src/wes/1kg_exome_crams.tsv
fi

# 1000G label VCFs (Part G), ~1 GB per large chromosome; wget -c resumes/skips finished files
KG_LABELS=$SCRATCH_DIR/1kg_labels      # must match kg_label_base
R=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL
mkdir -p $KG_LABELS
for c in $(seq 1 22); do
    f=ALL.chr$c.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz
    ( wget -q -c -P $KG_LABELS $R/$f && wget -q -c -P $KG_LABELS $R/$f.tbi ) &
done; wait
echo "label VCFs: $(ls $KG_LABELS/*.vcf.gz 2>/dev/null | wc -l)/22"
for f in $KG_LABELS/*.vcf.gz; do gzip -t $f || echo "BAD $f (delete it and rerun)"; done

# --- DeepVariant training config artifacts ---
# These are sourced directly from the DeepVariant GitHub repo, since they aren't
# bundled in the Docker/Singularity image itself. Needed for the `train` binary
# (fine-tuning step) — see README's training section for context.

DV_CONFIG_URL="https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/deepvariant/dv_config.py"
SHUFFLE_URL="https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/tools/shuffle_tfrecords_beam.py"
WGS_CKPT_IDX="https://storage.googleapis.com/download/storage/v1/b/deepvariant/o/models%2FDeepVariant%2F1.10.0%2Fcheckpoints%2Fwgs%2Fdeepvariant.wgs.ckpt.index?generation=1770670458842646&alt=media"
EXAMPLE_INFO="https://storage.googleapis.com/download/storage/v1/b/deepvariant/o/models%2FDeepVariant%2F1.10.0%2Fcheckpoints%2Fwgs%2Fmodel.example_info.json?generation=1770670458828807&alt=media"


if [[ ! -f training_config/dv_config.py ]]; then
    curl -L -o training_config/dv_config.py "$DV_CONFIG_URL"
else
    echo "dv_config.py already present — skipping."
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

fetch_ckpt() {   # $1 = wgs or wes, $2 = destination folder
    local api="https://storage.googleapis.com/storage/v1/b/deepvariant/o?prefix=models/DeepVariant/1.10.0/checkpoints/$1/"
    for n in $(curl -fsSL "$api" | grep -o '"name": *"[^"]*"' | cut -d'"' -f4); do
        [[ -s $2/$(basename $n) ]] || curl -fsSL -o $2/$(basename $n) "https://storage.googleapis.com/deepvariant/$n"
    done
    ls $2/*.index >/dev/null || { echo "ERROR: no checkpoint downloaded for $1" >&2; exit 1; }
}
fetch_ckpt wgs ./checkpoints/wgs_pretrained
fetch_ckpt wes ./checkpoints/wes_pretrained

echo "Pretrained WGS and WES checkpoints ready."

echo "Setup complete!"
