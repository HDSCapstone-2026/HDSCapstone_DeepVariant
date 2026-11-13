#!/usr/bin/env bash
set -euo pipefail

# Install the host controller/runtime and fetch the public stage-35 input
# assets. All large files stay outside the Git checkout under PRIVATE_ROOT.
# NGC_API_KEY is needed if the NGC images are not already pullable.

REPO="${REPO:-$HOME/workspace/HDSCapstone_DeepVariant}"
PRIVATE_ROOT="${PRIVATE_ROOT:-$HOME/workspace/dvfed-stage35}"
MODE="${1:-all}"
if [[ "$MODE" != all && "$MODE" != software-only ]]; then
  echo "usage: $0 [all|software-only]" >&2
  exit 2
fi
REPO="$(cd "$REPO" && pwd -P)"
mkdir -p "$PRIVATE_ROOT"
PRIVATE_ROOT="$(cd "$PRIVATE_ROOT" && pwd -P)"
chmod 700 "$PRIVATE_ROOT"
BOOTSTRAP="$PRIVATE_ROOT/bootstrap"
RUNTIME="$PRIVATE_ROOT/runtime"
IMAGES="$RUNTIME/images"
mkdir -p "$BOOTSTRAP" "$RUNTIME/bin" "$IMAGES"

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing required command: $1" >&2; exit 1; }; }
need docker
need python3
need curl
need tar
need awk
need cut
need sha256sum
need sort
need seq
VENV_PROBE="$PRIVATE_ROOT/.venv_probe"
if ! python3 -m venv "$VENV_PROBE" >/dev/null 2>&1; then
  rm -rf "$VENV_PROBE"
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    PYTHON_MINOR="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    sudo apt-get install -y python3-venv "python${PYTHON_MINOR}-venv"
  else
    echo "python3-venv is required; install it before continuing." >&2
    exit 1
  fi
fi
rm -rf "$VENV_PROBE"
if ! command -v wget >/dev/null 2>&1 || ! command -v openssl >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y wget openssl ca-certificates
  else
    echo "wget and openssl are required; install them first." >&2
    exit 1
  fi
fi
docker info >/dev/null
if ! command -v java >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y openjdk-17-jre-headless curl wget ca-certificates openssl
  else
    echo "Java 17 is required for Nextflow; install openjdk-17-jre-headless first." >&2
    exit 1
  fi
fi
java -version

CONTROLLER="$RUNTIME/controller"
if [[ ! -x "$CONTROLLER/bin/python" ]]; then
  python3 -m venv "$CONTROLLER"
fi
"$CONTROLLER/bin/python" -m pip install --upgrade pip
"$CONTROLLER/bin/python" -m pip install \
  'numpy>=1.24,<2' 'PyYAML>=6,<7' 'flwr==1.22.0'
"$CONTROLLER/bin/python" -m pip install --no-deps -e "$REPO/workflows/deepvariant_federated/flower_app"

if [[ ! -x "$RUNTIME/bin/nextflow" ]]; then
  (cd "$RUNTIME/bin" && curl -fsSL https://get.nextflow.io | bash)
fi
"$RUNTIME/bin/nextflow" -version

# Keep the evaluation controller on Python 3. Bioconda's pinned hap.py 0.3.14
# build is Python 2.7 only, so install it in a separate legacy environment.
if [[ ! -x "$RUNTIME/bin/micromamba" ]]; then
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$RUNTIME/bin" --strip-components=1 bin/micromamba
fi
HAPPY="$RUNTIME/happy_eval"
if [[ ! -x "$HAPPY/bin/python" ]]; then
  rm -rf "$HAPPY"
  "$RUNTIME/bin/micromamba" create -y -p "$HAPPY" -c conda-forge -c bioconda \
    python=3.10 'numpy<2' pyyaml matplotlib
fi
HAPPY_HAP="$RUNTIME/happy_hap"
if [[ ! -x "$HAPPY_HAP/bin/hap.py" || ! -x "$HAPPY_HAP/bin/rtg" ]]; then
  rm -rf "$HAPPY_HAP"
  "$RUNTIME/bin/micromamba" create -y -p "$HAPPY_HAP" -c conda-forge -c bioconda \
    python=2.7 hap.py=0.3.14 rtg-tools
fi
cat > "$RUNTIME/bin/hap.py" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ "\$#" -eq 1 && "\$1" == "--version" ]]; then
  printf 'Hap.py 0.3.14 (pinned environment package)\\n'
  exit 0
fi
export PATH="$HAPPY_HAP/bin:\$PATH"
exec "$HAPPY_HAP/bin/python" "$HAPPY_HAP/bin/hap.py" "\$@"
EOF
chmod 755 "$RUNTIME/bin/hap.py"
RTG_CFG="$(find "$HAPPY_HAP" -name rtg.cfg -type f -print -quit 2>/dev/null || true)"
if [[ -n "$RTG_CFG" ]] && ! grep -q '^RTG_MEM=' "$RTG_CFG"; then
  printf '\nRTG_MEM=12G\n' >> "$RTG_CFG"
fi

cp "$REPO/workflows/deepvariant_federated/brev/singularity_docker_wrapper.py" "$RUNTIME/bin/singularity_wrapper"
chmod 755 "$RUNTIME/bin/singularity_wrapper"

pull_and_save() {
  local tag="$1" archive="$2"
  if [[ ! -s "$archive" ]]; then
    docker pull "$tag"
    docker save --output "$archive" "$tag"
  fi
  [[ -s "$archive" ]] || { echo "Docker archive missing after save: $archive" >&2; exit 1; }
}

if [[ "$MODE" == software-only ]]; then
  echo "Host software installed. Re-run without software-only to fetch images and genomics assets."
  exit 0
fi

if [[ -n "${NGC_API_KEY:-}" ]]; then
  printf '%s' "$NGC_API_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin
fi

pull_and_save 'quay.io/biocontainers/samtools:1.22.1--h96c455f_0' "$IMAGES/samtools_1.22.1.tar"
pull_and_save 'quay.io/biocontainers/bcftools:1.24--h118bc1c_2' "$IMAGES/bcftools_1.24.tar"
pull_and_save 'quay.io/biocontainers/bedtools:2.31.1--h13024bc_3' "$IMAGES/bedtools_2.31.1.tar"
pull_and_save 'google/deepvariant:1.10.0-gpu' "$IMAGES/deepvariant_1.10.0-gpu.tar"
pull_and_save 'nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1' "$IMAGES/pb_train_4.3.2-1.tar"
pull_and_save 'nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1' "$IMAGES/parabricks_4.7.1-1.tar"
pull_and_save 'nvcr.io/nvidia/tensorrt:26.01-py3' "$IMAGES/tensorrt_10.14.tar"
TRTEXEC_PATH="$(docker run --rm --entrypoint bash nvcr.io/nvidia/tensorrt:26.01-py3 \
  -lc 'command -v trtexec || find /usr -type f -name trtexec -print -quit' | head -n 1)"
[[ "$TRTEXEC_PATH" == /* ]] || { echo "Could not locate trtexec inside TensorRT image" >&2; exit 1; }

DV_TF_VERSION="$(docker run --rm --entrypoint python3 google/deepvariant:1.10.0-gpu \
  -c 'import tensorflow as tf; print(tf.__version__)' | tail -n 1)"
[[ "$DV_TF_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "Could not identify TensorFlow version in DeepVariant image: $DV_TF_VERSION" >&2; exit 1;
}
for target in shuffle onnx; do
  tag="dvfed-brev-${target}:stage35-${DV_TF_VERSION}"
  archive="$IMAGES/dv_${target}.tar"
  if [[ ! -s "$archive" ]]; then
    docker build --file "$REPO/workflows/deepvariant_federated/brev/Dockerfile.deepvariant-tools" \
      --build-arg "DV_TF_VERSION=$DV_TF_VERSION" --target "$target" --tag "$tag" "$REPO"
    docker save --output "$archive" "$tag"
  fi
done

mkdir -p "$BOOTSTRAP/reference" "$BOOTSTRAP/labels" "$BOOTSTRAP/wes_pretrained" \
  "$RUNTIME/deepvariant/r1.10" "$RUNTIME/bin"
WRAPPER="$RUNTIME/bin/singularity_wrapper"
make_host_tool() {
  local name="$1" archive="$2" command="$3"
  cat > "$RUNTIME/bin/$name" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$WRAPPER" exec --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" --bind "$REPO:$REPO" \\
  "$archive" "$command" "\$@"
EOF
  chmod 755 "$RUNTIME/bin/$name"
}
make_host_tool samtools "$IMAGES/samtools_1.22.1.tar" samtools
make_host_tool bcftools "$IMAGES/bcftools_1.24.tar" bcftools
cat > "$RUNTIME/bin/trtexec" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$WRAPPER" exec --nv --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" --bind "$REPO:$REPO" \\
  "$IMAGES/tensorrt_10.14.tar" "$TRTEXEC_PATH" "\$@"
EOF
chmod 755 "$RUNTIME/bin/trtexec"
make_python_tool() {
  local name="$1" archive="$2"
  mkdir -p "$RUNTIME/$name/bin"
  cat > "$RUNTIME/$name/bin/python" <<EOF
#!/usr/bin/env bash
set -euo pipefail
exec "$WRAPPER" exec --bind "$PRIVATE_ROOT:$PRIVATE_ROOT" --bind "$REPO:$REPO" \\
  "$archive" python3 "\$@"
EOF
  chmod 755 "$RUNTIME/$name/bin/python"
}
make_python_tool dv_shuffle "$IMAGES/dv_shuffle.tar"
make_python_tool dv_onnx "$IMAGES/dv_onnx.tar"

# Pull the same GRCh38 references and interval files used by the centralized
# wes_cohort profile. Keep the choice explicitly marked as an assumption.
REF="$BOOTSTRAP/reference/GRCh38_full.fa"
if [[ ! -s "$REF" ]]; then
  curl -fL --retry 3 -C - -o "$REF" \
    https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome/GRCh38_full_analysis_set_plus_decoy_hla.fa
fi
"$RUNTIME/bin/samtools" faidx "$REF"
PB_REF="$BOOTSTRAP/reference/GRCh38_pb.fa"
if [[ ! -s "$PB_REF" ]]; then
  awk '/^>/{sub(/[[:space:]].*/, "")} {print}' "$REF" > "$PB_REF"
fi
"$RUNTIME/bin/samtools" faidx "$PB_REF"

TARGET="$BOOTSTRAP/agilent.targets.grch38.bed"
EXOME="$BOOTSTRAP/1kg_exome_targets.grch38.bed"
if [[ ! -s "$TARGET" ]]; then
  curl -fL --retry 3 -o "$TARGET" \
    https://storage.googleapis.com/brain-genomics-public/research/sequencing/grch38/bed/agilent.targets.grch38.bed
fi
if [[ ! -s "$EXOME" ]]; then
  RAW="$BOOTSTRAP/1kg_exome_targets.raw.bed"
  curl -fsSL \
    https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/working/20190125_coords_exon_target/output_1000G_Exome.v1.bed \
    | cut -f1-3 | LC_ALL=C sort -k1,1 -k2,2n > "$RAW"
  docker run --rm --user "$(id -u):$(id -g)" -v "$BOOTSTRAP:$BOOTSTRAP" \
    quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 bedtools merge \
    -i "$RAW" > "$EXOME"
  rm -f "$RAW"
fi

DV_CONFIG="$BOOTSTRAP/wes_pretrained/dv_config.py"
if [[ ! -s "$DV_CONFIG" ]]; then
  curl -fL --retry 3 -o "$DV_CONFIG" \
    https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/deepvariant/dv_config.py
fi
printf '%s  %s\n' 6e698344ddf482b2053c0b7e2ac44f7435a6fa5a31bdfea246206dd1e487ebe6 "$DV_CONFIG" | sha256sum -c -
SHUFFLE="$RUNTIME/deepvariant/r1.10/shuffle_tfrecords_beam.py"
if [[ ! -s "$SHUFFLE" ]]; then
  curl -fL --retry 3 -o "$SHUFFLE" \
    https://raw.githubusercontent.com/google/deepvariant/refs/heads/r1.10/tools/shuffle_tfrecords_beam.py
fi

# Download official DeepVariant 1.10 WES checkpoint objects without assuming
# that the temporary Cannon copy is available on this VM.
CHECKPOINT_API='https://storage.googleapis.com/storage/v1/b/deepvariant/o?prefix=models/DeepVariant/1.10.0/checkpoints/wes/'
OBJECTS="$(curl -fsSL "$CHECKPOINT_API" | python3 -c 'import json,sys; print("\n".join(x["name"] for x in json.load(sys.stdin).get("items", [])))')"
[[ -n "$OBJECTS" ]] || { echo "No WES checkpoint objects returned from Cloud Storage" >&2; exit 1; }
while IFS= read -r object; do
  [[ -n "$object" ]] || continue
  target="$BOOTSTRAP/wes_pretrained/$(basename "$object")"
  if [[ ! -s "$target" ]]; then
    curl -fL --retry 3 -o "$target" "https://storage.googleapis.com/deepvariant/$object"
  fi
done <<< "$OBJECTS"
test -s "$BOOTSTRAP/wes_pretrained/deepvariant.wes.ckpt.index"
test -s "$BOOTSTRAP/wes_pretrained/deepvariant.wes.ckpt.data-00000-of-00001"
test -s "$BOOTSTRAP/wes_pretrained/model.example_info.json"

# Match environment_setup_fasrc.sh: 22 public 1KGP phased VCFs plus indexes.
LABEL_DIR="$BOOTSTRAP/1kg_labels"
mkdir -p "$LABEL_DIR"
LABEL_URL='https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL'
LABEL_DOWNLOADS="${DVFED_BREV_LABEL_DOWNLOADS:-4}"
[[ "$LABEL_DOWNLOADS" =~ ^[1-9][0-9]*$ ]] || { echo "DVFED_BREV_LABEL_DOWNLOADS must be a positive integer" >&2; exit 2; }
export LABEL_DIR LABEL_URL
seq 1 22 | xargs -n 1 -P "$LABEL_DOWNLOADS" bash -c '
  set -euo pipefail
  chrom="$1"
  file="ALL.chr${chrom}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz"
  wget -c -P "$LABEL_DIR" "$LABEL_URL/$file"
  wget -c -P "$LABEL_DIR" "$LABEL_URL/$file.tbi"
' _

# RTG's reference template is a directory tree used by hap.py vcfeval.
SDF="$BOOTSTRAP/reference/GRCh38_full.sdf"
if [[ ! -d "$SDF" ]]; then
  "$HAPPY_HAP/bin/rtg" format -o "$SDF" "$REF"
fi

echo "Brev stage-35 runtime and bootstrap assets ready."
echo "Private root: $PRIVATE_ROOT"
echo "Free space remaining:"
df -h "$PRIVATE_ROOT"
echo "Runtime image archive checksums:"
sha256sum "$IMAGES"/*.tar
