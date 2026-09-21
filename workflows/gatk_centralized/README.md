# Centralized GATK baseline

This DSL2 workflow is the rule-based GATK counterpart to
`workflows/deepvariant_centralized`. It streams regional CRAM data from the
1000 Genomes DRAGEN S3 layout, calls each sample with GATK 4 HaplotypeCaller
in gVCF mode, combines and jointly genotypes the cohort, and evaluates the
NA12878 sample using hap.py/vcfeval.

There is no training branch: HaplotypeCaller has no DeepVariant-style
`MakeExamplesTrain` equivalent. Stub mode emits clearly marked synthetic
fixtures and must not be used for biological conclusions.

## Setup and execution

From this directory, run `bash environment_setup.sh` on a site with
Singularity/Apptainer, conda, and network access. The setup is idempotent for
complete files and creates `happy_eval`, the reference sidecars, RTG SDF, and
GIAB assets. Supply a site-approved, version-pinned GATK 4 image via
`GATK_IMAGE`; the script does not guess a GATK image.

For a real Slurm run:

```bash
export REFERENCE=$PWD/refs/GRCh38_full.fa
export REFERENCE_FAI=$REFERENCE.fai
export REFERENCE_DICT=$PWD/refs/GRCh38_full.dict
export TRUTH_VCF=$PWD/giab_truth/HG001/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz
export TRUTH_VCF_TBI=$TRUTH_VCF.tbi
export CONFIDENT_BED=$PWD/giab_truth/HG001/HG001_GRCh38_1_22_v4.2.1_benchmark.bed
export RTG_SDF=$PWD/refs/GRCh38_full.sdf
export GATK_IMAGE=/absolute/path/gatk-4.x.x.sif
sbatch gatk_central_nextflow.sbatch
```

The launcher also accepts `PARTITION`, `ACCOUNT`, `OUTDIR`, `WORKDIR`,
`REFERENCE`, `SAMPLES`, `CRAM_BASE`, and `GATK_IMAGE`. The manifest must have
exactly `sample,region`, unique filename-safe sample IDs, and regions such as
`chr20:1000000-2000000`. Required files are checked for existence and nonzero
size before any task is submitted; the supplied dictionary is never silently
rebuilt.

For graph/orchestration testing, create nonempty placeholder reference/truth
assets and run:

```bash
nextflow run gatk_central_pipeline.nf -profile stub -stub-run \
  --samples src/manifest.csv --reference ref.fa --reference_fai ref.fa.fai \
  --reference_dict ref.dict --truth_vcf truth.vcf.gz --truth_vcf_tbi truth.vcf.gz.tbi \
  --confident_bed truth.bed --rtg_sdf reference.sdf --outdir /tmp/gatk-central-stub
```

The stub run exercises the complete graph through ROC plotting only. It does
not validate CRAM decoding, GATK, hap.py, or biological accuracy.

## Outputs and resources

Results are not overwritten by default and Nextflow work directories are
resumable with `-resume`:

```text
results/<sample>/gatk/<sample>_<region>.g.vcf.gz[.tbi]
results/cohort/cohort.g.vcf.gz[.tbi]
results/cohort/cohort.raw.vcf.gz[.tbi]
results/NA12878/happy/NA12878_gatk_happy_eval.{summary,extended}.csv
results/NA12878/happy/NA12878_gatk_happy_eval.roc.all.csv.gz
results/NA12878/happy/NA12878_gatk_roc.png
results/reports/{trace,report,timeline}-*.{tsv,html}
```

Streaming/indexing use 1 CPU and 4 GB; HaplotypeCaller uses 4 CPUs and 16 GB;
cohort combination/genotyping use 2 CPUs and 16 GB; bedtools uses 1 CPU and
4 GB; hap.py uses 8 CPUs and 32 GB. Adjust these labels in `nextflow.config`
for the target cluster.

`CombineGVCFs` is intentionally isolated behind a `toList()` barrier and sorts
sample inputs deterministically. The evaluated query is the multi-sample
cohort VCF, which must contain NA12878. hap.py receives the intersected,
region-restricted confident BED, never the genome-wide BED.

## Limitations

This baseline omits alignment, duplicate marking, BQSR, VQSR, hard filters,
federated partitioning, and joint genotyping across cohorts. A successful
orchestration/stub test is not a biological validation. Real validation
requires complete reference/truth assets, a working GATK image, remote CRAM
access, and inspection of the hap.py outputs.

## Cannon validation run

The following sequence was successfully executed on Cannon on 20 September
2026 using the `shared` partition and account `sromerobrufau_lab`. It validates
the complete small-region path on six 1000 Genomes samples. The initial 1 kb
test interval produced no non-reference calls and was not suitable for hap.py;
the successful benchmark below uses the 1 Mb interval
`chr20:1000000-2000000`.

### 1. Clone and prepare the repository

```bash
cd /n/home12/hwang1
git clone git@github.com:HDSCapstone-2026/HDSCapstone_DeepVariant.git \
  HDSCapstone_DeepVariant
cd HDSCapstone_DeepVariant
git pull --ff-only origin main
```

### 2. Download project data

The download script stores data under `~/HDSCapstone_data`. It verifies the
remote NA12878 CRAM, downloads the GRCh38 FASTA and GIAB HG001 truth files, and
creates the FASTA index using native samtools or a Singularity fallback.

```bash
chmod +x scripts/download_project_data.sh
./scripts/download_project_data.sh
```

The 1000 Genomes CRAM is not downloaded locally. Regional slices are streamed
from the public DRAGEN S3 bucket by the calling jobs.

### 3. Prepare GATK assets on a compute node

```bash
mkdir -p logs
sbatch \
  --account=sromerobrufau_lab \
  --partition=shared \
  slurm/prepare_gatk_assets.sh
```

The successful asset job produced:

```text
/n/netscratch/sromerobrufau_lab/Lab/hwang1/gatk-baseline/
├── gatk-assets.env
├── containers/gatk-4.6.2.0.sif
├── containers/samtools-1.22.1.sif
└── refs/GRCh38_full.{fa,fa.fai,dict}
```

Load these paths before submitting calling jobs:

```bash
source /n/netscratch/sromerobrufau_lab/Lab/hwang1/gatk-baseline/gatk-assets.env
```

### 4. Configure HTTPS access inside Singularity

```bash
mkdir -p ~/HDSCapstone_data/certs
cp /etc/pki/tls/certs/ca-bundle.crt \
  ~/HDSCapstone_data/certs/ca-bundle.crt

export CERT="$HOME/HDSCapstone_data/certs/ca-bundle.crt"
export SINGULARITYENV_SSL_CERT_FILE="$CERT"
export SINGULARITYENV_CURL_CA_BUNDLE="$CERT"
export SSL_CERT_FILE="$CERT"
export CURL_CA_BUNDLE="$CERT"
```

### 5. Run the six-sample calling array

Use a new output directory for each interval and parameter set. The array runs
`samtools view` on the remote CRAM, indexes each regional BAM, and runs GATK
HaplotypeCaller in gVCF mode.

```bash
export OUT="$HOME/HDSCapstone_data/cohort_chr20_1mb"
export CRAM_BASE="https://1000genomes-dragen-v4-4-7.s3.amazonaws.com/data/individuals/hg38-alt_masked.cnv.graph.hla.methyl_cg.rna-11-r5.0-2"
export REGION="chr20:1000000-2000000"
mkdir -p "$OUT/logs"

sbatch \
  --account=sromerobrufau_lab \
  --partition=shared \
  --array=0-5 \
  --job-name=gatk-cohort-1mb \
  --cpus-per-task=2 \
  --mem=16G \
  --time=04:00:00 \
  --export=ALL \
  --output="$OUT/logs/%A_%a.out" \
  --error="$OUT/logs/%A_%a.err" \
  --wrap='
    set -euo pipefail
    SAMPLES=(HG00096 HG00097 HG00099 HG00100 HG00101 NA12878)
    SAMPLE="${SAMPLES[$SLURM_ARRAY_TASK_ID]}"
    SAMPLE_DIR="$OUT/$SAMPLE"
    mkdir -p "$SAMPLE_DIR"
    CRAM_URL="$CRAM_BASE/$SAMPLE/$SAMPLE.cram"
    BAM="$SAMPLE_DIR/${SAMPLE}_chr20_1mb.bam"
    GVCF="$SAMPLE_DIR/${SAMPLE}_chr20_1mb.g.vcf.gz"

    singularity exec "$SAMTOOLS_CONTAINER" samtools view \
      -b -T "$REFERENCE" -o "$BAM" "$CRAM_URL" "$REGION"
    singularity exec "$SAMTOOLS_CONTAINER" samtools index "$BAM"
    singularity exec "$GATK_CONTAINER" gatk \
      --java-options "-Xmx10g" HaplotypeCaller \
      -R "$REFERENCE" -I "$BAM" -L "$REGION" -ERC GVCF \
      --native-pair-hmm-threads "$SLURM_CPUS_PER_TASK" -O "$GVCF"
    test -s "$GVCF" && test -s "$GVCF.tbi"
  '
```

Confirm six gVCFs and six indexes:

```bash
find "$OUT" -type f \
  \( -name '*.g.vcf.gz' -o -name '*.g.vcf.gz.tbi' \) -ls
```

### 6. Combine and genotype the cohort

Run `CombineGVCFs` on the six indexed gVCFs, followed by `GenotypeGVCFs`:

```bash
BASE="$HOME/HDSCapstone_data/cohort_chr20_1mb"
REGION="chr20:1000000-2000000"

sbatch --account=sromerobrufau_lab --partition=shared \
  --job-name=combine-1mb --cpus-per-task=1 --mem=24G --time=02:00:00 \
  --output="$BASE/combine-%j.out" --error="$BASE/combine-%j.err" \
  --export=ALL \
  --wrap="set -euo pipefail
    singularity exec \"$GATK_CONTAINER\" gatk \
      --java-options '-Xmx18g' CombineGVCFs -R \"$REFERENCE\" -L \"$REGION\" \
      -V \"$BASE/HG00096/HG00096_chr20_1mb.g.vcf.gz\" \
      -V \"$BASE/HG00097/HG00097_chr20_1mb.g.vcf.gz\" \
      -V \"$BASE/HG00099/HG00099_chr20_1mb.g.vcf.gz\" \
      -V \"$BASE/HG00100/HG00100_chr20_1mb.g.vcf.gz\" \
      -V \"$BASE/HG00101/HG00101_chr20_1mb.g.vcf.gz\" \
      -V \"$BASE/NA12878/NA12878_chr20_1mb.g.vcf.gz\" \
      -O \"$BASE/cohort.g.vcf.gz\""

sbatch --account=sromerobrufau_lab --partition=shared \
  --job-name=genotype-1mb --cpus-per-task=1 --mem=24G --time=02:00:00 \
  --output="$BASE/genotype-%j.out" --error="$BASE/genotype-%j.err" \
  --export=ALL \
  --wrap="set -euo pipefail
    singularity exec \"$GATK_CONTAINER\" gatk \
      --java-options '-Xmx18g' GenotypeGVCFs \
      -R \"$REFERENCE\" -L \"$REGION\" \
      -V \"$BASE/cohort.g.vcf.gz\" -O \"$BASE/cohort.raw.vcf.gz\""
```

Verify the final VCF and sample columns:

```bash
ls -lh "$BASE"/cohort.raw.vcf.gz*
zgrep '^#CHROM' "$BASE/cohort.raw.vcf.gz" | tr '\t' '\n' | tail -6
```

### 7. Extract NA12878 for benchmarking

```bash
sbatch --account=sromerobrufau_lab --partition=shared \
  --job-name=select-na12878-1mb --cpus-per-task=1 --mem=8G --time=00:30:00 \
  --output="$BASE/select-%j.out" --error="$BASE/select-%j.err" \
  --export=ALL \
  --wrap="set -euo pipefail
    singularity exec \"$GATK_CONTAINER\" gatk SelectVariants \
      -R \"$REFERENCE\" -V \"$BASE/cohort.raw.vcf.gz\" \
      -sn NA12878 -O \"$BASE/NA12878.raw.vcf.gz\""
```

### 8. Run hap.py/vcfeval

Create an interval-restricted confident BED, then run hap.py in the existing
`happy_eval` environment. The environment installation initially exceeded the
memory request; allocating 48 GB for the benchmark completed successfully.

```bash
TRUTH="$HOME/HDSCapstone_data/giab_truth/HG001/HG001_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"
CONFIDENT="$HOME/HDSCapstone_data/giab_truth/HG001/HG001_GRCh38_1_22_v4.2.1_benchmark.bed"
REGION_BED="$BASE/chr20_1mb_confident.bed"
SDF="$HOME/HDSCapstone_data/refs/GRCh38_full.sdf"

awk 'BEGIN {OFS="\t"} $1=="chr20" && $3>999999 && $2<2000000 {
  start=($2>999999 ? $2 : 999999)
  end=($3<2000000 ? $3 : 2000000)
  if (start < end) print $1,start,end
}' "$CONFIDENT" > "$REGION_BED"

sbatch --account=sromerobrufau_lab --partition=shared \
  --job-name=hap-eval-1mb --cpus-per-task=8 --mem=48G --time=03:00:00 \
  --output="$BASE/happy-1mb-%j.out" --error="$BASE/happy-1mb-%j.err" \
  --export=ALL \
  --wrap="set -euo pipefail
    module load Miniforge3/25.3.1-fasrc02
    source \"\$(conda info --base)/etc/profile.d/conda.sh\"
    conda activate happy_eval
    export HGREF=\"$REFERENCE\"
    [[ -d \"$SDF\" ]] || rtg format -o \"$SDF\" \"$REFERENCE\"
    hap.py \"$TRUTH\" \"$BASE/NA12878.raw.vcf.gz\" \
      -f \"$REGION_BED\" -r \"$REFERENCE\" \
      --engine-vcfeval-template \"$SDF\" \
      -o \"$BASE/NA12878_gatk_happy_eval_1mb\" \
      --engine=vcfeval --threads 8"
```

### 9. Generate the precision-recall graph

The final plot is generated from `roc.all.csv.gz` after sorting ROC points by
recall. The summary CSV is authoritative for reported precision, recall, and
F1 values.

```bash
ROC="$BASE/NA12878_gatk_happy_eval_1mb.roc.all.csv.gz"
PNG="$BASE/NA12878_gatk_roc_1mb_raw.png"
```

The final Cannon run produced the expected hap.py summary, extended metrics,
ROC tables, metrics JSON, and annotated VCF with exit code `0:0`.

## Final result

The final GATK HaplotypeCaller precision-recall result for the NA12878 1 Mb
chr20 benchmark is shown below. Copy the generated PNG into
`workflows/gatk_centralized/test_results/` using the filename below to render
it in this README:

```text
test_results/NA12878_gatk_roc_1mb_raw.png
```

![GATK HaplotypeCaller precision-recall](test_results/NA12878_gatk_roc_1mb_raw.png)
