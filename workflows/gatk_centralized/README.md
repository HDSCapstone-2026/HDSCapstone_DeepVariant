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
