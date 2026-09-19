# GATK Centralized Baseline - Implementation Specification

## Objective

Implement a GATK-based centralized variant-calling workflow that mirrors
`workflows/deepvariant_centralized` as closely as the caller allows.

The workflow must:

1. Stream regional CRAM data from the 1000 Genomes DRAGEN S3 bucket.
2. Convert each requested sample/region to a local BAM and index it.
3. Run GATK `HaplotypeCaller` in gVCF mode for each sample/region.
4. Genotype the cohort with `CombineGVCFs` and `GenotypeGVCFs`.
5. Restrict GIAB confident regions to the called interval.
6. Benchmark the NA12878 result with `hap.py`/`vcfeval`.
7. Generate a precision-recall plot from the hap.py ROC output.
8. Run on Slurm with Singularity/Apptainer and support local/stub testing.

This is a centralized baseline for comparison with the project’s future
federated-learning workflow. Do not add model training: GATK HaplotypeCaller
is a rule-based caller, so DeepVariant’s `MakeExamplesTrain` branch has no GATK
equivalent in this task.

## Repository targets

Implement or update these files:

```text
workflows/gatk_centralized/
├── README.md
├── gatk_central_pipeline.nf
├── gatk_central_nextflow.sbatch
├── environment_setup.sh
├── nextflow.config
└── src/
    ├── manifest.csv
    └── roc_plot.py
```

The existing `gatk_baseline.nf` and `nextflow_test.sbatch` may be retained as
lower-level/local tests, but the new centralized workflow must be the primary
implementation and must use the directory’s naming and execution conventions.
Do not create a second competing workflow under `workflows/gatk`.

## Reference workflow mapping

| DeepVariant process | GATK implementation | Required behavior |
| --- | --- | --- |
| `StreamCRAM` | `StreamCRAM` | Same S3 URL construction and regional `samtools view`; output BAM |
| `IndexBAM` | `IndexBAM` | Same BAM index contract |
| `MakeExamplesTrain` | Omit | GATK has no equivalent training-example stage |
| `DeepVariant` | `HaplotypeCaller` | Produce per-sample regional gVCF and index |
| N/A | `CombineGVCFs` | Combine all sample gVCFs after a channel barrier |
| N/A | `GenotypeGVCFs` | Produce the cohort’s regional VCF and index |
| `RegionBed` | `RegionBed` | Same interval-to-BED conversion |
| `IntersectConfidentBed` | `IntersectConfidentBed` | Same region-limited GIAB BED |
| `HapPyEval` | `HapPyEval` | Benchmark NA12878 cohort/sample output against GIAB truth |
| `ROCplot` | `ROCplot` | Reuse the plotting contract; title must say GATK |

## Input contracts

### Sample manifest

Use a CSV with this exact header:

```csv
sample,region
NA12878,chr20:1000000-2000000
```

Validate that sample IDs are unique and safe for filenames. The current
DeepVariant manifest contains the target six-sample chr20 test cohort and may
be copied as the initial GATK manifest.

### Remote CRAM layout

Construct the CRAM URL as:

```text
${cram_base}/${sample}/${sample}.cram
```

Run:

```bash
samtools view -b -T <reference.fa> -o <sample_region>.bam <cram_url> <region>
```

The reference FASTA and `.fai` must be available to the `samtools` task. Set
the CA bundle environment variables in the same manner as the DeepVariant
workflow so HTTPS/S3 access works inside Singularity.

### Required reference and truth assets

Parameters must support explicit paths for:

- GRCh38 reference FASTA
- FASTA index (`.fa.fai`)
- GATK sequence dictionary (`.dict`)
- GIAB truth VCF and `.tbi`
- GIAB confident-region BED
- RTG vcfeval SDF template
- sample manifest
- CRAM base URL

Fail before task submission when required files are missing or empty. Do not
silently construct a dictionary from a reference with a different build.

## Nextflow design

Use DSL2 and preserve the DeepVariant channel-keying pattern so duplicate
sample/region records are not recomputed or joined incorrectly.

### Processes

#### `StreamCRAM`

- Inputs: `(sample, region)`, reference, reference index.
- Output: `(sample, region, bam)`.
- Filename: `<sample>_<region-with-colon-replaced>.bam`.
- Use `samtools view -b -T` against the remote CRAM URL.
- Exit on an empty output BAM.

#### `IndexBAM`

- Input: `(sample, region, bam)`.
- Run `samtools index`.
- Output: `(sample, region, bam, bam.bai)`.

#### `HaplotypeCaller`

- Input: `(sample, region, bam, bai)`, reference, reference index, dictionary.
- Use a version-pinned GATK 4 Singularity image.
- Run `gatk HaplotypeCaller` with:

```text
-R reference.fa
-I sample_region.bam
-L region
-ERC GVCF
-O sample_region.g.vcf.gz
```

- Use `--native-pair-hmm-threads ${task.cpus}`.
- Write and publish the `.g.vcf.gz` and `.g.vcf.gz.tbi`.
- Preserve the sample and region in the output tuple.
- Verify both output files are nonempty.

#### `CombineGVCFs`

- Collect all `HaplotypeCaller` outputs for one interval using an explicit
  `toList()` barrier.
- Sort inputs deterministically by sample ID.
- Stage every gVCF and every index into the task directory.
- Run `gatk CombineGVCFs` with the same reference and interval.
- Produce `cohort.g.vcf.gz` and `cohort.g.vcf.gz.tbi`.

For the first implementation, use `CombineGVCFs` because it is easy to validate
on the small test cohort. Keep the process isolated so it can later be replaced
with GenomicsDBImport without changing the upstream channel contract.

#### `GenotypeGVCFs`

- Consume the combined cohort gVCF and index.
- Run `gatk GenotypeGVCFs` with the same reference and interval.
- Produce `cohort.raw.vcf.gz` and `cohort.raw.vcf.gz.tbi`.
- Do not apply VQSR or hard filters in this baseline.
- Verify that the final VCF contains the expected sample columns.

#### `RegionBed` and `IntersectConfidentBed`

Copy the DeepVariant behavior. Convert `chr:start-end` into a BED interval,
then intersect that interval with the genome-wide GIAB confident BED. The
region-restricted BED, not the raw genome-wide BED, must be passed to hap.py.

#### `HapPyEval`

Evaluate only the NA12878 result for the initial baseline. The expected query
is the genotyped cohort VCF, provided that the NA12878 sample is present. If a
per-sample GATK VCF is used instead, make that choice explicit in the README
and keep the output naming consistent.

Run hap.py with:

```text
hap.py <truth.vcf> <query.vcf.gz> \
  -f <region_confident.bed> \
  -r <reference.fa> \
  --engine-vcfeval-template <reference.sdf> \
  -o <sample>_gatk_happy_eval \
  --engine=vcfeval \
  --threads ${task.cpus}
```

Activate the existing `happy_eval` conda environment directly inside the task;
do not use `conda run` because of the documented Java/RTG issue.

#### `ROCplot`

Reuse `src/roc_plot.py`, changing only caller-specific labels as needed. Input
the `*.roc.all.csv.gz` generated by hap.py and publish:

```text
results/NA12878/happy/NA12878_gatk_roc.png
```

## Channel graph

The workflow graph must be equivalent to:

```text
samples.csv
    └─> StreamCRAM ─> IndexBAM ─> HaplotypeCaller ─> CombineGVCFs ─> GenotypeGVCFs
                                                           │                 │
samples.csv ─> RegionBed ─> IntersectConfidentBed ─────────┘                 │
                                                                             └─> HapPyEval ─> ROCplot
```

Use a stable key `${sample}_${region}` when joining regional BAM outputs to
manifest rows and when joining evaluation BED files to caller outputs.

## Outputs

Publish to:

```text
results/<sample>/gatk/
├── <sample>_<region>.g.vcf.gz
└── <sample>_<region>.g.vcf.gz.tbi

results/cohort/
├── cohort.g.vcf.gz
├── cohort.g.vcf.gz.tbi
├── cohort.raw.vcf.gz
└── cohort.raw.vcf.gz.tbi

results/NA12878/happy/
├── NA12878_gatk_happy_eval.summary.csv
├── NA12878_gatk_happy_eval.extended.csv
├── NA12878_gatk_happy_eval.roc.all.csv.gz
└── NA12878_gatk_roc.png
```

Do not overwrite existing results by default. Keep Nextflow work directories
and reports resumable with `-resume`.

## Configuration and Slurm

`nextflow.config` must provide:

- `local` profile for a workstation with tools on `PATH`.
- `slurm` profile using Singularity/Apptainer and a versioned GATK image.
- `stub` profile for graph-only tests without biological tools.
- Separate resources for streaming/indexing, HaplotypeCaller, cohort
  genotyping, bedtools, and hap.py.
- Trace, report, and timeline outputs under the run’s results directory.

The Slurm launcher must:

- Be runnable from the workflow directory or use an explicit script directory.
- Load the site JDK/Nextflow environment.
- Accept environment variables for partition, account, output directory,
  work directory, reference, manifest, interval, and GATK image.
- Avoid hard-coded user-specific absolute paths.
- Preserve `SINGULARITYENV_SSL_CERT_FILE` and
  `SINGULARITYENV_CURL_CA_BUNDLE` for remote CRAM access.

The setup script must install or verify Nextflow, pull pinned samtools/GATK/
bedtools images, create or verify `happy_eval`, download/index the reference,
build the RTG SDF, and download the GIAB truth assets. Downloads must be
idempotent and must not replace complete existing files.

## Validation and tests

Add or update tests for:

1. Manifest parsing, duplicate sample rejection, and invalid region rejection.
2. Remote CRAM URL and output filename construction.
3. GATK command construction, including `-ERC GVCF`, interval, dictionary,
   and native PairHMM thread arguments.
4. Correct staging of gVCF indexes into CombineGVCFs.
5. Deterministic sample ordering in cohort combination.
6. Stub execution of one and multiple samples.
7. Failure when required reference sidecars or truth assets are missing.
8. Final VCF sample-column validation.
9. Region-restricted confident BED usage in hap.py.
10. ROC plot creation from a synthetic hap.py ROC file.

Stub outputs must be clearly marked as invalid biological fixtures and must
never be presented as variant calls.

Recommended commands:

```bash
python3 -m unittest discover -s tests -v
bash -n workflows/gatk_centralized/gatk_central_nextflow.sbatch
bash -n workflows/gatk_centralized/environment_setup.sh
nextflow run workflows/gatk_centralized/gatk_central_pipeline.nf \
  -profile stub -stub-run \
  --samples workflows/gatk_centralized/src/manifest.csv \
  --reference /path/to/GRCh38_full.fa \
  --reference_fai /path/to/GRCh38_full.fa.fai \
  --reference_dict /path/to/GRCh38_full.dict \
  --truth_vcf /path/to/truth.vcf.gz \
  --truth_vcf_tbi /path/to/truth.vcf.gz.tbi \
  --confident_bed /path/to/truth.bed \
  --rtg_sdf /path/to/GRCh38_full.sdf \
  --outdir /tmp/gatk-central-stub
```

## Acceptance criteria

The implementation is complete when:

- A clean stub run completes the full graph through ROC plotting.
- A real small NA12878 interval run completes on Slurm.
- Every requested sample produces a valid indexed gVCF.
- Cohort genotyping produces a valid indexed multi-sample VCF.
- hap.py produces summary, extended, and ROC outputs using the intersected
  confident BED.
- The ROC PNG is published and labeled GATK.
- A failed process causes a nonzero Nextflow exit status.
- `-resume` reuses completed tasks without corrupting published results.
- README documentation includes setup, submission, outputs, resource settings,
  limitations, and the distinction between orchestration tests and biological
  validation.

## Explicit non-goals

- DeepVariant model training or fine-tuning.
- Federated silo partitioning.
- Joint genotyping across multiple independent cohorts.
- VQSR, hard filtering, BQSR, duplicate marking, or alignment.
- Replacing the existing DeepVariant baseline.
- Claiming biological accuracy from stub or mock-GATK tests.
