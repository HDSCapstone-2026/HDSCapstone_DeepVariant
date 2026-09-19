# Centralized DeepVariant Baseline Pipeline
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

## Overview
A Nextflow pipeline that streams CRAM data directly from the [1000 Genomes DRAGEN v4.4.7 S3 bucket](s3://1000genomes-dragen-v4-4-7) (no full-file download required), calls variants with DeepVariant (GPU-accelerated), and validates accuracy against GIAB truth sets using hap.py/vcfeval. Built for FASRC HPC, using Singularity for containerized tools and conda for hap.py/rtg-tools. 

Once complete, these results will serve as a baseline for comparison against variant calling results using the federated learning framework.

## Current Status
- CRAM region-streaming from S3 (no local full-file downloads)
- DeepVariant variant calling (GPU-accelerated via Singularity)
- hap.py/vcfeval accuracy validation against GIAB (NA12878/HG001)
- Region-restricted confident-BED intersection for meaningful accuracy metrics
- ROC plot generation from hap.py output
- Labeled training/tuning/test example generation (`make_examples --mode=training`) — chr 1 (training), chr21 (tuning), chr20 (held-out test)

## In Progress
- Scaling to full sample manifest / whole-genome regions
- Resolving DeepVariant's Keras-based `train` binary config format

## Planned
- Joint genotyping step with GLNexus
- DeepVariant fine-tuning on 1000Genomes & GIAB

## Nextflow Pipeline Steps
1. **StreamCRAM** — extracts a region from a sample's remote CRAM via `samtools view -T <ref> <url> <region>`
2. **IndexBAM** — indexes the extracted BAM
3. **MakeExamplesTrain** - generates labeled training examples for the train/tune split based on GIAB labels
4. **DeepVariant** — calls variants (GPU Singularity container)
5. **RegionBed / IntersectConfidentBed** — builds a region-restricted GIAB confident-regions BED (required for meaningful hap.py scoring — see Troubleshooting)
6. **HapPyEval** — compares DeepVariant output against GIAB truth (NA12878 only)
7. **ROCplot** - generates a precision/recall plot from hap.py output

## Setup
```bash
git clone https://github.com/adriana-manjon/HDSCapstone_DeepVariant.git
cd HDSCapstone_DeepVariant/workflows/deepvariant_centralized
bash environment_setup.sh
```
This pulls Singularity containers ([samtools](https://hub.docker.com/r/staphb/samtools), [DeepVariant-GPU](https://github.com/google/deepvariant), [bedtools](https://github.com/arq5x/bedtools2)), sets up the `happy_eval` conda environment, downloads and indexes the GRCh38 reference, builds the vcfeval SDF template, and installs Nextflow locally.

## Running
```bash
sbatch dv_central_nextflow.sbatch
```
Edit `src/manifest.csv` to add target sample/region rows (`sample,region`) for inference, and `train_manifest.csv` (`sample,region,split`) for generating labeled training/tuning/test examples.

## Requirements
- Singularity/Apptainer
- A `jdk` module (Java 17+)
- conda/mamba (or Miniforge module)
- SLURM scheduler with GPU partition access

## Outputs
All gVCF outputs are written under `results/<sample_id>/`, and all TFRecords outputs from `make_examples are written under `make_examples/<split>/` organized by pipeline stage:

```
results/
└── <sample_id>/
├── deepvariant/
│ ├── <sample_id><region>.vcf.gz            # Called variants (SNPs + indels)
│ ├── <sample_id><region>.vcf.gz.tbi        # Index for the VCF
│ └── <sample_id>_<region>.g.vcf.gz         # gVCF — includes reference-confident blocks,
│                                           # needed for downstream joint/cohort genotyping
│ 
└── happy/                                  # Only produced for GIAB samples (currently NA12878)
├── <sample_id>_happy_eval.summary.csv      # Headline precision/recall/F1 by variant type
├── <sample_id>_happy_eval.extended.csv     # Same metrics broken out by additional strata
├── <sample_id>_happy_eval.vcf.gz           # Annotated comparison VCF (TP/FP/FN per record)
├── <sample_id>_happy_eval.roc.all.csv.gz   # Precision/recall at each quality threshold
└── <sample_id>_roc.png                     # ROC-style precision-recall plo
│ 
└── make_examples/                          
├── <split>/                                # train, tune, or test
├── <examples>/
├── <sample_id>_<split>.tfrecord.gz         # Labeled examples for model training
```

### Interpreting `*.summary.csv`

One row per variant type (`SNP`, `INDEL`) × filter level (`ALL`, `PASS`). For accuracy assessment, use the **`PASS`** rows — these reflect DeepVariant's actual filtered output, matching real-world usage. 

See [test_results/NA12878_test_happy_eval.summary.csv](./test_results/NA12878_test_happy_eval.summary.csv) and [test_results/NA12878_roc.png](./test_results/NA12878_roc.png) for test results on GIAB HG001 chr20:1000000:2000000.

| Column | Meaning |
|---|---|
| `TRUTH.TOTAL` | Number of GIAB truth variants within the evaluated region |
| `TRUTH.TP` | Truth variants correctly called (true positives) |
| `TRUTH.FN` | Truth variants missed (false negatives) |
| `QUERY.FP` | Called variants not in truth (false positives) |
| `METRIC.Recall` | TP / (TP + FN) — fraction of real variants found |
| `METRIC.Precision` | TP / (TP + FP) — fraction of calls that are correct |
| `METRIC.F1_Score` | Harmonic mean of precision and recall |

## Train / Test / Tune Design
Following DeepVariant's own published training convention: chromosomes 1–19 and 22 for training, chromosome 21 for tuning/validation, chromosome 20 held out entirely for testing. `train_manifest.csv` currently uses small representative windows (1Mb) on chr1 and chr21 to validate the mechanics at low cost; `manifest.csv`'s chr20 row is the held-out test set, run only through the inference path (`StreamCRAM` → `DeepVariant` → `HapPyEval`), never through `MakeExamplesTrain`.

## Troubleshooting
- **SSL cert errors inside Singularity containers**: minimal biocontainers used for this project lacked a CA bundle; `environment_setup.sh` copies the host's bundle to `./certs/` and processes pass it via `SSL_CERT_FILE`/`CURL_CA_BUNDLE`.
- **`conda run` misresolves Java for this environment** — always invoke `rtg`/`hap.py` via direct `conda activate` + direct binary paths, not `conda run -n ... <cmd>`.
- **RTG Tools auto-sizes its JVM heap off total physical node RAM**, not SLURM cgroup limit — causes silent OOM-kills (exit 137) under SLURM even with generous `memory` directives. Fix: `environment_setup.sh` sets `RTG_MEM=20G` in the conda env's `rtg.cfg`. (a similar value under your job's actual allocation could also be used)
- **hap.py's confident BED must be intersected to the called region** — passing the genome-wide GIAB confident BED against a region-limited VCF produces near-zero recall (everything outside the called region counts as a false negative). Always use the region-restricted `IntersectConfidentBed` output, never the raw GIAB BED, for region-limited runs.
- **Biocontainers images use musl libc (Alpine-based)** — host `glibc` binaries (e.g. bind-mounted Java/RTG) will fail to load inside them. Use a conda environment instead of trying to bridge musl/glibc containers.

## References
- [FASRC HPC Documentation](https://docs.rc.fas.harvard.edu)
- [1000Genomes GRCh38 Reference](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome/)
- [NIST Genome in a Bottle (GIAB)](https://www.nist.gov/programs-projects/genome-bottle)
