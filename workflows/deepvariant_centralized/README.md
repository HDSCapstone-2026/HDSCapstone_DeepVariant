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
- Example shuffling (`ShuffleExamples`, via `shuffle_tfrecords_beam.py`)
- **DeepVariant model fine-tuning demonstrated end-to-end** — A complete training run (2 epochs, early stopping, checkpoint selection) has been executed successfully, producing real checkpoints under `training/experiment_test/checkpoints/`

## In Progress
- Scaling to full sample manifest / whole-genome regions
- Integrating DeepVariant pre-trained checkpoint for fine-tuning to avoid training model from scratch (`gs://deepvariant/models/DeepVariant/1.10.0/checkpoints/wgs/`)

## Planned
- Joint genotyping step with GLNexus
- DeepVariant fine-tuning on 1000Genomes & testing on GIAB/Platinum Genome

## Nextflow Pipeline Steps
1. **StreamCRAM** — extracts a region from a sample's remote CRAM via `samtools view -T <ref> <url> <region>`
2. **IndexBAM** — indexes the extracted BAM
3. **MakeExamplesTrain** - generates labeled training examples for the train/tune split based on GIAB labels
4. **ShuffleExample** - shuffles labeled examples and auto-generates the `.dataset_config.pbtxt` file `train` needs (via Apache Beam, `dv_shuffle` conda env)
5. **DeepVariant** — calls variants (GPU Singularity container)
6. **RegionBed / IntersectConfidentBed** — builds a region-restricted GIAB confident-regions BED (required for meaningful hap.py scoring — see Troubleshooting)
7. **HapPyEval** — compares DeepVariant output against GIAB truth (NA12878 only)
8. **ROCplot** - generates a precision/recall plot from hap.py output

## Setup
```bash
git clone https://github.com/HDSCapstone-2026/HDSCapstone_DeepVariant.git
cd HDSCapstone_DeepVariant/workflows/deepvariant_centralized
bash environment_setup.sh
```
This pulls Singularity containers ([samtools](https://hub.docker.com/r/staphb/samtools), [DeepVariant-GPU](https://github.com/google/deepvariant), [bedtools](https://github.com/arq5x/bedtools2)), sets up the `happy_eval` conda environment (hap.py pinned to `0.3.14` — see Troubleshooting) and `dv_shuffle` conda environment (TensorFlow + Apache Beam, for the shuffle step), downloads and indexes the GRCh38 reference, builds the vcfeval SDF template, fetches GIAB truth files, and installs Nextflow locally.

## Running
```bash
sbatch dv_central_nextflow.sbatch
```
Edit `src/manifest.csv` to add target sample/region rows (`sample,region`) for inference, and `src/train_manifest.csv` (`sample,region,split`) for generating labeled training/tuning/test examples.

## Model Training
Once `ShuffleExamples` produces shuffled tfrecords and a `.dataset_config.pbtxt` per split, `train` (DeepVariant's Keras-based fine-tuning binary) can be run manually:

```bash
singularity exec containers/deepvariant_latest-gpu.sif /opt/deepvariant/bin/train \
  --config=src/training_config/dv_config.py:wgs+test \
  --config.train_dataset_pbtxt=training/train_shuffled/NA12878_train_dataset_config.pbtxt \
  --config.tune_dataset_pbtxt=training/tune_shuffled/NA12878_tune_dataset_config.pbtxt \
  --experiment_dir=training/experiment_<name>
```
- `wgs+test` is a built-in DeepVariant smoke-test config (small batch size, `--limit=50` examples, no checkpoint needed) — appropriate for validating the pipeline mechanics, not for producing a usable model. For real training, swap to the plain `wgs` config and supply a real `--config.init_checkpoint`.
- Training config source: `src/training_config/dv_config.py` (fetched from the DeepVariant GitHub repo at setup time — defines all WGS/tune/test hyperparameters via `ml_collections.ConfigDict`).
- `.dataset_config.pbtxt` format: `name`, `tfrecord_path`, `num_examples` (see `src/training_config/deepvariant.proto`, `DeepVariantDatasetConfig` message).
- `example_info.json` format: `version`, `shape` (`[height, width, num_channels]`), `channels` (enum IDs from `deepvariant.proto`'s `DeepVariantChannelEnum`). The corrected 7-channel version for this pipeline's setup lives at `src/example_info_template.json`
- Output: checkpoints under `<experiment_dir>/checkpoints/ema/`, in Keras format (`weights-<step>-<metric>.ckpt.*`), plus a final `saved_model/` export.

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
training/
├── <split>shuffled/
│ ├── <sample_id><split>.shuffled-*.tfrecord.gz # Shuffled examples (sharded)
│ ├── <sample_id>_<split>dataset_config.pbtxt # Auto-generated dataset pointer
│ └── example_info.json
└── experiment<name>/
└── checkpoints/ema/
├── checkpoint-<step>-<metric> # Model checkpoint at that step
└── saved_model/ # Final exported model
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
- **hap.py version matters**: newer `hap.py`/`rtg-tools` builds (as resolved by an unpinned `mamba create`) can hit a `regex_error` crash inside `quantify`'s default `--roc-regions '*'` handling, which cannot be worked around via CLI flags (hap.py appends rather than overrides). Fix: pin `hap.py=0.3.14` explicitly in `environment_setup.sh`.
- **`make_examples --mode=training` requires `--channel_list`** explicitly (no usable default) — this pipeline uses `BASE_CHANNELS,insert_size` (7 channels) to match DeepVariant's production WGS checkpoint format.

## References
- [FASRC HPC Documentation](https://docs.rc.fas.harvard.edu)
- [1000Genomes GRCh38 Reference](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome/)
- [NIST Genome in a Bottle (GIAB)](https://www.nist.gov/programs-projects/genome-bottle)
