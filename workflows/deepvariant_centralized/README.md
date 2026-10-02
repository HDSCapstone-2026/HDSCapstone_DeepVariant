# Centralized DeepVariant Baseline Pipeline
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

## Overview
A Nextflow pipeline that streams CRAM data directly from the [1000 Genomes DRAGEN v4.4.7 S3 bucket](s3://1000genomes-dragen-v4-4-7) (no full-file download required), fine-tunes DeepVariant's WGS checkpoint on 1000 Genomes cohort-VCF truth (GPU-accelerated), and compares the fine-tuned model's variant-calling accuracy against the stock pre-trained model — using GLnexus joint genotyping and hap.py/vcfeval validation against GIAB truth. Built for FASRC HPC, using Singularity for containerized tools and conda for hap.py/rtg-tools. 

Once complete, these results will serve as a baseline for comparison against variant calling results using the federated learning framework.

## Current Status
- CRAM region-streaming from S3 (no local full-file downloads)
- Integrated DeepVariant pre-trained checkpoint for fine-tuning to avoid training model from scratch (`gs://deepvariant/models/DeepVariant/1.10.0/checkpoints/wgs/`)
- Example shuffling (`ShuffleExamples`, via `shuffle_tfrecords_beam.py`)
- DeepVariant fine-tuning on 1000 Genomes cohort-VCF truth (Keras-based `train` binary; EMA checkpoint selection against a held-out tune set)
- Multi-region combined training example generation — region-tagged tfrecords across multiple chromosomes (chr1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19), grouped and shuffled per split via Apache Beam; chr13/15/17 windows adjusted off the default 5Mb size to fall within GATK hg38 callable regions
- **Stock-vs-finetuned comparison branch, end-to-end**: `DeepVariantStock` and `DeepVariantFineTuned` run side by side, tagged throughout the pipeline, so both models' outputs coexist without collision
- **GLnexus joint genotyping**, implemented for both model branches — merges the 6-sample cohort's gVCFs per model tag into one project VCF, then extracts evaluation samples' genotypes back out for hap.py
- hap.py accuracy evaluation + ROC plotting, run once per model tag (`results/joint/<model_tag>/happy/`), enabling direct stock-vs-finetuned comparison
- Region-restricted confident-BED intersection for meaningful accuracy metrics
- ROC plot generation from hap.py output
- **DeepVariant model fine-tuning demonstrated end-to-end** — A complete training run (2 epochs, early stopping, checkpoint selection) has been executed successfully, producing real checkpoints under `training/experiment_test/checkpoints/`

## In Progress
- Scaling the fine-tuning run to the full 1000 Genomes cohort / full GATK callable regions, pending compute & storage scoping
- Currently training with DeepVariant's `wgs+test` smoke-test config override intentionally left in place to validate full pipeline mechanics cheaply before switching to the real `wgs` hyperparameters

## Planned
- DeepVariant fine-tuning on 1000Genomes & testing on GIAB/Platinum Genome

## Planned
- Remove the `wgs+test` config override and run with real `wgs` hyperparameters (`batch_size`, `num_epochs`, etc.) once full pipeline mechanics are fully validated
- Expand GIAB/Platinum Genomes validation beyond the single `chr20:1000000-2000000` test region to a representative set of regions across all ~24 available truth samples (7 GIAB + 17 Platinum Genomes)
- Generalize the GLnexus/joint-genotyping branch beyond the single fixed `chr20` region to multiple regions

## Nextflow Pipeline Steps
1. **StreamCRAM** — extracts a region from a sample's remote CRAM via `samtools view -T <ref> <url> <region>`
2. **IndexBAM** — indexes the extracted BAM
3. **ExtractCohortTruth** — pulls per-sample, per-region truth calls from the 1000 Genomes DRAGEN joint-genotyped cohort VCF (3,202-sample panel), used as training truth
4. **MakeExamplesTrain** — generates labeled training examples for the train/tune/test splits
5. **ShuffleExamples** — shuffles labeled examples and auto-generates the `.dataset_config.pbtxt` file `train` needs (via Apache Beam, `dv_shuffle` conda env)
6. **Train** — fine-tunes DeepVariant's pre-trained WGS checkpoint on the shuffled train+tune examples; DeepVariant's `train` binary tracks tune-set performance internally and selects the best EMA checkpoint
7. **DeepVariantStock** / **DeepVariantFineTuned** — call variants with the stock pre-trained model and the fine-tuned checkpoint respectively (GPU Singularity container), tagged (`stock`/`finetuned`) so both coexist through the rest of the pipeline
8. **GLnexus** — joint-genotypes all cohort samples' gVCFs (per model tag) into one project VCF
9. **ExtractSampleVCF** — pulls each evaluation sample's genotype column back out of the joint VCF (only samples with available GIAB/Platinum truth need extracting — the rest of the cohort only contributes population information to joint genotyping)
10. **RegionBed / IntersectConfidentBed** — builds a region-restricted GIAB confident-regions BED (required for meaningful hap.py scoring — see Troubleshooting)
11. **HapPyEval** — compares DeepVariant output against GIAB truth, once per model tag per evaluation sample
12. **ROCplot** — generates a precision/recall plot from hap.py output, once per model tag per evaluation sample

## Setup
```bash
git clone https://github.com/HDSCapstone-2026/HDSCapstone_DeepVariant.git
cd HDSCapstone_DeepVariant/workflows/deepvariant_centralized
bash environment_setup.sh
```
This pulls Singularity containers ([samtools](https://hub.docker.com/r/staphb/samtools), [DeepVariant-GPU](https://github.com/google/deepvariant), [bedtools](https://github.com/arq5x/bedtools2), bcftools), sets up the `happy_eval` conda environment (hap.py pinned to `0.3.14` — see Troubleshooting) and `dv_shuffle` conda environment (TensorFlow + Apache Beam, for the shuffle step), downloads and indexes the GRCh38 reference, builds the vcfeval SDF template, fetches GIAB truth files, and installs Nextflow locally.

## Running
```bash
sbatch dv_central_nextflow.sbatch
```

Key config parameters:
- `params.samples` — `sample,region` rows for inference / joint-genotyping cohort (currently 6 samples at a fixed `chr20:1000000-2000000` region)
- `params.training_samples` — `sample,split,region` rows for generating labeled training/tuning/test examples
- `params.eval_samples` — list of sample IDs to extract from the joint-genotyped VCF and evaluate with hap.py (must also appear in `params.samples`); currently `['NA12878']`, extend this list (plus `params.samples`) to add more GIAB/Platinum Genomes samples
- `params.confident_bed` / `params.training_confident_bed` — GATK hg38 callable-region BEDs for inference and training respectively

## Model Training
`Train` runs automatically as part of the pipeline once `ShuffleExamples` produces shuffled tfrecords and a `.dataset_config.pbtxt` per split. For manual/ad-hoc runs:

```bash
singularity exec --nv containers/deepvariant_latest-gpu.sif /opt/deepvariant/bin/train \
  --config=src/training_config/dv_config.py:wgs+test \
  --config.train_dataset_pbtxt=training/train_shuffled/NA12878_train_dataset_config.pbtxt \
  --config.tune_dataset_pbtxt=training/tune_shuffled/NA12878_tune_dataset_config.pbtxt \
  --config.learning_rate=0.0001 \
  --experiment_dir=training/experiment_<name>
```
- `wgs+test` is a built-in DeepVariant smoke-test config variant (`get_config()` splits on `+`, applies the base `wgs` config, then unconditionally overlays `get_test_config()` — overriding `batch_size`, `num_epochs`, and `limit` to small debug values). Currently left in place intentionally to validate full pipeline mechanics cheaply; swap to the plain `wgs` config for a real training run (see Planned).
- `--config.learning_rate=0.0001` is a deliberate override from the `wgs` config's default (`0.01`) — set empirically after the default caused training collapse on an earlier, much smaller training set. DeepVariant's optimizer is SGD (momentum=0.9) with an `ExponentialDecay` schedule.
- Training config source: `src/training_config/dv_config.py` (fetched from the DeepVariant GitHub repo at setup time — defines all WGS/tune/test hyperparameters).
- `.dataset_config.pbtxt` format: `name`, `tfrecord_path`, `num_examples` (see `src/training_config/deepvariant.proto`, `DeepVariantDatasetConfig` message).
- `example_info.json` format: `version`, `shape` (`[height, width, num_channels]`), `channels` (enum IDs from `deepvariant.proto`'s `DeepVariantChannelEnum`). The corrected 7-channel version for this pipeline's setup lives at `src/example_info_template.json`
- Output: checkpoints under `<experiment_dir>/checkpoints/`, split into `pre_ema/` (raw checkpoint) and `ema/` (Exponential Moving Average weights — the one used for inference — plus a full exported `saved_model/` and its own `example_info.json`). The "current"/best checkpoint is recorded in `ema/checkpoint`'s `model_checkpoint_path` field — read this rather than sorting filenames.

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
├── deepvariant_stock/
│ ├── <sample_id>_<region>stock.vcf.gz
│ ├── <sample_id><region>stock.vcf.gz.tbi
│ └── <sample_id><region>stock.g.vcf.gz
└── deepvariant_finetuned/
├── <sample_id><region>finetuned.vcf.gz
├── <sample_id><region>finetuned.vcf.gz.tbi
└── <sample_id><region>_finetuned.g.vcf.gz
results/joint/<model_tag>/                          # model_tag = stock | finetuned
├── joint_<model_tag>.bcf                           # GLnexus-merged, all cohort samples
├── <eval_sample>from_joint<model_tag>.vcf.gz       # single-sample extraction (e.g. NA12878)
├── <eval_sample>from_joint<model_tag>.vcf.gz.tbi
└── happy/
├── <eval_sample>_<model_tag>happy_eval.summary.csv       # Headline precision/recall/F1 by variant type
├── <eval_sample><model_tag>happy_eval.extended.csv       # Same metrics broken out by additional strata
├── <eval_sample><model_tag>happy_eval.vcf.gz             # Annotated comparison VCF (TP/FP/FN per record)
├── <eval_sample><model_tag>happy_eval.roc.all.csv.gz     # Precision/recall at each quality threshold
└── <eval_sample><model_tag>_roc.png                      # ROC-style precision-recall plot
training/
├── <split>shuffled/
│ ├── <sample_id><split>.shuffled-.tfrecord.gz    # Shuffled examples (sharded)
│ ├── <sample_id>_<split>dataset_config.pbtxt     # Auto-generated dataset pointer
│ └── example_info.json
└── experiment<name>/
└── checkpoints/
├── pre_ema/        # Raw TF checkpoint
└── ema/            # EMA weights — used for inference
├── checkpoint      # TF CheckpointManager proto — read model_checkpoint_path for the current checkpoint
├── checkpoint-<step>-<metric>-
├── example_info.json
└── saved_model/    # Final exported model
```

### Interpreting `*.summary.csv`

One row per variant type (`SNP`, `INDEL`) × filter level (`ALL`, `PASS`). For accuracy assessment, use the **`PASS`** rows — these reflect DeepVariant's actual filtered output, matching real-world usage. Compare the `stock` and `finetuned` summary CSVs for the same evaluation sample/region to assess fine-tuning's effect.

See [test_results/NA12878_<model_tag>_happy_eval.summary.csv](./test_results) and [test_results/NA12878_<model_tag>_roc.png](./test_results) for test results on GIAB HG001 chr20:1000000:2000000 for the stock and fine-tuned DeepVariant models.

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
Following DeepVariant's own published training convention: ~5MB windows on chromosomes 1–19 for training, chromosome 21 for tuning/validation, chromosome 20 held out entirely for testing. `train_manifest.csv` currently uses small representative windows (1Mb) on chr21 to validate the mechanics at low cost; `manifest.csv`'s chr20 row is the held-out test set, run only through the inference path (`StreamCRAM` → `DeepVariant` → `HapPyEval`), never through `MakeExamplesTrain`.

## Troubleshooting
- **SSL cert errors inside Singularity containers**: minimal biocontainers used for this project lacked a CA bundle; `environment_setup.sh` copies the host's bundle to `./certs/` and processes pass it via `SSL_CERT_FILE`/`CURL_CA_BUNDLE`.
- **`conda run` misresolves Java for this environment** — always invoke `rtg`/`hap.py` via direct `conda activate` + direct binary paths, not `conda run -n ... <cmd>`.
- **RTG Tools auto-sizes its JVM heap off total physical node RAM**, not SLURM cgroup limit — causes silent OOM-kills (exit 137) under SLURM even with generous `memory` directives. Fix: `environment_setup.sh` sets `RTG_MEM=20G` in the conda env's `rtg.cfg`. (a similar value under your job's actual allocation could also be used)
- **hap.py's confident BED must be intersected to the called region** — passing the genome-wide GIAB confident BED against a region-limited VCF produces near-zero recall (everything outside the called region counts as a false negative). Always use the region-restricted `IntersectConfidentBed` output, never the raw GIAB BED, for region-limited runs.
- **Biocontainers images use musl libc (Alpine-based)** — host `glibc` binaries (e.g. bind-mounted Java/RTG) will fail to load inside them. Use a conda environment instead of trying to bridge musl/glibc containers.
- **hap.py version matters**: newer `hap.py`/`rtg-tools` builds (as resolved by an unpinned `mamba create`) can hit a `regex_error` crash inside `quantify`'s default `--roc-regions '*'` handling, which cannot be worked around via CLI flags (hap.py appends rather than overrides). Fix: pin `hap.py=0.3.14` explicitly in `environment_setup.sh`.
- **`make_examples --mode=training` requires `--channel_list`** explicitly (no usable default) — this pipeline uses `BASE_CHANNELS,insert_size` (7 channels) to match DeepVariant's production WGS checkpoint format.
- **Apache Beam's `DirectRunner` silently delegates to `PrismRunner`** (a local portable job-service runner, Beam ~2.59+), communicating over real local gRPC — this caused "Socket closed"/`DEADLINE_EXCEEDED` failures on larger combined-region shuffles. Fix: pass `--job_server_timeout=600` to `shuffle_tfrecords_beam.py`.
- **`run_deepvariant`'s model auto-discovery expects a file literally named `model.example_info.json`** — DeepVariant's Keras trainer actually writes it as `example_info.json`. Pass `--customized_model_json=<path>/example_info.json` explicitly rather than relying on auto-discovery, or you'll hit `RuntimeError: ...needs to have a corresponding model.example_info.json file`.
- **Finding the "current" checkpoint**: read TF's own `CheckpointManager` proto (`ema/checkpoint`'s `model_checkpoint_path` field), which is the authoritative pointer to the best/current checkpoint.


## References
- [FASRC HPC Documentation](https://docs.rc.fas.harvard.edu)
- [1000Genomes GRCh38 Reference](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome/)
- [NIST Genome in a Bottle (GIAB)](https://www.nist.gov/programs-projects/genome-bottle)
