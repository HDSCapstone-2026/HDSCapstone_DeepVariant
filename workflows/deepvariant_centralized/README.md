# Centralized DeepVariant Baseline Pipeline
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Hengyuan Wang

## Overview
A Nextflow pipeline that streams CRAM regions directly from the [1000 Genomes DRAGEN v4.4.7 S3 bucket](s3://1000genomes-dragen-v4-4-7) (1000 Genomes and GIAB samples, no full-file downloads), fine-tunes DeepVariant's pretrained WGS checkpoint, and compares the fine-tuned model against the stock model using GLnexus joint genotyping and hap.py/vcfeval against GIAB truth.

Example generation and variant calling run on **NVIDIA Parabricks** (GPU-accelerated DeepVariant). Training runs on Google's DeepVariant trainer (GPU-accelerated), because Parabricks has none. The fine-tuned checkpoint is converted to a TensorRT engine so Parabricks can call with it. Built for FASRC HPC with Singularity containers and conda environments.

These results are the baseline for comparison against the federated-learning version of the pipeline.
A step-by-step explanation of the workflow is in WORKFLOW.md.

Once complete, these results will serve as a baseline for comparison against variant calling results using the federated learning framework.

## Current Status
- CRAM region-streaming from S3 (no local full-file downloads)
- Parabricks `make_examples` (training examples) and `deepvariant` calling on GPU (H200)
- Integrated DeepVariant pre-trained checkpoint for fine-tuning to avoid training model from scratch (`gs://deepvariant/models/DeepVariant/1.10.0/checkpoints/wgs/`)
- Example shuffling (`ShuffleExamples`, via `shuffle_tfrecords_beam.py`)
- DeepVariant fine-tuning on 1000 Genomes cohort-VCF truth (Keras-based `train` binary; EMA checkpoint selection against a held-out tune set)
- **Checkpoint --> TensorRT engine conversion** (`ExportSavedModel` --> `ConvertOnnx` --> `BuildPbEngine`), enabling fine-tuned calls using Parabricks container
- **DeepVariant model fine-tuning demonstrated end-to-end** — A complete training run (2 epochs, early stopping, checkpoint selection) has been executed successfully, producing real checkpoints under `training/experiment_test/checkpoints/`
- **Conversion Validated:** Converting the pre-trained checkpoint (`converted_stock`) reproduces NVIDIA's bundled stock engine (validated on a small test window)
- **Training Labels:** GIAB NIST v4.2.1 benchmark calls for GIAB samples, the 1KGP DRAGEN VCFs are used for 1KGP samples; training restricted to hg38 callable regions 
- **GLnexus joint genotyping:** Joint genotyping per model tag, hap.py evaluation and ROC plots for every GIAB sample in the manifest, each against its own truth VCF and high-confidence bed 


## In Progress
- Scaling the fine-tuning run to the full 1000 Genomes cohort / full GATK callable regions

## Planned
- Source WES data and align workflow to run on WES data to align with **Priority 1**; keep existing pipeline for **Priority 2**
- Expand GIAB/Platinum Genomes validation beyond the single `chr20:1000000-2000000` test region to a representative set of regions across all ~24 available truth samples (7 GIAB + 17 Platinum Genomes)
- Generalize the GLnexus/joint-genotyping branch beyond the single fixed `chr20` region to multiple regions

## Nextflow Pipeline Steps
See [WORKFLOW.md](./WORKFLOW.md) for inputs, outputs and the reasoning behind each step.
 
1. **StreamCRAM**: extracts a region from a sample's remote CRAM (GIAB or 1000 Genomes bucket, chosen by sample ID)
2. **IndexBAM**: indexes the extracted BAM
3. **ExtractTruth**: training labels per sample and region (GIAB benchmark VCF for HG001–HG007, DRAGEN cohort VCF otherwise) plus the callable-regions BED
4. **Pb_MakeExamples**: labelled training examples with Parabricks
5. **ShuffleExamples**: shuffles examples per split and writes the `.dataset_config.pbtxt` that `train` needs (Apache Beam, `dv_shuffle` env)
6. **Train**: fine-tunes the pretrained WGS checkpoint (Google DeepVariant)
7. **ExportSavedModel --> ConvertOnnx --> BuildPbEngine**: turns a checkpoint into a Parabricks-loadable TensorRT engine
8. **Pb_DeepVariantStock / Pb_DeepVariantCustom**: call variants with NVIDIA's stock engine and with our engines (`finetuned`, and optionally `converted_stock`)
9. **GLnexus**: joint-genotypes the cohort's gVCFs per model tag
10. **ExtractSampleVCF**: pulls each GIAB sample back out of the joint VCF
11. **RegionBed / IntersectConfidentBed**: restricts each sample's GIAB high-confidence BED to the evaluated region
12. **HapPyEval / ROCplot**: accuracy against each sample's GIAB truth, per model tag

## Setup
```bash
git clone https://github.com/HDSCapstone-2026/HDSCapstone_DeepVariant.git
cd HDSCapstone_DeepVariant/workflows/deepvariant_centralized
bash environment_setup.sh
bash get_giab_truth.sh          # NIST v4.2.1 truth for HG002–HG007 (HG001 comes from environment_setup.sh)
```

`environment_setup.sh` pulls the Singularity containers (samtools, bcftools, bedtools, GLnexus, DeepVariant GPU 1.10.0, Parabricks 4.7.1, Parabricks `deepvariant_train` 4.3.2, TensorRT 10.14), creates the conda environments (`happy_eval` with hap.py pinned to 0.3.14, `dv_shuffle`, `dv_onnx`), downloads and indexes GRCh38 (plus a header-trimmed copy for Parabricks), builds the vcfeval SDF, fetches the pretrained checkpoint, and installs Nextflow.

To provision only the DeepVariant container, config files, and complete pretrained WGS checkpoint needed for checkpoint inspection (without pulling the other containers or creating the unrelated environments), run from this directory:
```bash
CHECKPOINT_ASSETS_ONLY=1 bash environment_setup.sh
```
The focused path verifies all required files are nonempty and writes
`checkpoints/wgs_pretrained/provenance_sha256.txt`. It downloads both the
checkpoint `.index` and `.data-00000-of-00001` files; `deepvariant.wgs.ckpt`
itself is the prefix passed to the checkpoint bridge.
 
For HG002, NIST ships only `HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed`. Link it to the standard name so every sample follows the same pattern:
```bash
ln -s HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed giab_truth/HG002/HG002_GRCh38_1_22_v4.2.1_benchmark.bed
```

## Running
```bash
sbatch dv_central_nextflow.sbatch
```

Key config parameters:
- `params.samples`: `sample,region` rows for calling and the joint-genotyping cohort. Every GIAB ID (`HG001`–`HG007`) here is evaluated automatically.
- `params.training_samples`: `sample,region,split` rows (`train` / `tune` / `test`) for training examples
- `params.cram_base` / `params.giab_cram_base`: S3 prefixes for 1000 Genomes and GIAB CRAMs
- `params.giab_truth_dir`: local folder with `HG00X/HG00X_GRCh38_1_22_v4.2.1_benchmark.{vcf.gz,vcf.gz.tbi,bed}`
- `params.training_confident_bed`: hg38 callable regions, used for training examples
- `params.pb_ref_path` / `params.pb_ref_fai_path`: header-trimmed reference for Parabricks steps
- `params.scratch`: netscratch folder for the work directory and large outputs
- `params.validate_pb_conversion`: also build and call with `converted_stock` to re-check the conversion

Use **GIAB IDs** (`HG001`, not `NA12878`) in both manifests. Only names matching `HG00[1-7]` stream from the GIAB folder, get GIAB truth labels, and are evaluated.

## Model Training
`Train` runs automatically once `ShuffleExamples` has written the shuffled TFRecords and `.dataset_config.pbtxt` per split. It uses the `wgs` config with `learning_rate=0.0001` (the default 0.01 collapsed training on an earlier, smaller set) and `batch_size=1024`.
 
- Checkpoints go under `<experiment_dir>/checkpoints/`: `pre_ema/` (raw) and `ema/` (the exponential moving average weights used for calling). The current best checkpoint is named in `ema/checkpoint` (`model_checkpoint_path`).
- `example_info.json` (`shape` `[100, 221, 7]`, 7 channels incl. `insert_size`) lives at `src/example_info_template.json`.

### Checkpoint --> Parabricks Engine
Parabricks only loads TensorRT engines, so `src/export_savedmodel.py` rebuilds DeepVariant's InceptionV3, loads the checkpoint with `model.load_weights`, and saves a SavedModel. tf2onnx then renames the tensors to NVIDIA's names (`input_1`, `classification`) and fixes the batch at 128. `trtexec` (TensorRT 10.14, matching Parabricks 4.7.1) builds the engine on the same GPU type that calls with it (H200). See [WORKFLOW.md](./WORKFLOW.md) for why each of these is required.


- Output: checkpoints under `<experiment_dir>/checkpoints/`, split into `pre_ema/` (raw checkpoint) and `ema/` (Exponential Moving Average weights — the one used for inference — plus a full exported `saved_model/` and its own `example_info.json`). The "current"/best checkpoint is recorded in `ema/checkpoint`'s `model_checkpoint_path` field — read this rather than sorting filenames.

## Requirements
- Singularity/Apptainer
- A `jdk` module (Java 17+)
- conda/mamba (or Miniforge module)
- SLURM scheduler with GPU partition access

## Outputs
Small final outputs stay in the pipeline folder; large ones go to `params.scratch`.
 
```
results/                                          # home
├── <sample_id>/deepvariant_<model_tag>/          # model_tag = stock | finetuned | converted_stock
│   ├── <sample_id>_<region>_<model_tag>.vcf.gz
│   └── <sample_id>_<region>_<model_tag>.vcf.gz.tbi
└── joint/<model_tag>/
    ├── <sample_id>_from_joint_<model_tag>.vcf.gz  (+ .tbi)
    └── happy/
        ├── <sample_id>_<model_tag>_happy_eval.summary.csv
        ├── <sample_id>_<model_tag>_happy_eval.extended.csv
        ├── <sample_id>_<model_tag>_happy_eval.roc.all.csv.gz
        └── <sample_id>_<model_tag>_roc.png
training/engines/<model_tag>.eng                  # home
 
<params.scratch>/                                 # netscratch (not backed up, purged periodically)
├── work/                                         # Nextflow work directory
├── results/<sample_id>/deepvariant_<model_tag>/<...>.g.vcf.gz
├── results/joint/<model_tag>/joint_<model_tag>.bcf
└── training/experiment_<sample_id>/checkpoints/{pre_ema,ema}/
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
### Parabricks
- **"Chr chrN not found in the reference"**: `GRCh38_full.fa` has long FASTA headers (`>chr1  AC:… LN:…`). Parabricks needs a copy with headers trimmed to the name (`refs/GRCh38_pb.fa`), passed only to `Pb_*` steps.
- **Same error from `make_examples` with a correct reference**: the confident BED must contain only the `-L` contig. `Pb_MakeExamples` subsets it with `awk`.
- **`pbrun shuffle` exits silently after "Reading input"** on FASRC (Parabricks train 4.3.2). The pipeline uses Google's `shuffle_tfrecords_beam.py` instead.
- **Flatten shard lists after `groupTuple`**: Parabricks writes sharded TFRecords, so grouped outputs are lists of lists.

### Checkpoint --> Engine Conversion
- **"Cuda failure: 2" when loading a custom engine**: the engine's tensor names or batch size don't match NVIDIA's. Rename to `input_1` / `classification` and fix the batch at 128 (`ConvertOnnx`). It is not a memory problem.
- **Custom calls are one genotype everywhere / hap.py scores 0**: check, in order:
  1. Did the weights load? `tf.train.Checkpoint(model=...).restore(...).expect_partial()` silently loads nothing for the pretrained checkpoint; use `model.load_weights`. The export now fails if the last layer's weights are unchanged.
  2. Pixel scaling: Parabricks feeds already-scaled input, so the exported graph must **not** apply `(x − 128) / 128` again.
  3. `src/check_ckpt.py` and `src/check_onnx.py` test the checkpoint and ONNX model on 128–512 labelled test examples on CPU (expect ~0.95 accuracy).
- **Engines are GPU-specific**: build on the same partition that calls with them. FASRC `gpu_test` nodes are A100 MIG 20 GB slices; `gpu_h200` works.
- **`trtexec` / TensorRT Python hang at "Loading standard plugins"** on FASRC when loading an engine; inspect engines with `strings` instead.

### Storage
- Nextflow's work directory holds every intermediate file, and `publishDir mode: 'copy'` duplicates what it publishes. Keep `workDir` on netscratch and publish only small outputs to home.

### Evaluation + Training
- **SSL cert errors inside Singularity containers**: minimal biocontainers used for this project lacked a CA bundle; `environment_setup.sh` copies the host's bundle to `./certs/` and processes pass it via `SSL_CERT_FILE`/`CURL_CA_BUNDLE`.
- **hap.py's confident BED must be intersected to the called region** — passing the genome-wide GIAB confident BED against a region-limited VCF produces near-zero recall (everything outside the called region counts as a false negative). Always use the region-restricted `IntersectConfidentBed` output, never the raw GIAB BED, for region-limited runs.
- **hap.py version matters**: newer `hap.py`/`rtg-tools` builds (as resolved by an unpinned `mamba create`) can hit a `regex_error` crash inside `quantify`'s default `--roc-regions '*'` handling, which cannot be worked around via CLI flags (hap.py appends rather than overrides). Fix: pin `hap.py=0.3.14` explicitly in `environment_setup.sh`.
- **RTG Tools auto-sizes its JVM heap off total physical node RAM**, not SLURM cgroup limit — causes silent OOM-kills (exit 137) under SLURM even with generous `memory` directives. Fix: `environment_setup.sh` sets `RTG_MEM=20G` in the conda env's `rtg.cfg`. (a similar value under your job's actual allocation could also be used)
- **`make_examples --mode=training` requires `--channel_list`** explicitly (no usable default) — this pipeline uses `BASE_CHANNELS,insert_size` (7 channels) to match DeepVariant's production WGS checkpoint format.
- **Apache Beam's `DirectRunner` silently delegates to `PrismRunner`** (a local portable job-service runner, Beam ~2.59+), communicating over real local gRPC — this caused "Socket closed"/`DEADLINE_EXCEEDED` failures on larger combined-region shuffles. Fix: pass `--job_server_timeout=600` to `shuffle_tfrecords_beam.py`.
- **Finding the "current" checkpoint**: read TF's own `CheckpointManager` proto (`ema/checkpoint`'s `model_checkpoint_path` field), which is the authoritative pointer to the best/current checkpoint.



## References
- [FASRC HPC Documentation](https://docs.rc.fas.harvard.edu)
- [1000Genomes GRCh38 Reference](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome/)
- [NIST Genome in a Bottle (GIAB)](https://www.nist.gov/programs-projects/genome-bottle)
- [NVIDIA Parabricks documentation](https://docs.nvidia.com/clara/parabricks/)
- [DeepVariant](https://github.com/google/deepvariant)
