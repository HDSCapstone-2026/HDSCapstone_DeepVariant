# Centralized DeepVariant Fine-Tuning Pipeline
## HDSC325 Capstone Project 4 

**Authors:** Adriana Manjon & Alex Wang

## Overview
A Nextflow pipeline (`dv_wes_pipeline.nf`) that fine-tunes DeepVariant 1.10 on 1000 Genomes (1KGP) whole-exome (WES) data and compares the fine-tuned model against the stock model. It fetches 1KGP exome CRAMs from EBI and GIAB Agilent exome BAMs, keeps only on-target reads, fine-tunes DeepVariant's pretrained **WES** checkpoint, and scores stock vs fine-tuned calls with hap.py against GIAB truth (HG001–HG007) and 1KGP labels. These centralized results are the baseline for the federated version of the pipeline ([`../deepvariant_federated`](../deepvariant_federated/README.md)).

Example generation and variant calling run on **NVIDIA Parabricks** (GPU-accelerated DeepVariant). Training runs on Google's DeepVariant trainer (GPU), because Parabricks has none. The fine-tuned checkpoint is converted to a TensorRT engine so Parabricks can call with it. Containers run under Singularity/Apptainer; the pipeline runs on the Harvard FASRC (Cannon) HPC, the St. Jude HPC and Brev (NVIDIA cloud compute).

A step-by-step explanation of each process is in [WORKFLOW.md](./WORKFLOW.md).

## Status
- **WES fine-tuning runs completed on the full cohort** (1,000 train / 50 validation 1KGP exomes; tested on 50 held-out 1KGP exomes and GIAB HG001–HG007): `run600`, `run600_decay`, `run600_longdecay_mixed9` (Brev) and `run600_longwarm_unpad` (St. Jude HPC)
- Training only the classifier head keeps GIAB accuracy at the stock level; unfreezing the last Inception block improves agreement with 1KGP labels but loses GIAB accuracy
- **Open issue:** every fine-tuned model has much lower QUAL than stock (median ~10–14 vs 24.8)
- Results, figures and next steps: [training_evaluation_results](./training_evaluation_results/README.md)
- Earlier milestones (still valid): checkpoint → TensorRT engine conversion reproduces NVIDIA's bundled stock engine; the WES smoke test (HG002 train, HG003 chr20 test) gave identical stock and fine-tuned results

## Pipeline Steps
1. **RegionBed**: each sample's target BED (capture targets ∩ region)
2. **FetchCram**: downloads each sample's CRAM/BAM once (parallel byte ranges, with repair of EBI transfer errors) and keeps only on-target reads as `<sample>.target.cram`
3. **ExtractTruth**: labels per 1KGP sample (training and 1KGP test samples): that sample's genotypes from the 1KGP GRCh38 callset on the 1KGP exome targets, plus the confident BED. GIAB samples are test-only and take their truth directly from `giab_truth_dir`
4. **StreamMakeExamples**: labelled training examples with Parabricks (`--interval-file <targets BED>`)
5. **CountExamples**: counts examples per split and writes the `.dataset_config.pbtxt` that `Train` needs
6. **Train**: fine-tunes the WES checkpoint via `src/train_frozen.py` (layers up to `params.freeze_through` frozen; `:exome` config)
7. **ExportSavedModel → ConvertOnnx → BuildPbEngine**: turns the best EMA checkpoint into a Parabricks-loadable TensorRT engine
8. **StreamCall**: calls each test sample with both the stock and fine-tuned engines (`--use-wes-model`)
9. **GLnexus → ExtractSampleVCF**: joint genotyping, only if `params.joint_genotype = true` (off in all current WES profiles; evaluation uses per-sample VCFs)
10. **IntersectConfidentBed**: restricts the evaluation BED to the sample's targets (GIAB high-confidence BED for GIAB samples, the 1KGP exome BED otherwise)
11. **HapPyEval / ROCplot**: hap.py against GIAB truth (GIAB samples) or the 1KGP labels (1KGP test samples), per model tag

## Setup
```bash
git clone https://github.com/HDSCapstone-2026/HDSCapstone_DeepVariant.git
cd HDSCapstone_DeepVariant/workflows/deepvariant_centralized
```
Each cluster has its own setup script. All of them are safe to rerun (they skip anything already present) and:
- pull the Singularity/Apptainer containers (samtools, bcftools, bedtools, GLnexus 1.4.3, DeepVariant GPU 1.10.0, Parabricks 4.7.1, Parabricks `deepvariant_train` 4.3.2, TensorRT 10.14);
- create the conda environments (`happy_eval` with hap.py 0.3.14, `dv_shuffle`, `dv_onnx`);
- download and index GRCh38, plus a header-trimmed copy for Parabricks, and build the vcfeval SDF;
- install Nextflow and copy the host CA bundle;
- fetch GIAB NIST v4.2.1 truth for HG001–HG007, the pretrained WGS and WES checkpoints, the target BEDs and the 1KGP exome CRAM table (`src/wes/1kg_exome_crams.tsv`).

| Cluster | Setup | Notes |
|---|---|---|
| Harvard FASRC (Cannon) | `bash environment_setup_fasrc.sh` | Set `SCRATCH_DIR` at the top of the script, and `DV_SCRATCH` (or the default `params.scratch` on line 2 of `nextflow.config`). 1KGP label VCFs (~20 GB) are opt-in: `sbatch -p serial_requeue -t 12:00:00 --mem 4G --wrap "DOWNLOAD_1KG_LABELS=1 bash environment_setup_fasrc.sh"` |
| St. Jude HPC | `sbatch setup_job.sbatch` (runs `environment_setup_stjude.sh`) | **Requires St. Jude HPC access and credentials** (jobs are charged to `-A datasci`). Installs Nextflow, Miniforge and Java 17, writes `DV_SCRATCH`, `DV_WORK` and `DV_CONDA_SH` to `~/.bashrc`, and downloads the 1KGP label VCFs. Edit the `BIG` and `LUSTRE` paths at the top for your account |
| Brev | `bash environment_setup_brev.sh` | Fresh VM: installs system prerequisites and Nextflow and writes `DV_SCRATCH` to `~/.bashrc`. 1KGP labels are opt-in with `DOWNLOAD_1KG_LABELS=1` |

For HG002, NIST ships only `HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed`. Link it to the standard name so every sample follows the same pattern:
```bash
ln -s HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed giab_truth/HG002/HG002_GRCh38_1_22_v4.2.1_benchmark.bed
```

## Running
Every WES run combines a **cluster profile** (executor, paths, WES inputs) with an **experiment profile** (training schedule, examples, output folder). List the cluster profile first: profiles listed later override earlier ones.

| Cluster | How to launch | Profiles |
|---|---|---|
| Harvard FASRC (Cannon) | `sbatch dv_wes_nextflow.sbatch` | `wes_cohort,run600` |
| St. Jude HPC | `sbatch stjude_cluster.sbatch` (requires St. Jude HPC access and credentials) | `newhpc,unpad` |
| Brev | No Slurm executor on Brev, so no sbatch file: run Nextflow directly in the VM (local executor), e.g. inside `tmux`: `nextflow run dv_wes_pipeline.nf -profile brev_full,run600 -resume` | `brev_full,<experiment>` |

The sbatch files only run the Nextflow head job; Nextflow submits each task to Slurm. Resubmit to resume (`-resume` reuses finished tasks). Run `nextflow log` from the folder you launched in.

**Profiles** (in `nextflow.config`)
| Profile | Layer | Use |
|---|---|---|
| `wes_cohort` | cluster (FASRC) | WES inputs on FASRC with the base Slurm settings; on its own it runs the 35-sample stage manifest (25 train / 5 tune) |
| `brev_full` | cluster (Brev) | Local executor on a 4-GPU Brev VM; 1KGP + GIAB test manifest |
| `newhpc` | cluster (St. Jude) | Slurm + Apptainer on the St. Jude HPC; needs `DV_SCRATCH`, `DV_WORK`, `DV_CONDA_SH` |
| `run600` | experiment | 1,000 train / 50 tune exomes, head only, constant LR, 2 epochs |
| `run600_decay` | experiment | As `run600`, with a 2,000-step warmup and LR decay |
| `run600_longdecay_mixed9` | experiment | `mixed10` + head trainable (`freeze_through = 'mixed9'`), 7,000-step warmup, decay, 3 epochs |
| `longwarm_pad` | experiment (St. Jude) | Head only, 6 epochs, 15,000-step warmup, padded (+100 bp) target BEDs |
| `unpad` | experiment (St. Jude) | As `longwarm_pad` with unpadded targets and examples (`run600_longwarm_unpad`) |

**Helper scripts**
- `filter_unpad.sbatch` (St. Jude): filters existing padded examples to the unpadded targets (`src/filter_examples_bed.py`), producing the examples `unpad` uses
- `qual_by_step.sbatch` (St. Jude): QUAL distribution at each training checkpoint (`src/qual_by_step.py`); the work-directory paths at the top are run-specific
- `download_only.nf`: fetches target CRAMs only (`FetchCram`), e.g. on a CPU node before training; pass `--download_samples <manifest>`
- `src/collect_results.sh`: after a run, collects hap.py tables, validation curves, the model and logs into `training_evaluation_results/<label>/`
- `training_evaluation_results/compare_runs.py`, `src/qual_dist.py`, `src/qual_by_step_plot.py`, `src/plot_tune.py`: cross-run comparisons and figures

**Key config parameters**
- `params.samples`: `sample,region` rows for calling and evaluation. Every GIAB ID (`HG001`–`HG007`) is scored against GIAB truth; other samples against the 1KGP labels
- `params.training_samples`: `sample,region,split` rows (`train` / `tune`) for training examples
- `params.scratch` / `params.outdir`: large-file folder and where results are published
- `params.ckpt_dir`: pretrained checkpoint (WES: `checkpoints/wes_pretrained`)
- `params.freeze_through`: last frozen layer (`mixed10` = classifier head only; `mixed9` = `mixed10` + head; `none` = all layers)
- `params.num_epochs`, `params.learning_rate`, `params.warmup_steps`, `params.warmup_start_lr`, `params.lr_epochs_per_decay`, `params.lr_decay_rate`, `params.tune_every_steps`: training schedule
- `params.premade_examples` / `params.predownloaded_crams` / `params.extra_train_examples`: reuse examples or CRAMs from an earlier launch (missing folders are ignored)
- `params.joint_genotype`: run GLnexus joint genotyping before evaluation
- `params.giab_bam_base` / `params.giab_bam_suffix`: GIAB Agilent exome BAMs (WES)
- `params.capture_bed` / `params.kg_exome_bed`: Agilent targets for calling and the 1KGP exome targets for labels and evaluation (WES)
- `params.kg_exome_map`: sample → 1KGP exome CRAM URL (WES)
- `params.kg_label_pattern`: 1KGP label VCFs on scratch, one per chromosome (WES)
- `params.pb_ref_path` / `params.pb_ref_fai_path`: header-trimmed reference for Parabricks steps
- `params.training_confident_bed`: hg38 callable-regions BED; the file must exist because `ExtractTruth` takes it as an input, but exome runs don't read it

Use **GIAB IDs** (`HG001`, not `NA12878`) in manifests. Only names matching `HG00[1-7]` fetch GIAB data, get GIAB truth labels, and are scored against GIAB truth.

## Model Training
`Train` runs once `CountExamples` has written the train and tune `.dataset_config.pbtxt` files. It wraps DeepVariant's trainer with `src/train_frozen.py`, which freezes every layer up to `params.freeze_through` (frozen BatchNorm layers also stop updating). Batch size is 1024 and the peak learning rate is 1e-4 (the default 0.01 collapsed training on an earlier, smaller set); warmup and decay come from the experiment profile.

- Checkpoints go under `<outdir>/training/experiment_<experiment>/checkpoints/`: `pre_ema/` (raw) and `ema/` (the exponential moving average weights used for calling). Each is named `checkpoint-<step>-<validation F1>-1`; `ExportSavedModel` exports the one with the highest F1 in its name. `ema/checkpoint` (`model_checkpoint_path`) points to the newest checkpoint, not the best, so don't use it to pick one.
- The WES workflow reads `model.example_info.json` from the WES checkpoint directory and passes it to example generation and model export.

### Checkpoint → Parabricks Engine
Parabricks only loads TensorRT engines, so `src/export_savedmodel.py` rebuilds DeepVariant's InceptionV3, loads the checkpoint with `model.load_weights`, and saves a SavedModel. tf2onnx then renames the tensors to NVIDIA's names (`input_1`, `classification`) and fixes the batch at 128. `trtexec` (TensorRT 10.14, matching Parabricks 4.7.1) builds the engine on the same GPU type that calls with it. See [WORKFLOW.md](./WORKFLOW.md) for why each of these is required.

## Train / Tune / Test Design
- **Train:** 1,000 1KGP exomes (200 per superpopulation AFR/AMR/EAS/EUR/SAS), whole exome, 1KGP labels
- **Tune (validation):** 50 1KGP exomes (10 per superpopulation), used for checkpoint selection
- **Test:** 50 held-out 1KGP exomes (10 per superpopulation; 1KGP labels) and GIAB HG001–HG007 (NIST v4.2.1 truth), run only through the inference path

Splits are by sample, so no individual appears in more than one set (`src/wes/split_run600_1000.csv`, `src/wes/train_manifest_run600.csv`, `src/wes/manifest_small_test_giab.csv`). The 1KGP labels are not independent truth and likely miss many real variants (especially indels), so GIAB is the gold-standard benchmark.

## Requirements
- Singularity/Apptainer
- Java 17+ (FASRC: `jdk` module; St. Jude: installed by the setup script)
- conda/mamba (or a Miniforge install)
- A Slurm scheduler with GPU partition access (FASRC, St. Jude), or a multi-GPU VM for the local executor (Brev)

## Outputs
WES outputs go to `params.outdir` (set per experiment profile):
```
<params.outdir>/
├── <sample_id>/                                   # per-sample stock and fine-tuned VCFs (+ .tbi)
├── training/experiment_<experiment>/checkpoints/{pre_ema,ema}/
├── engines/<model_tag>.eng                        # TensorRT engines
└── joint/<model_tag>/happy/                       # hap.py output per sample (model_tag = stock | finetuned)
    ├── <sample_id>_<model_tag>_happy_eval.summary.csv
    ├── <sample_id>_<model_tag>_happy_eval.extended.csv
    ├── <sample_id>_<model_tag>_happy_eval.roc.all.csv.gz
    └── <sample_id>_<model_tag>_roc.png
```
The hap.py folder is under `joint/` even when joint genotyping is off. The Nextflow work directory is set per cluster profile (e.g. `$DV_WORK/work_newhpc` on St. Jude). Run `src/collect_results.sh` to copy a finished run's tables, figures, model and logs into [training_evaluation_results](./training_evaluation_results/README.md).

### Interpreting `*.summary.csv`
One row per variant type (`SNP`, `INDEL`) × filter level (`ALL`, `PASS`). For accuracy assessment, use the **`PASS`** rows; these reflect DeepVariant's filtered output, matching real-world usage. Compare the `stock` and `finetuned` summaries for the same sample to assess fine-tuning's effect. Results in [training_evaluation_results](./training_evaluation_results/README.md) are pooled over samples (summed TP/FP/FN).

| Column | Meaning |
|---|---|
| `TRUTH.TOTAL` | Number of truth variants within the evaluated region |
| `TRUTH.TP` | Truth variants correctly called (true positives) |
| `TRUTH.FN` | Truth variants missed (false negatives) |
| `QUERY.FP` | Called variants not in truth (false positives) |
| `METRIC.Recall` | TP / (TP + FN): fraction of real variants found |
| `METRIC.Precision` | TP / (TP + FP): fraction of calls that are correct |
| `METRIC.F1_Score` | Harmonic mean of precision and recall |

## Troubleshooting
### Parabricks
- **"Chr chrN not found in the reference"**: `GRCh38_full.fa` has long FASTA headers (`>chr1  AC:… LN:…`). Parabricks needs a copy with headers trimmed to the name (`refs/GRCh38_pb.fa`), passed only to Parabricks steps.
- **`pbrun shuffle` exits silently after "Reading input"** on FASRC (Parabricks train 4.3.2). The pipeline has no shuffle step; if one is added, use Google's `shuffle_tfrecords_beam.py` (in `src/`) instead.
- **Flatten shard lists after `groupTuple`**: Parabricks writes sharded TFRecords, so grouped outputs are lists of lists.

### Checkpoint → Engine Conversion
- **"Cuda failure: 2" when loading a custom engine**: the engine's tensor names or batch size don't match NVIDIA's. Rename to `input_1` / `classification` and fix the batch at 128 (`ConvertOnnx`). It is not a memory problem.
- **Custom calls are one genotype everywhere / hap.py scores 0**: check, in order:
  1. Did the weights load? `tf.train.Checkpoint(model=...).restore(...).expect_partial()` silently loads nothing for the pretrained checkpoint; use `model.load_weights`. The export now fails if the last layer's weights are unchanged.
  2. Pixel scaling: Parabricks feeds already-scaled input, so the exported graph must **not** apply `(x − 128) / 128` again.
  3. `src/check_ckpt.py` and `src/check_onnx.py` test the checkpoint and ONNX model on 128–512 labelled test examples on CPU (expect ~0.95 accuracy).
- **Engines are GPU-specific**: build on the same GPU type that calls with them. FASRC `gpu_test` nodes are A100 MIG 20 GB slices; `gpu_h200` works.
- **`trtexec` / TensorRT Python hang at "Loading standard plugins"** on FASRC when loading an engine; inspect engines with `strings` instead.

### Cluster
- **Storage**: Nextflow's work directory holds every intermediate file, and `publishDir mode: 'copy'` duplicates what it publishes. Keep `workDir` on scratch and publish only small outputs to home.
- **St. Jude: no `/scratch` on compute nodes**: the base config uses node-local `/scratch` for `FetchCram`/`StreamMakeExamples`/`StreamCall`; `newhpc` sets `scratch = false`.
- **St. Jude: compute nodes only have Java 8**: `environment_setup_stjude.sh` installs Java 17 with Miniforge and sets `NXF_JAVA_HOME`.
- **St. Jude: multi-GPU training hangs or fails on H100 nodes**: `newhpc` passes `NCCL_P2P_DISABLE=1,NCCL_NVLS_ENABLE=0,NCCL_CUMEM_ENABLE=0` to `Train` and excludes a failing GPU node (`nodegpu303`).

### Evaluation + Training
- **SSL cert errors inside Singularity containers**: minimal biocontainers lacked a CA bundle; the setup scripts copy the host's bundle to `./certs/` and processes pass it via `SSL_CERT_FILE`/`CURL_CA_BUNDLE`.
- **hap.py's confident BED must be intersected to the called region**: passing the genome-wide GIAB confident BED against a region-limited VCF gives near-zero recall (everything outside the called region counts as a false negative). Always use the `IntersectConfidentBed` output.
- **hap.py version matters**: newer `hap.py`/`rtg-tools` builds (from an unpinned `mamba create`) can hit a `regex_error` crash inside `quantify`'s default `--roc-regions '*'` handling, which cannot be worked around with CLI flags. Fix: pin `hap.py=0.3.14` in the setup script.
- **RTG Tools sizes its JVM heap from total node RAM**, not the Slurm cgroup limit, causing silent OOM-kills (exit 137). Fix: the setup scripts set `RTG_MEM=20G` in the conda env's `rtg.cfg`.
- **Apache Beam's `DirectRunner` silently delegates to `PrismRunner`** (Beam ~2.59+), communicating over local gRPC; this caused "Socket closed"/`DEADLINE_EXCEEDED` failures on larger shuffles. Fix: pass `--job_server_timeout=600` to `shuffle_tfrecords_beam.py`.
- **Finding the best checkpoint**: take the highest validation F1 from the checkpoint file names (`checkpoint-<step>-<F1>-1`). `ema/checkpoint`'s `model_checkpoint_path` is the newest checkpoint, not the best (on the pilot it pointed to step 2,304, F1 0.941, instead of step 128, 0.981).
### WES
- **GLnexus drops single-sample variants with `--config DeepVariantWES`**: DeepVariant 1.10's WES model caps QUAL near 25, under that preset's allele-quality cut. On HG003 chr20 this lost 82 private SNPs (recall 0.865 instead of 0.995). Use `--config DeepVariant`. Fine-tuned models have even lower QUAL, so check QUAL before joint genotyping.
- **Empty eval BED makes hap.py score the whole genome**: a failing `bedtools` hidden behind `| sort` left `IntersectConfidentBed` with an empty BED. The process now uses `set -o pipefail` and fails on an empty output.
- **1000 Genomes label VCFs name contigs `1`, not `chr1`**: `ExtractTruth` strips `chr` from the query BED and renames contigs back with `bcftools annotate --rename-chrs`.
- **`bcftools view -s S -i 'GT="alt"'` in one command keeps sites where *any* sample is non-ref**: subset with `-s` first, then filter in a second `bcftools view` (36,530 vs 823 labels on HG00096 chr20).
- **Reading the 1000 Genomes VCFs over https with `-R` times out (exit 140)**: one remote request per target interval. Download the per-chromosome VCFs to scratch once (see [Setup](#setup)).
- **EBI downloads occasionally contain error text in place of data**: `FetchCram` checks each byte range, re-fetches and patches any `<Error><Code>` block, and runs `samtools quickcheck` on the result.

## References
- [FASRC HPC Documentation](https://docs.rc.fas.harvard.edu)
- [1000Genomes GRCh38 Reference](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/technical/reference/GRCh38_reference_genome/)
- [NIST Genome in a Bottle (GIAB)](https://www.nist.gov/programs-projects/genome-bottle)
- [NVIDIA Parabricks documentation](https://docs.nvidia.com/clara/parabricks/)
- [DeepVariant](https://github.com/google/deepvariant)
- [1000 Genomes exome alignment index (GRCh38)](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/1000genomes.exome.GRCh38DH.alignment.index)
- [1000 Genomes GRCh38 phased callset (20190312)](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20190312_biallelic_SNV_and_INDEL/)
- [1000 Genomes exome targets (GRCh38)](https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/working/20190125_coords_exon_target/)
- [Google GIAB sequencing data (WES BAMs)](https://console.cloud.google.com/storage/browser/brain-genomics-public/research/sequencing/grch38)
