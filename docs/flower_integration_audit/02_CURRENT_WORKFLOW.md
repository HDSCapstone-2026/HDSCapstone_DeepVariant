# 02 — Current workflow

## Actual execution chain

The current actively maintained DeepVariant training implementation is the centralized Nextflow workflow under `workflows/deepvariant_centralized/`. The executable chain is:

```text
User
  ↓ sbatch dv_central_nextflow.sbatch
Outer SLURM controller job
  ↓ nextflow run dv_central_pipeline.nf -resume
Nextflow controller
  ↓ executor = 'slurm'
Per-process SLURM jobs using Singularity/conda
  ↓
StreamCRAM → IndexBAM
  ↓
ExtractCohortTruth + MakeExamplesTrain
  ↓
ShuffleExamples
  ↓
Train: DeepVariant WGS checkpoint fine-tuning
  ↓
DeepVariantStock and DeepVariantFineTuned inference
  ↓
GLnexus joint genotyping
  ↓
ExtractSampleVCF + IntersectConfidentBed
  ↓
HapPyEval → ROCplot
```

The outer SLURM allocation runs the Nextflow controller; Nextflow submits the actual process tasks to SLURM using its executor. The repository does not currently have a Flower process in this chain.

## Mermaid architecture

```mermaid
flowchart TD
    U[User] --> O[sbatch dv_central_nextflow.sbatch]
    O --> NF[Nextflow controller]
    NF --> S1[StreamCRAM / IndexBAM]
    S1 --> S2[ExtractCohortTruth]
    S1 --> S3[MakeExamplesTrain]
    S2 --> S3
    S3 --> S4[ShuffleExamples / Beam DirectRunner]
    S4 --> S5[Train: fine-tune WGS checkpoint]
    S5 --> S6[DeepVariantFineTuned]
    S1 --> S7[DeepVariantStock]
    S6 --> S8[GLnexus per model tag]
    S7 --> S8
    S8 --> S9[ExtractSampleVCF]
    S1 --> S10[RegionBed / IntersectConfidentBed]
    S9 --> S11[HapPyEval]
    S10 --> S11
    S11 --> S12[ROCplot]
    S5 --> C[training/experiment_<sample>/checkpoints]
    S8 --> R[results/joint/<model_tag>]
    S11 --> R
```

## Invocation

From `workflows/deepvariant_centralized/`, the documented command is:

```bash
sbatch dv_central_nextflow.sbatch
```

The wrapper is `dv_central_nextflow.sbatch:1-27`. It requests the `test` partition, one CPU, 4 GB, and 2.5 hours for the controller, loads `jdk/26-fasrc01`, and executes `nextflow run dv_central_pipeline.nf -resume`.

Nextflow's process executor is SLURM (`nextflow.config:20-24`). Process-level queues/resources are defined in `nextflow.config:26-112`.

## Stage-by-stage trace

| Stage | Source | Inputs | Outputs | Environment/resources | Execution/error behavior |
|---|---|---|---|---|---|
| Stream CRAM | `dv_central_pipeline.nf:10-29` | Sample/region tuple, GRCh38 reference and FAI | Region BAM | Samtools container; default Nextflow process settings | One task per sample/region; shell failure propagates to Nextflow. |
| Index BAM | `:31-46` | BAM | BAI | Default Samtools container | Synchronous task; failure stops dependent tasks. |
| Extract cohort truth | `:48-66` | Sample/region | Per-sample truth VCF + TBI | BCFtools container, `serial_requeue`, 2 CPU, 8 GB, 20 min | Streams the 3202-sample cohort VCF from S3 through `bcftools`; no retry policy is explicitly configured. |
| Make examples | `:68-99` | BAM/BAI, truth VCF/TBI, reference, confident BED, example-info template | Training TFRecord and `example_info.json` | DeepVariant GPU image, `serial_requeue`, 4 CPU, 16 GB, 45 min | Calls `make_examples --mode=training`; no GPU resource is requested for this process. |
| Shuffle examples | `:101-128` | TFRecords and example info | Sharded shuffled TFRecords, dataset config pbtxt | Host conda `dv_shuffle`, 4 CPU, 32 GB, 1 h | Apache Beam DirectRunner with one worker and 600 s job-server timeout. |
| Train/fine-tune | `:130-172` | Train/tune TFRecords and pbtxt, DV config, pretrained checkpoint index/data | `checkpoints/` under published experiment directory | DeepVariant GPU image, `--nv`, GPU queue, A100 80 GB, 16 CPU, 200 GB, 24 h | Calls `/opt/deepvariant/bin/train` with `--config.init_checkpoint`; Nextflow `-resume` can reuse completed tasks. |
| Stock inference | `:174-203` | BAM/BAI, reference | Stock VCF/gVCF + indexes | DeepVariant GPU image, A100 40 GB, 4 CPU, 16 GB, 1 h | Calls `run_deepvariant --model_type=WGS`. |
| Fine-tuned inference | `:205-240` | BAM/BAI, reference, Train checkpoint directory | Fine-tuned VCF/gVCF + indexes | DeepVariant GPU image, A100 40 GB, 4 CPU, 16 GB, 1 h | Reads `ema/checkpoint`, resolves the current EMA prefix, and calls `run_deepvariant --customized_model`. |
| GLnexus | `:242-257` | Model-tagged gVCF group | `joint_<model_tag>.bcf` | GLnexus 1.4.3 container, `serial_requeue`, 2 CPU, 8 GB, 20 min | One joint callset per model tag and region. |
| Extract sample VCF | `:259-275` | Joint BCF and sample ID | Single-sample VCF/TBI | BCFtools container, 1 CPU, 4 GB, 10 min | Extracts evaluation sample columns. |
| Confident-region intersection | `:277-310` | Region and GIAB confident BED | Region-specific confident BED | Bedtools container, 1 CPU, 4 GB, 15 min | Creates an evaluation BED limited to called region. |
| Hap.py evaluation | `:312-342` | Truth VCF, query VCF, BED, GRCh38 reference/FAI | Summary, extended metrics, annotated VCF, ROC CSV | Host `happy_eval`, 8 CPU, 32 GB, 30 min | Runs vcfeval engine; metrics are output artifacts, not a Flower return schema. |
| ROC plot | `:344-363` | Hap.py ROC CSV and plotting script | PNG | Host `happy_eval` | Runs after Hap.py output. |

Nextflow process failures are visible in task logs and prevent dependent processes. The configuration sets no explicit `errorStrategy`, `maxRetries`, job polling API, or federated-round recovery behavior. `-resume` is the only documented workflow-level recovery mechanism (`dv_central_nextflow.sbatch:27`).

## Training versus inference versus fine-tuning

### Supervised training/fine-tuning

`MakeExamplesTrain` creates labeled examples from CRAM-derived BAMs and 1000 Genomes truth VCFs (`:68-99`). `ShuffleExamples` produces the dataset descriptors (`:101-128`). `Train` starts from the bundled WGS checkpoint and updates model weights using DeepVariant's `train` binary (`:130-172`). This is supervised fine-tuning, not training from random initialization.

### Inference/variant calling

`DeepVariantStock` calls variants with the stock WGS model (`:174-203`). `DeepVariantFineTuned` calls variants with the EMA checkpoint produced by `Train` (`:205-240`). Variant calling itself does not update weights.

### Joint genotyping and evaluation

GLnexus merges gVCFs (`:242-257`), and Hap.py compares extracted calls against GIAB truth (`:259-342`). Neither stage trains or updates a model.

## Current data scope

The checked-in `src/train_manifest.csv` contains one sample (`NA12878`) and train/tune/test genomic regions. The checked-in `src/manifest.csv` contains six samples for the chr20 smoke region. Therefore, the current workflow is not yet a five-silo training workflow. The five population-enriched silo assignment file is metadata only and is not consumed by this Nextflow pipeline.

## Current checkpoint flow

The pretrained files are staged from `checkpoints/wgs_pretrained/` (`:419-421`). `Train` receives the checkpoint index and data file and initializes through `--config.init_checkpoint` (`:145-169`). `DeepVariantFineTuned` resolves the best/current EMA checkpoint from `ema/checkpoint` (`:225-231`). No component exports those TensorFlow variables into Flower's parameter representation or atomically registers a global round checkpoint.

There is a verified setup inconsistency: `environment_setup.sh:159-168` does not close its checkpoint `if` blocks, and it does not download the checkpoint data shard required by `dv_central_pipeline.nf:421`. Therefore, the documented fresh setup is not currently sufficient evidence that the centralized workflow can start from a clean checkout. This is independent of Flower and should be fixed first.
