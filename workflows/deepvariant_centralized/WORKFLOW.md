# How `dv_wes_pipeline.nf` works

This walks through the pipeline in the order data flows through it: what each step takes in, what it produces, and why it is built that way. For setup, profiles and running, see [README.md](./README.md).

## The big picture

```
train_manifest (train + tune)            manifest (test: 1KGP + GIAB)
            │                                        │
            └──────────────┬─────────────────────────┘
                           ▼
                RegionBed (target BED per sample)
                           │
                FetchCram (download once, keep on-target reads)
                           │
         ┌─────────────────┴───────────────────────┐
         ▼ training samples                        ▼ test samples
 ExtractTruth (labels) ─► StreamMakeExamples        │
                           │                       │
                     CountExamples                 │
                           │                       │
   pretrained WES ─────► Train ─► fine-tuned checkpoint
   checkpoint              │                       │
         ExportSavedModel → ConvertOnnx → BuildPbEngine
                           │ engine                │
                           └──────────► StreamCall (stock + fine-tuned)
                                                   │
                       [GLnexus → ExtractSampleVCF, only if joint_genotype]
                                                   │
                   IntersectConfidentBed (per-sample evaluation BED)
                                                   │
                                     HapPyEval → ROCplot
```

There are three branches:
- **Training** turns 1KGP exome reads plus 1KGP labels into a fine-tuned checkpoint.
- **Conversion** turns that checkpoint into an engine Parabricks can run.
- **Calling and evaluation** calls every test sample with the stock and fine-tuned models and scores both: GIAB samples against NIST truth, 1KGP test samples against their 1KGP labels.

Every result carries a **`model_tag`** (`stock` or `finetuned`). Because the tag travels with the data, the two models' outputs never collide, and every downstream step runs once per model automatically.

## Inputs

All paths are set by the cluster profile (`wes_cohort`, `brev_full`, `newhpc`); the experiment profile picks the manifests, schedule and output folder. See the profile table in the [README](./README.md#running).

| Input | Where | What it controls |
|---|---|---|
| Test manifest | `params.samples` | `sample,region` rows to call and score. GIAB IDs (`HG001`–`HG007`) are scored against GIAB truth; all others against 1KGP labels. `region` is `exome` for whole-exome runs. |
| Training manifest | `params.training_samples` | `sample,region,split` rows; `train` rows are optimized on, `tune` rows select the checkpoint. |
| 1KGP exome CRAM table | `params.kg_exome_map` | Sample ID → EBI exome CRAM URL. |
| GIAB exome BAMs | `params.giab_bam_base`, `params.giab_bam_suffix` | Google's GIAB Agilent 100x exome BAMs. |
| Capture targets | `params.capture_bed` | Agilent targets; every step is restricted to these. |
| 1KGP exome targets | `params.kg_exome_bed` | Where 1KGP labels are taken from and where 1KGP test samples are scored. |
| 1KGP labels | `params.kg_label_pattern` | Per-chromosome 1KGP GRCh38 phased callset (`20190312_biallelic_SNV_and_INDEL`) on scratch. |
| GIAB truth | `params.giab_truth_dir/HG00X/` | NIST v4.2.1 benchmark VCF and high-confidence BED (evaluation only). |
| Reference | `params.ref_path`, `params.pb_ref_path` | Full GRCh38, plus a header-trimmed copy (Parabricks requirement). |
| Pretrained checkpoint | `params.ckpt_dir` | Official DeepVariant 1.10 WES checkpoint and its `model.example_info.json`. |

## 1. Getting reads: `RegionBed` → `FetchCram`

**`RegionBed`** builds each sample's target BED: for `region = exome`, the capture targets on chr1–22, sorted and merged; for a window such as `chr20` or `chr1:1000-2000`, the targets inside it. The step fails if the result is empty.

**`FetchCram`** downloads each sample once, whether it is used for training or testing. The URL is chosen by sample ID: names matching `HG00[1-7]` come from the GIAB exome BAMs, everything else from the EBI CRAM listed in `kg_exome_map`.
- The file is fetched as 8 byte ranges in parallel, and each part is checked against its expected size.
- EBI occasionally returns a short `<Error><Code>…` message in place of real data while keeping the size. Each part is scanned for that text, and the surrounding 1 MB is re-fetched and patched in place.
- `samtools view -L <targets>` keeps only on-target reads (`<sample>.target.cram`), and `samtools quickcheck` confirms the result decodes. The full download is deleted; only the target CRAM moves on.

CRAMs fetched on another machine can be reused with `params.predownloaded_crams` (a folder of `<sample>.target.cram` + `.crai`); those samples skip `FetchCram`. `download_only.nf` runs just this step, e.g. on a CPU node before training.

**Output:** `(sample, target_cram, crai)`.

## 2. Training branch

### `ExtractTruth`
Produces the labels make_examples needs, for each training sample and each 1KGP test sample:
- **Labels:** that sample's genotypes from the 1KGP GRCh38 phased callset, restricted to the 1KGP exome targets, PASS (or unfiltered) SNPs and indels with a non-reference genotype. These are 1KGP's calls, not independent truth.
- **Confident BED:** the 1KGP exome targets on chr1–22. Sites inside this BED and absent from the labels are treated as hom-ref.
- The label VCFs name contigs `1`, not `chr1`, so the step queries without the prefix and renames contigs back with `bcftools annotate --rename-chrs`. Subsetting to the sample (`-s`) and filtering for alt genotypes are separate `bcftools view` calls, because a single call keeps sites where *any* sample is non-ref.
- The step fails if a sample ends up with no labels.

GIAB samples are test-only in the current manifests, so they never go through this step; their truth comes straight from `giab_truth_dir` at evaluation.

### `StreamMakeExamples`
Converts the target CRAM to BAM on local disk and runs `pbrun make_examples` (Parabricks `deepvariant_train` 4.3.2) in training mode on one GPU. For every candidate variant it builds a 100 × 221 × 7 "pileup image" (reads × positions × channels: base, base quality, mapping quality, strand, read-supports-variant, differs-from-reference, insert size) and attaches the label genotype (0 = hom-ref, 1 = het, 2 = hom-alt).

- It runs with `--interval-file <targets>`, `--use-wes-model` and the header-trimmed reference.
- `example_info.json` from the WES checkpoint is passed in, so the examples match the input format the pretrained model expects.
- Parabricks writes **sharded** output (`<sample>_<split>.tfrecord-0000N-of-0000M.gz`). Every shard is checked with `gzip -t` so a truncated shard fails the task instead of being saved silently.
- The BAM and the sample's target CRAM are deleted afterwards to save disk. To restart without regenerating, point `params.premade_examples` (or `params.extra_train_examples`) at a folder of finished shards; those sample/split pairs are skipped.

**Output:** `(sample, split, [shards], example_info)`.

### `CountExamples`
Groups all shards per split (`train`, `tune`) and counts the examples by reading the TFRecord framing directly, in parallel across shards. It writes the `<split>.dataset_config.pbtxt` (path glob + `num_examples`) that `Train` needs. There is no separate shuffle step in the WES pipeline; `Train` reads every shard of a split through that glob.

### `Train`
Google DeepVariant's trainer (DeepVariant 1.10 GPU container) fine-tunes the pretrained WES checkpoint (`--config.init_checkpoint`) on the `train` split with the `exome` config, through the wrapper `src/train_frozen.py`:
- **Freezing:** every layer up to and including `params.freeze_through` is frozen (`mixed10` = classifier head only, 6,147 trainable parameters; `mixed9` = last Inception block + head; `none` = all layers). Frozen BatchNorm layers also stop updating their statistics, and the EMA copy of the model keeps the same frozen layers.
- **Warmup:** `--warmup_start_lr` sets the learning rate at step 0 of the linear warmup (DeepVariant's default is `learning_rate / 10`).
- **Schedule:** batch size 1024, SGD with momentum, peak learning rate `params.learning_rate` (1e-4), `params.warmup_steps`, then exponential decay by `params.lr_decay_rate` every `params.lr_epochs_per_decay` epochs, for `params.num_epochs` epochs.
- The `tune` split is scored every `params.tune_every_steps` steps, and checkpoints are saved under `checkpoints/ema/` named `checkpoint-<step>-<tune metric>-1`.

**Output:** a checkpoint directory (`pre_ema/` raw weights, `ema/` exponential moving average weights used for calling), published to `<outdir>/training/experiment_<experiment>/`.

## 3. Conversion branch: checkpoint → Parabricks engine

Parabricks can only run models as **TensorRT engines**: compiled, GPU-specific programs. Training produces a TensorFlow checkpoint, which holds only weights. Three steps bridge the gap.

### `ExportSavedModel` (DeepVariant container)
Picks the EMA checkpoint with the **best tune metric** (parsed from the checkpoint file names), then `src/export_savedmodel.py` rebuilds DeepVariant's InceptionV3 network with DeepVariant's own code and loads the checkpoint into it with `model.load_weights`. It checks that the last layer's weights actually changed, so the step fails instead of exporting an untrained network. It then saves a SavedModel: weights plus computation, in a format tf2onnx can read.

The exported graph takes pixel values exactly as Parabricks passes them and applies no extra scaling. Parabricks already scales the pixels before the engine sees them, so scaling again would make the model predict hom-ref everywhere.

### `ConvertOnnx` (`dv_onnx` conda env)
`tf2onnx` converts the SavedModel to ONNX, a portable model format. It also:
- **renames** the input and output tensors to `input_1` and `classification`, the names in NVIDIA's own engine, because Parabricks looks them up by name;
- **fixes the batch size at 128**, again matching NVIDIA's engine.

Without these, Parabricks fails with "Cuda failure: 2" when loading the engine.

### `BuildPbEngine` (TensorRT 10.14 container, GPU)
`trtexec` compiles the ONNX model into a `.eng` file. Two constraints:
- **TensorRT version must match Parabricks** (10.14 for Parabricks 4.7.1), checked at the start of the step.
- **An engine only runs on the GPU type it was built on**, so this step runs on the same GPU type as `StreamCall` (set per cluster profile).

**Output:** `(model_tag, engine)`, published to `<outdir>/engines/`.

## 4. Calling: `StreamCall`

One task per test sample converts its target CRAM to a local BAM and runs `pbrun deepvariant` (Parabricks 4.7.1) twice on the same reads, with `--interval-file <targets>`, `--use-wes-model` and `--gvcf`:
- **`stock`**: NVIDIA's bundled pretrained WES engine.
- **`finetuned`**: the same command with `--pb-model-file <engine>` and one stream per GPU (the converted engine needs more GPU memory).

Both use `--disable-small-model`, so every site goes through the large model; Parabricks otherwise calls easy sites with a separate small model that wasn't fine-tuned. Running both models in one task means each sample is converted once and both calls see identical input.

On a multi-GPU VM without Slurm (Brev), tasks claim a free GPU with a lock file (`params.use_gpu_lock`); under Slurm each task gets its own GPU from the scheduler.

**Output:** stock and fine-tuned VCFs (published to `<outdir>/<sample>/`) and gVCFs (kept in the work directory for joint genotyping).

## 5. Joint genotyping (optional): `GLnexus` → `ExtractSampleVCF`

Fine-tuned models have much lower QUAL (median ~10), and even the `DeepVariant` preset discards many of their calls; use `DeepVariant_unfiltered` or recalibrate QUAL before joint genotyping fine-tuned VCFs.

## 6. Evaluation

- **`IntersectConfidentBed`**: for each test sample, intersects its target BED with the evaluation BED: the sample's GIAB high-confidence BED (the `_noinconsistent` version when NIST provides one) for GIAB samples, or the 1KGP exome BED for 1KGP samples. Without this, hap.py counts every truth variant outside the called targets as missed and recall collapses. The step fails on an empty result, because an empty BED makes hap.py score the whole genome.
- **`HapPyEval`**: hap.py 0.3.14 with the vcfeval engine compares each VCF against the sample's truth (GIAB NIST v4.2.1, or the 1KGP labels from `ExtractTruth`) inside that BED, once per model tag.
- **`ROCplot`**: draws precision against recall across quality thresholds from hap.py's ROC table.

Results land in `<outdir>/joint/<model_tag>/happy/` (the folder is named `joint` even when joint genotyping is off). Comparing `stock` and `finetuned` for the same samples is the main result. `src/collect_results.sh` gathers a finished run's tables, figures, model and logs into `training_evaluation_results/<label>/`, and `training_evaluation_results/compare_runs.py` pools hap.py counts over samples and compares runs.

The 1KGP labels are not independent truth (they likely miss many real variants, especially indels), so GIAB is the gold-standard benchmark; the 1KGP scores measure agreement with the labels the model was trained on.

## Where files end up

Nextflow runs every task in its own folder under `workDir`, which is on scratch (set per cluster profile). `publishDir` copies selected outputs to `params.outdir`:
- **Published:** per-sample stock and fine-tuned VCFs, training checkpoints, TensorRT engines, hap.py results and ROC plots.
- **Work directory only:** target CRAMs, TFRecord examples, dataset configs, gVCFs.

`-resume` reuses any task whose inputs and script are unchanged, so editing one step re-runs only that step and everything downstream of it.

`dv_wes_pipeline.nf` also still defines processes from an earlier region-streaming version of the pipeline (`StreamCRAM`, `IndexBAM`, `Pb_MakeExamples`, `ShuffleExamples`, `Pb_Shuffle`, `Pb_DeepVariantStock`, `Pb_DeepVariantCustom`, `DeepVariantFineTuned`, `ExtractCohortTruth`); its workflow does not call them.
