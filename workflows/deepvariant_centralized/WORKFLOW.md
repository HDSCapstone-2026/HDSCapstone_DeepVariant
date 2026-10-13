# How `dv_central_pipeline.nf` works

This walks through the pipeline in the order data flows through it: what each step takes in, what it produces, and why it is built that way. For setup and running, see [README.md](./README.md).

## The big picture

```
manifest.csv ───────────┐                    train_manifest.csv
(calling + evaluation)  │                    (training examples)
                        ▼                            │
              StreamCRAM → IndexBAM ◄────────────────┘
                        │                            │
                        │                  ExtractTruth (labels)
                        │                            │
                        │                   Pb_MakeExamples
                        │                            │
                        │                   ShuffleExamples
                        │                            │
                        │                         Train ──► fine-tuned checkpoint
                        │                                         │
                        │        pretrained checkpoint (optional) │
                        │                    └──────┬─────────────┘
                        │      ExportSavedModel → ConvertOnnx → BuildPbEngine
                        │                           │ engines
                        ▼                           ▼
              Pb_DeepVariantStock         Pb_DeepVariantCustom
                 (tag: stock)        (tags: finetuned, converted_stock)
                        └─────────────┬─────────────┘
                                   GLnexus  (one joint VCF per tag)
                                      │
                               ExtractSampleVCF  (GIAB samples only)
                                      │
             RegionBed → IntersectConfidentBed (per-sample GIAB BED)
                                      │
                                 HapPyEval → ROCplot
```

There are three branches:
- **Training** turns GIAB (or 1000 Genomes) reads plus truth labels into a fine-tuned checkpoint.
- **Conversion** turns a checkpoint into an engine Parabricks can run.
- **Calling and evaluation** runs every model on the same reads, joint-genotypes the cohort, and scores the GIAB samples against their truth.

Every result carries a **`model_tag`** (`stock`, `finetuned`, `converted_stock`). Because the tag travels with the data, the models' outputs never collide, and every downstream step runs once per model automatically.

## Inputs

| Input | Where | What it controls |
|---|---|---|
| `manifest.csv` | `params.samples` | `sample,region` to call. All samples form the 1KGP cohort; GIAB IDs (`HG001`–`HG007`) are also evaluated. |
| `train_manifest.csv` | `params.training_samples` | `sample,region,split` rows that become training (`train`), checkpoint-selection (`tune`) and held-out (`test`) examples. |
| GIAB truth | `params.giab_truth_dir/HG00X/` | NIST v4.2.1 benchmark VCF (labels and evaluation truth) and high-confidence BED (test only). |
| Callable regions BED | `params.training_confident_bed` | Where training examples are drawn from; pulled from the GATK Resource Bundle. |
| Reference | `params.ref_path`, `params.pb_ref_path` | Full GRCh38, plus a header-trimmed copy (Parabricks requirement). |
| Pretrained checkpoint | `checkpoints/wgs_pretrained/` | Starting point for fine-tuning and source of `converted_stock`. |

## 1. Getting reads: `StreamCRAM` → `IndexBAM`

The CRAMs are 40–50 GB each, too big to download per sample. `samtools view -T <ref> <url> <region>` uses the CRAM's `.crai` index to fetch only the bytes covering the region.

The bucket is chosen by sample ID. Names matching `HG00[1-7]` come from the GIAB folder (`params.giab_cram_base`); everything else, like `HG00096`, from the 1000 Genomes folder (`params.cram_base`). The two manifests are merged and de-duplicated first, so a sample/region used for both training and calling is streamed once.

**Output:** `(sample, region, bam, bai)`.

## 2. Training branch

### `ExtractTruth`
Produces the labels make_examples needs, for each training sample and region:
- **GIAB samples:** the NIST benchmark VCF, cut to the region.
- **1000 Genomes samples:** that sample's genotypes from the DRAGEN 3,202-sample cohort VCF, streamed from S3 and normalised. These are DRAGEN's calls, not independent truth, so GIAB samples give cleaner labels.
- **BED:** the hg38 callable-regions BED, cut to the region's chromosome. Training uses callable regions by design; GIAB's stricter high-confidence BED is kept for evaluation.

### `Pb_MakeExamples`
Runs `pbrun make_examples` in training mode on the GPU. For every candidate variant it builds a 100 × 221 × 7 "pileup image" (reads × positions × channels: base, base quality, mapping quality, strand, read-supports-variant, differs-from-reference, insert size) and attaches the true genotype from the truth VCF as the label (0 = hom-ref, 1 = het, 2 = hom-alt).

- Parabricks writes **sharded** output (`*.tfrecord-0000N-of-0000M.gz`), one file per GPU stream.
- It needs the header-trimmed reference, and its BED may only contain the `-L` contig. Both cause "Chr … not found in the reference" otherwise.
- `example_info.json` (image shape and channel list) is passed along so the trainer knows the input format.

**Output:** `(sample, split, [shards], example_info)`, per region.

### `ShuffleExamples`
Regions are grouped per `(sample, split)` with `groupTuple` (then `.flatten()`ed, since each region already produced a list of shards). Google's `shuffle_tfrecords_beam.py` mixes all examples of a split, so training batches aren't dominated by one region, and writes a `.dataset_config.pbtxt` with the example count. 

*NOTE: Parabricks' own `pbrun shuffle` exits silently on FASRC, so this step uses Google's script.*

### `Train`
Google DeepVariant's `train` binary fine-tunes the pretrained WGS checkpoint (`--config.init_checkpoint`) on the `train` split. It scores the `tune` split periodically and keeps the best checkpoint by exponential moving average (EMA) weights. Settings: `wgs` config, learning rate 0.0001, batch size 1024. The `test` split is never used for training.

**Output:** a checkpoint directory (`ema/` holds the weights used for calling).

## 3. Conversion branch: checkpoint → Parabricks engine

Parabricks can only run models as **TensorRT engines**: compiled, GPU-specific programs. Training produces a TensorFlow checkpoint, which holds only weights. Three steps bridge the gap. With `params.validate_pb_conversion = true`, the same steps also convert the *pretrained* checkpoint (tag `converted_stock`) as a control.

### `ExportSavedModel` (DeepVariant container)
`src/export_savedmodel.py` rebuilds DeepVariant's InceptionV3 network with DeepVariant's own code and loads the checkpoint into it with `model.load_weights`. It checks that the last layer's weights actually changed, so the step fails instead of exporting an untrained network. It then saves a SavedModel: weights plus computation, in a format tf2onnx can read.

The exported graph takes pixel values exactly as Parabricks passes them and applies no extra scaling. Parabricks already scales the pixels before the engine sees them, so scaling again would make the model predict hom-ref everywhere.

### `ConvertOnnx` (`dv_onnx` conda env)
`tf2onnx` converts the SavedModel to ONNX, a portable model format. It also:
- **renames** the input and output tensors to `input_1` and `classification`, the names in NVIDIA's own engine, because Parabricks looks them up by name;
- **fixes the batch size at 128**, again matching NVIDIA's engine.

Without these, Parabricks fails with "Cuda failure: 2" when loading the engine.

### `BuildPbEngine` (TensorRT 10.14 container, GPU)
`trtexec` compiles the ONNX model into a `.eng` file. Two constraints:
- **TensorRT version must match Parabricks** (10.14 for Parabricks 4.7.1), checked at the start of the step.
- **An engine only runs on the GPU type it was built on**, so this step runs on the same partition as the calling step (`gpu_h200`).

**Output:** `(model_tag, engine)`.

## 4. Calling

Both steps run on every `(sample, region)` in `manifest.csv`, using the trimmed reference.

- **`Pb_DeepVariantStock`**: `pbrun deepvariant` with NVIDIA's bundled pretrained engine. Tag `stock`.
- **`Pb_DeepVariantCustom`**: the same command with `--pb-model-file <engine>`, once per engine (`finetuned`, and `converted_stock` when validating). `--disable-small-model` makes every site go through the large model, because Parabricks otherwise calls easy sites with a separate small model that wasn't fine-tuned.

Both use `--gvcf`, which writes a gVCF (every position, including confident reference calls, needed by GLnexus) and a plain VCF.

**Output:** `(model_tag, sample, region, vcf, gvcf)`.

### Why `converted_stock` matters
`stock` and `converted_stock` are the same pretrained weights reaching Parabricks by two routes: NVIDIA's conversion and ours. If their hap.py scores match, our conversion is faithful, and any difference between `stock` and `finetuned` comes from fine-tuning alone. On HG001 chr20:1–2 Mb they matched exactly.

## 5. Joint genotyping: `GLnexus` → `ExtractSampleVCF`

gVCFs are grouped by `(model_tag, region)`, and GLnexus (`DeepVariantWGS` config) merges each group into one cohort BCF. Joint genotyping uses evidence from every sample at each site, so the non-GIAB samples contribute population information even though they are never scored. `ExtractSampleVCF` then pulls each GIAB sample's column back out with `bcftools view -s`.

## 6. Evaluation

- **`RegionBed` → `IntersectConfidentBed`**: for each GIAB sample, cuts its own high-confidence BED down to the evaluated region. Without this, hap.py counts every truth variant outside the region as missed and recall collapses.
- **`HapPyEval`**: hap.py with the vcfeval engine compares the extracted VCF against that sample's truth VCF inside the restricted BED, once per model tag.
- **`ROCplot`**: draws precision against recall across quality thresholds from hap.py's ROC table.

Results land in `results/joint/<model_tag>/happy/`. Comparing the `PASS` rows of `stock` and `finetuned` for the same sample is the main result.

## Where files end up

Nextflow runs every task in its own folder under `workDir`, which is on netscratch (`params.scratch/work`). `publishDir` copies selected outputs out of it:
- **Home (small, kept):** per-sample VCFs, hap.py results, ROC plots, engines.
- **Scratch (large, temporary):** gVCFs, joint BCFs, training checkpoints.
- **Not published:** TFRecords and shuffled examples, which only feed the next step.

`-resume` reuses any task whose inputs and script are unchanged, so editing one step re-runs only that step and everything downstream of it.
