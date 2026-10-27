# Federated WES DeepVariant with Flower and FedProx

## Readiness

The repository now contains a site-scoped Flower client dispatch, a DeepVariant
1.10 training-loop patch that adds the FedProx term before gradient calculation,
weighted server aggregation, isolated attempt storage, and a server controller
that can generate model calls and run hap.py. The selected pilot is five sites
(`AFR`, `AMR`, `EAS`, `EUR`, `SAS`), two rounds, with the centralized WGS
training settings below and `mu=0.01` as an explicit pilot choice.

The workflow is still **not ready for a real federation run**. The config keeps
both execution gates closed because the model tensor/EMA contract and the WES
manifests have not been staged and validated on Cannon. The FedProx patch is
source-pinned and fails closed on unexpected DeepVariant source, but its exact
container patch application, `mu=0` comparison, and optimizer-step evidence
have not been run on Cannon. Do not change either gate status to `validated`
without those artifacts.

## Pinned software and starting model

These tags match the centralized setup in
[`environment_setup.sh`](../deepvariant_centralized/environment_setup.sh):

| Role | Image |
|---|---|
| Parabricks make-examples/training data preparation | `nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1` |
| DeepVariant training and model reconstruction | `google/deepvariant:1.10.0-gpu` |
| Parabricks calling | `nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1` |

`deepvariant_train:4.3.2-1` is used to make and shuffle training examples; it is
not a DeepVariant model checkpoint. Initialize from the centralized WGS
checkpoint at `workflows/deepvariant_centralized/checkpoints/wgs_pretrained/`
after that directory is staged to each approved site root. The central
Nextflow command sets the WGS config, learning rate `0.0001`, and batch size
`1024`; the shipped DV WGS config supplies its epoch count, SGD/momentum,
learning-rate schedule, and EMA defaults. The pilot config records the
corresponding `10` epochs, SGD momentum `0.9`, and EMA momentum `0.99`. FedProx
`mu=0.01` is not a centralized default.

Container tags are recorded for reproducibility; before opening the checkpoint
gate, also record the resolved image digests and hashes of `dv_config.py` and
`example_info.json` in the checkpoint schema.

The centralized `environment_setup.sh` used to stop at the checkpoint index
and had two unterminated `if` blocks. It now uses valid Bash assignments,
downloads the WGS checkpoint data shard as well as the index, and downloads
each file through a temporary path before renaming it into place. The seed
checkpoint is still the centralized WGS model, not a WES pretrained model.

Keep the centralized reference split: `samtools`, TensorFlow DeepVariant, and
hap.py use the full GRCh38 FASTA; Parabricks `make_examples` and calling use
the matching header-trimmed `GRCh38_pb.fa`. Each site example config has both
paths. The GPU jobs use the centralized Cannon A100 queue/resource request.

## WES cohort that can be staged before the Cannon job

The practical public-data candidate is:

1. **Client reads:** 1000 Genomes Phase 3 exome alignments. IGSR reports
   2,692 exome samples realigned to GRCh38 and publishes the CRAMs and index in
   the 1000 Genomes Project collection. Select only samples also present in the
   matched high-coverage WGS callset and resolve per-sample library/target
   metadata. Use the original Phase 3 panel as the candidate pool, then remove
   related samples/families with the repository audit rather than assuming the
   panel is unrelated. Assign the audited samples to the five silos.
   Stage only the selected CRAMs and indexes to their site roots. Start from the IGSR
   [GRCh38 1000 Genomes collection](https://www.internationalgenome.org/data-portal/data-collection/1000genomes/)
   and its [Phase 3 alignment index announcement](https://www.internationalgenome.org/announcements/official-release-phase3-alignment-data-available-2013-05-25/).
   IGSR's later [GRCh38 alignment release](https://www.internationalgenome.org/announcements/grch38-alignments-exome-and-high-coverage-1000-genomes-data-2015-12-16/)
   documents GRCh38 realignment of the exome libraries.
2. **Client labels:** use matched 30x high-coverage WGS call data for the same
   individuals where available, restricted to the WES target and callable
   regions, as training labels. IGSR publishes NYGC 30x genotype VCFs with
   sample genotypes and GRCh38 alignments in its [30x GRCh38 collection](https://www.internationalgenome.org/data-portal/data-collection/1000genomes_30x/);
   extract the matched sample from the multi-sample VCF before making per-sample
   labels. IGSR describes 3,202 high-coverage GRCh38
   alignments, including 698 related samples added to the original 2,504; do
   not silently treat the expanded set as unrelated. These callset genotypes
   are training labels, not benchmark truth.
   Exclude any sample without a documented sample match, reference, callable
   mask, and family audit.
3. **Capture metadata:** Phase 3 exomes came from multiple centers and capture
   technologies. Do not assign one kit to the entire cohort. Resolve each
   sample/read group to its capture kit, target BED, and reference version from
   the IGSR alignment/sequence metadata and the source study; retain kit and
   target BED in every manifest row. Exclude rows whose kit or target cannot be
   established. IGSR explains that the capture technology is not uniform across
   its collections and that the alignment indexes carry per-file metadata.
4. **Locked test candidate:** use the public GIAB HG001 TruSeq Exome alignment
   (`NIST-hg001-7001-ready.bam`) and its `TruSeq_exome_targeted_regions.hg19.bed`
   target file from the GIAB data index. That alignment is GRCh37: recover and
   realign its reads against the exact centralized GRCh38 reference, and lift
   the kit target intervals to GRCh38 with a pinned chain file before use. Pair
   it with the existing GRCh38 HG001 benchmark VCF/BED from the centralized
   setup. Intersect the validated target BED with the GIAB benchmark BED and
   call only that intersection. The GIAB FAQ supports exome benchmarking
   with region restriction, while cautioning that difficult coding variants are
   sparse and confidence intervals matter. Keep HG001 out of every client
   manifest. If a staged HG001 exome alignment is not GRCh38-compatible, align
   its public reads to the centralized GRCh38 reference before creating the
   locked row.

Sources: IGSR [data access](https://www.internationalgenome.org/data/),
[sample/file lookup](https://www.internationalgenome.org/faq/where-can-i-find-a-list-of-the-sequencing-and-analysis-done-for-each-individual/),
[capture and alignment metadata](https://www.internationalgenome.org/category/alignment/),
the GIAB [sequence-data index](https://github.com/genome-in-a-bottle/giab_data_indexes),
and NIST [GIAB exome guidance](https://www.nist.gov/programs-projects/faqs-genome-bottle).

This is a **cohort acquisition plan**, not a claim that the data are already
staged or that manifests have passed audit. Before running, create immutable
source inventories with public accession/URL, checksum, sample, population,
read group, capture kit, target BED, reference, labels, and index. Then build
and validate the silo assignments and four role-specific manifests. The
checked-in centralized manifests are WGS-style and must not be reused as WES.
The existing silo builder emits logical silo IDs such as `silo_AFR`; the WES
manifest validator now normalizes that established prefix when checking the
Flower site IDs `AFR` through `SAS`.

## Pilot settings

`config/federation.yaml` records the requested pilot: five silos, two rounds,
five-client quorum, fail-round behavior, centralized training values, and
`mu=0.01`. It uses the testing profile with unbounded scheduler waits. Operators
can manually stop a run; pending jobs are not cancelled by a deadline. The
production profile requires finite deadlines.

The canonical pilot hash excludes only the evidence status fields
`checkpoint.gate_status` and `training.fedprox_hook_status`. Promoting a gate
therefore does not change the model's experiment/config identity; pilot
parameters, images, data manifest version, timeouts, and storage remain hashed.

## What the workflow does

- The Flower server binds each registered proxy identity to one configured
  site. Fit messages carry tensors and scalar settings; they do not carry file
  paths.
- The site client validates its own manifest, checkpoint, image paths, and
  allowlists, creates a fresh `rounds/<round>/attempts/<attempt>` directory,
  then launches the separate Nextflow pipeline.
- Example shuffling uses DeepVariant r1.10's Google Beam script through the
  configured `dv_shuffle` interpreter, matching the centralized Cannon path;
  it does not use Parabricks `pbrun shuffle`.
- The DeepVariant 1.10 patch snapshots the round-start trainable variables and
  adds `(mu/2) * sum((w - w_t)^2)` to the loss inside the training gradient
  tape on every optimizer step. The source-anchor mismatch causes the patch to
  fail; it never falls back to the ordinary train CLI.
- Flower accepts only attested, schema-matching updates and computes
  example-count-weighted mean parameters. It commits each model under a new
  content-derived ID after the configured checkpoint validator succeeds.
- `infer_global_checkpoint.py` reconstructs a committed model, generates
  Parabricks calls from the server-owned benchmark CRAMs, and invokes the
  existing hap.py/vcfeval controller. The test milestone runs only after the
  final round.

## Remaining gates before the pilot

1. Stage the Phase 3 exome candidates and the GIAB WES benchmark on Cannon;
   verify reference/index compatibility, capture kit and target BED, callable
   masks, relatedness, sample membership, and disjoint roles. Run the manifest
   validator for each site and for the server benchmark.
2. On Cannon, create the checkpoint schema from the actual staged WGS
   checkpoint and pinned container using `scripts/draft_checkpoint_schema.py`.
   The command sequence below makes a non-aggregatable candidate, validates
   the actual tensor reconstruction/restore/inference, and promotes it only
   when the image, config, reference-example metadata, and checkpoint hashes
   match. The bundle contract supports
   trainable weights, non-trainable model state, and paired EMA inference
   weights. FedProx penalizes only the schema-listed trainable weights; the
   server averages each approved state class by eligible example count.
   **The mapping from the actual TensorFlow checkpoint to these DeepVariant
   variables, plus restore and EMA inference, is not yet proven on the pinned
   container**, so checkpoint aggregation remains blocked.
3. Run the DeepVariant-source FedProx hook probe below. It checks the exact
   imported objective helper, the `mu > 0` gradient/step, fixed round-start
   weights, and exact `mu=0` loss/gradient equivalence. It does not replace the
   first real client's local update and inference check; that run must still
   have a nonzero proximal penalty after the first step and a valid packaged
   update before the pilot result is described as validated.
4. Provision one-to-one trusted Flower proxy IDs, TLS, a private site controller
   config for each silo, site-local filtered assignment/relatedness audits,
   server evaluator/runtime config, and scratch/storage roots. Then run a
   one-site round lifecycle check followed by the declared five-site,
   two-round pilot. This is the first Cannon execution; no such execution is
   claimed in this checkout.

## Cannon bootstrap for the model and FedProx gates

Run from the repository checkout on Cannon after staging the central WGS model
and its matching `example_info.json`, `dv_config.py`, and DeepVariant SIF under
the allowlisted roots. These variables are examples; replace the roots with
the approved Cannon storage locations. Do not add private paths to git.

```bash
export FED_REPO="$PWD"
export FED_INPUT_ROOT="/approved/server/inputs"
export FED_RUNTIME_ROOT="/approved/server/runtime"
export FED_SCRATCH_ROOT="/approved/server/scratch/wes_deepvariant_fedprox_v1"
export FED_MODEL_ROOT="/approved/server/experiment/wes_deepvariant_fedprox_v1/server/global_models"
export SINGULARITY_BIN="$FED_RUNTIME_ROOT/bin/singularity_wrapper"
export DV_TRAIN_IMAGE="$FED_RUNTIME_ROOT/images/deepvariant_1.10.0-gpu.sif"
export WGS_CKPT_PREFIX="$FED_INPUT_ROOT/checkpoints/wgs_pretrained/deepvariant.wgs.ckpt"
export EXAMPLE_INFO="$FED_INPUT_ROOT/checkpoints/wgs_pretrained/model.example_info.json"
export DV_CONFIG="$FED_INPUT_ROOT/training_config/dv_config.py"
export DV_IMAGE_SHA256="$(sha256sum "$DV_TRAIN_IMAGE" | awk '{print $1}')"

mkdir -p "$FED_INPUT_ROOT/checkpoints" "$FED_MODEL_ROOT" "$FED_SCRATCH_ROOT"
```

The centralized setup now stages both checkpoint files (`.index` and
`.data-00000-of-00001`). Verify both exist and stage the exact image/config/
example-info files before continuing. Draft the variable mapping inside the
pinned DeepVariant container:

```bash
"$SINGULARITY_BIN" exec --nv \
  --bind "$FED_REPO:$FED_REPO,$FED_INPUT_ROOT:$FED_INPUT_ROOT" \
  "$DV_TRAIN_IMAGE" python3 \
  "$FED_REPO/workflows/deepvariant_federated/scripts/draft_checkpoint_schema.py" \
  --checkpoint-prefix "$WGS_CKPT_PREFIX" \
  --example-info "$EXAMPLE_INFO" --dv-config "$DV_CONFIG" \
  --deepvariant-version 1.10.0 --container-image-digest "sha256:$DV_IMAGE_SHA256" \
  --reference-build GRCh38 \
  --output "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --input-allowlist-root "$FED_INPUT_ROOT"
```

This writes a blocked schema even if name/shape mapping succeeds. Review the
ordered model variables and then create the seed provenance and candidate
bundle. The candidate is explicitly non-aggregatable until the next two steps
pass. The YAML's schema version is already `1.0.0`; gate status remains
`blocked`.

```bash
PYTHONPATH="$FED_REPO/federated_variant_calling/src" python3 \
  "$FED_REPO/workflows/deepvariant_federated/scripts/make_initial_checkpoint_provenance.py" \
  --config "$FED_REPO/workflows/deepvariant_federated/config/federation.yaml" \
  --checkpoint-id centralized-wgs-pretrained-v1 \
  --output "$FED_INPUT_ROOT/checkpoints/wgs-seed-provenance.json"

"$SINGULARITY_BIN" exec --nv \
  --bind "$FED_REPO:$FED_REPO,$FED_INPUT_ROOT:$FED_INPUT_ROOT" \
  "$DV_TRAIN_IMAGE" python3 \
  "$FED_REPO/workflows/deepvariant_federated/scripts/export_checkpoint_bundle.py" \
  --checkpoint-prefix "$WGS_CKPT_PREFIX" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --provenance "$FED_INPUT_ROOT/checkpoints/wgs-seed-provenance.json" \
  --output "$FED_INPUT_ROOT/checkpoints/wgs-initial-global.bundle" \
  --input-allowlist-root "$FED_INPUT_ROOT" \
  --output-allowlist-root "$FED_INPUT_ROOT" \
  --candidate-for-validation
```

Copy `config/checkpoint_validation_runtime.example.yaml` to a private file
under `$FED_INPUT_ROOT`, set its roots and file paths to these same staged
inputs, then validate and promote the immutable candidate:

```bash
python3 "$FED_REPO/workflows/deepvariant_federated/scripts/validate_global_checkpoint.py" \
  --runtime-config "$FED_INPUT_ROOT/checkpoint_validation_runtime.yaml" \
  --candidate-bundle "$FED_INPUT_ROOT/checkpoints/wgs-initial-global.bundle" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --evidence-output "$FED_SCRATCH_ROOT/checkpoint-gate-evidence/centralized-wgs-seed.json"

python3 "$FED_REPO/workflows/deepvariant_federated/scripts/promote_checkpoint_gate.py" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --candidate-bundle "$FED_INPUT_ROOT/checkpoints/wgs-initial-global.bundle" \
  --evidence "$FED_SCRATCH_ROOT/checkpoint-gate-evidence/centralized-wgs-seed.json" \
  --federation-config "$FED_REPO/workflows/deepvariant_federated/config/federation.yaml"
```

Apply and probe the pinned training source using that same SIF and seed model:

```bash
export FEDPROX_PROBE_ROOT="$FED_SCRATCH_ROOT/fedprox-hook-probe"
mkdir -p "$FEDPROX_PROBE_ROOT"
"$SINGULARITY_BIN" exec --bind "$FEDPROX_PROBE_ROOT:$FEDPROX_PROBE_ROOT" \
  "$DV_TRAIN_IMAGE" cat /opt/deepvariant/bin/train.zip \
  > "$FEDPROX_PROBE_ROOT/train.zip"
python3 "$FED_REPO/workflows/deepvariant_federated/scripts/patch_deepvariant_fedprox.py" \
  --train-zip "$FEDPROX_PROBE_ROOT/train.zip" \
  --source-root "$FEDPROX_PROBE_ROOT/source" \
  --metadata "$FEDPROX_PROBE_ROOT/fedprox-hook.json"

"$SINGULARITY_BIN" exec --nv \
  --bind "$FED_REPO:$FED_REPO,$FED_INPUT_ROOT:$FED_INPUT_ROOT,$FEDPROX_PROBE_ROOT:$FEDPROX_PROBE_ROOT" \
  "$DV_TRAIN_IMAGE" python3 \
  "$FED_REPO/workflows/deepvariant_federated/scripts/validate_fedprox_hook.py" \
  --patched-train-py "$FEDPROX_PROBE_ROOT/source/deepvariant/train.py" \
  --objective-module "$FEDPROX_PROBE_ROOT/source/deepvariant/fedprox_objective.py" \
  --patch-metadata "$FEDPROX_PROBE_ROOT/fedprox-hook.json" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --initial-bundle "$FED_INPUT_ROOT/checkpoints/wgs-initial-global.bundle" \
  --training-image-sha256 "$DV_IMAGE_SHA256" \
  --output "$FEDPROX_PROBE_ROOT/fedprox-hook-evidence.json"

PYTHONPATH="$FED_REPO/federated_variant_calling/src" python3 \
  "$FED_REPO/workflows/deepvariant_federated/scripts/promote_fedprox_hook.py" \
  --config "$FED_REPO/workflows/deepvariant_federated/config/federation.yaml" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --initial-bundle "$FED_INPUT_ROOT/checkpoints/wgs-initial-global.bundle" \
  --evidence "$FEDPROX_PROBE_ROOT/fedprox-hook-evidence.json" \
  --patch-metadata "$FEDPROX_PROBE_ROOT/fedprox-hook.json" \
  --patched-train-py "$FEDPROX_PROBE_ROOT/source/deepvariant/train.py" \
  --objective-module "$FEDPROX_PROBE_ROOT/source/deepvariant/fedprox_objective.py"
```

The probe status validates the injected objective's math and optimizer gradient
path. The first actual site update remains a required operational check: inspect
its checkpoint restore, training metrics, nonzero last-step proximal penalty,
EMA output, inference smoke, and package checksums before trusting the five-site
results.

## Start the pilot after model and hook gates pass

Run these from the project checkout on Cannon after staging and auditing the
inputs. Keep the per-site YAML and server JSON private; fill the example files
with Cannon paths without committing them. `config/sites.example.yaml` is an
operator inventory template and must not be copied to a client. Each client
gets one private config based on `config/site_controller.example.yaml`, with
only that site's paths, manifests, and redacted audit files. The manifest
validator rejects a client audit containing assignment rows or sample IDs
from another silo.

```bash
python3 workflows/deepvariant_federated/scripts/validate_config.py \
  workflows/deepvariant_federated/config/federation.yaml

PYTHONPATH=federated_variant_calling/src \
  python3 -m federated_variant_calling.server_main \
  --server-config /private/server/server_config.json
```

Copy `config/server_config.example.json` and fill the paths, TLS material,
proxy identity map, checkpoint-validation command, and final-evaluation
command. The example shows the required command shape; its paths are
placeholders. Make a separate private site controller YAML from
`config/site_controller.example.yaml` for each of AFR, AMR, EAS, EUR, and SAS;
change `site_id` and every site root in each copy. The client audit files must
be filtered to that site: `silo_assignments` may contain only its samples,
`relatedness_audit` may contain only local identifiers (or be a redacted
status-only table), and `silo_diagnostics` must contain only `status` and
`relatedness_violation_count`. Keep those files under that site's input
allowlist. Launch the server as a long-lived controller job first, then
launch one client controller job per site in separate SLURM jobs or terminals.
Do not put all five blocking client commands sequentially in one shell.

After the server is listening, run one client command per site using that
site's private config. For example:

```bash
PYTHONPATH=federated_variant_calling/src \
  python3 -m federated_variant_calling.client_main \
  --server-address cannon-server.example:8080 --site-id AFR \
  --site-config /private/site-local/AFR/site_config.yaml \
  --root-certificates /private/server/root.crt
```

## Output and evaluation

Large TFRecords and intermediate checkpoints belong under the configured
scratch attempt root. Store only compact manifests, checksums, logs, model
bundles, hap.py summaries, and plots in backed-up project storage. hap.py PASS
SNP/INDEL precision, recall, and F1 are primary; ALL rows and counts remain
secondary. Reports must distinguish client training loss from server hap.py
metrics and report per sample/region.

The central workflow's checked-in stock/fine-tuned chr20 comparison is only a
WGS-style baseline. `infer_global_checkpoint.py` can also take an optional
`centralized_finetuned_bundle` in the private evaluation runtime YAML. When
provided, it verifies the bundle against the same tensor schema, converts it
to a Parabricks engine, calls the same locked benchmark CRAMs, and includes its
hap.py rows alongside stock and federated final. Supply a validated bundle
from a centralized run before claiming a three-model comparison. The current
centralized chr20 result alone does not qualify as that WES baseline. The
runtime example leaves this field `null`; the two-model stock/federated run is
the configured minimum until a compatible centralized checkpoint is staged.
