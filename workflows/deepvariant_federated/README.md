# Federated WES DeepVariant with Flower and FedProx

## Readiness

This is a workflow implementation and data contract, not a validated cohort or
completed run. The assignment and manifest builders now encode the requested
1KGP design, and the Nextflow workflow has a separate centralized WES baseline
training action. The checkpoint tensor/EMA gate and FedProx runtime gate remain
closed until their evidence is produced with the pinned image on Cannon. No
1KGP sample inventory, WES manifest, or Cannon run is present in this checkout.

## Cohort design

Use the eligible intersection of 1KGP exome WES reads and matched 1KGP
high-coverage WGS genotypes. The exome CRAM is the model input; the matched WGS
VCF supplies genotype labels for training, validation, and the locked test.
Select only sample matches with a verified GRCh38 reference, CRAM/index,
per-library capture kit and target BED, callable regions, population metadata,
and family/relatedness records. Preserve the individual capture kit rather
than assigning one kit to the cohort.

The deterministic family-aware allocation is performed in two stages:

| Stage / arm | Samples | Roles |
|---|---:|---|
| Locked test | 20% target of eligible cohort | family-disjoint; used only for the predeclared final comparison |
| Development pool | remaining 80% | split 60% central pretraining / 40% federation |
| Centralized comparator | full development pool | pooled train and validation roles, 90/10 |
| Hybrid arm central pretraining | 60% of development pool (48% of eligible cohort) | central train and validation roles, 90/10 |
| Hybrid arm federation | 40% of development pool (32% of eligible cohort) | five population-enriched silos; each has local train and validation, 90/10 |

Family and relatedness components stay together. Therefore, achieved sample
fractions can differ slightly from 80/20, 60/40 within development, and the
within-pool role targets; inspect the generated diagnostics. Both allocation
stages are stratified by superpopulation. The 20% cross-population mix setting applies
only to whole federated family components. Client manifests contain `train`
and `validation` rows only. The locked test is assigned before the central /
federated split and is never included in either training arm.

The comparison is **centralized training on the full 80% development pool**
versus **central pretraining on 60% of the development pool followed by FedProx on
the other 40%**. Both arms use the same development individuals and the same
locked 20% test individuals. The assignment gives both arms the same train and
validation individuals: the comparator pools central and site roles at the
center, while the hybrid trains central roles first and then federates site
roles. Validation is part of the 80% development pool but is excluded from
optimizer updates. The expectation
that results will be near-perfect and similar is a hypothesis, not an observed
result or acceptance threshold.

The pilot uses chromosomes 1 through 19. Each manifest interval must be within
the sample's capture target and the matched WGS callable/confident regions. The
full GRCh38 reference is still used by samtools/DeepVariant/hap.py; Parabricks
uses the matching header-trimmed reference, as in the centralized workflow.

The held-out 1KGP WGS callset is a high-coverage comparator, not an independent
truth benchmark. Report post-federation results as WES-to-WGS genotype
concordance against that release; do not describe them as GIAB truth accuracy.
Use the exact same locked individuals, chr1-19 intervals, WGS labels, reference,
and caller settings for stock, centralized-fine-tuned, and final federated
models. GIAB HG001 is not part of this 1KGP cohort design.

## Building the cohort artifacts

First create a staged eligibility table containing only samples with both WES
reads and matched 30x WGS genotype calls. It must include `sample_id`,
`individual_id`, `family_id`, `father_id`, `mother_id`, `population`, and
`superpopulation`. The relatedness edge table is mandatory; the assignment
builder fails closed if it is missing or empty. Resolve family IDs, parent
references, and close-relatedness edges before creating the split. Do not use a
sample-only split or treat missing family metadata as evidence of unrelatedness.

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_cohort_assignments.py \
  --metadata /staged/1kgp/eligible_samples.tsv \
  --relatedness /staged/1kgp/relatedness_edges.tsv \
  --config workflows/deepvariant_federated/config/federation.yaml \
  --output-dir /staged/1kgp/audits/assignment_v2
```

After verifying CRAM/CRAI and WGS VCF/index checksums, capture kits/target BEDs,
reference compatibility, and per-sample callable regions, prepare an inventory
with one row per sample/region. `region` must already be restricted to the
sample-specific WES target intersected with callable regions and chr1-19.
Then write the pooled comparator, hybrid pretraining, client, and locked-test
manifests:

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_manifests.py \
  --inventory /staged/1kgp/sample_region_inventory.tsv \
  --assignments /staged/1kgp/audits/assignment_v2/cohort_assignments.tsv \
  --output-dir /staged/1kgp/manifests/v2
```

The output includes `centralized_train.csv` / `centralized_validation.csv` for
the centralized 80% comparator, `central_train.csv` / `central_validation.csv`
for the hybrid arm's 60% central pretraining stage, train/validation manifests
for AFR, AMR, EAS, EUR, and SAS, and `server_eval_test.csv` for the separate
20% test cohort. The test manifest is never passed to either training action.
Validate pooled comparator manifests with `--purpose central_baseline`, hybrid
pretraining manifests with `--purpose central`, each client manifest with
`--purpose client --expected-site-id <SITE>`, and the locked test with
`--purpose server`. The server evaluation uses the WGS genotype VCF as the
comparator for the matching WES sample.

## Central and federated training flow

`action=central_baseline_train` builds examples from the pooled
`centralized_train.csv` / `centralized_validation.csv` manifests and trains the
centralized comparator from the WGS seed checkpoint. `action=central_pretrain`
uses only `central_train.csv` / `central_validation.csv` to create the hybrid
arm's round-zero global model. Both use the ordinary DeepVariant 1.10 training
command. Outputs go beneath distinct immutable attempt roots; the test
manifest is not an input to either action.

Each of the five Flower clients receives only its site's train/validation
manifests and site-local paths. Round zero starts from the packaged central WES
pretraining model; later rounds start from the prior committed global model.
Clients use the configured FedProx objective and never receive the test
manifest. The server uses example-count-weighted averaging. After round two, it
evaluates stock, centralized fine-tuned, and final federated models on the same
locked 1KGP test cohort with hap.py/vcfeval, reported as concordance against
the 1KGP high-coverage WGS callset.

Launch the comparator with `ACTION=central_baseline_train`, pointing
`TRAIN_MANIFEST` and `VALIDATION_MANIFEST` at the pooled manifests. Launch the
hybrid initializer separately with `ACTION=central_pretrain` and the central
subset manifests. Give each a fresh `ATTEMPT_ROOT` and `CENTRAL_OUTPUT_ROOT`.
`config/central_controller.example.yaml` shows the centralized comparator
paths; select `central_train.csv` / `central_validation.csv` for pretraining.
Once the checkpoint compatibility gate passes, package both outputs. For the
80% comparator use `MODEL_ID=centralized_finetuned`,
`MODEL_ROLE=centralized_80pct_baseline`, pooled manifests, and output bundle
`centralized_finetuned.bundle`. For the hybrid seed use
`MODEL_ID=hybrid_central_pretrain`, `MODEL_ROLE=hybrid_central_pretrain`, the
central manifests, and output bundle `hybrid_central_pretrain.bundle`. Set the
server config's `initial_bundle` to the hybrid seed bundle. The final
evaluation config points to the 80% comparator bundle.

```bash
CENTRAL_CHECKPOINT_PREFIX=$(
  "$SINGULARITY_BIN" exec "$DV_TRAIN_IMAGE" python3 -c \
    'import sys,tensorflow as tf; print(tf.train.latest_checkpoint(sys.argv[1]) or "")' \
    "$CENTRAL_OUTPUT_ROOT"
)
test -n "$CENTRAL_CHECKPOINT_PREFIX"

python3 workflows/deepvariant_federated/scripts/make_model_provenance.py \
  --config workflows/deepvariant_federated/config/federation.yaml \
  --model-id "$MODEL_ID" --model-role "$MODEL_ROLE" \
  --training-manifest "$CENTRAL_TRAIN_MANIFEST" \
  --validation-manifest "$CENTRAL_VALIDATION_MANIFEST" \
  --training-dataset-config "$CENTRAL_OUTPUT_ROOT/train.dataset_config.pbtxt" \
  --output "$FED_INPUT_ROOT/checkpoints/${MODEL_ID}.provenance.json"

"$SINGULARITY_BIN" exec --nv \
  --bind "$FED_REPO:$FED_REPO,$FED_INPUT_ROOT:$FED_INPUT_ROOT,$CENTRAL_OUTPUT_ROOT:$CENTRAL_OUTPUT_ROOT,$FED_MODEL_ROOT:$FED_MODEL_ROOT" \
  "$DV_TRAIN_IMAGE" python3 "$FED_REPO/workflows/deepvariant_federated/scripts/export_checkpoint_bundle.py" \
  --checkpoint-prefix "$CENTRAL_CHECKPOINT_PREFIX" \
  --schema "$FED_INPUT_ROOT/checkpoints/federated_schema.json" \
  --provenance "$FED_INPUT_ROOT/checkpoints/${MODEL_ID}.provenance.json" \
  --output "$FED_MODEL_ROOT/${MODEL_ID}.bundle" \
  --input-allowlist-root "$FED_INPUT_ROOT" \
  --checkpoint-allowlist-root "$CENTRAL_OUTPUT_ROOT" \
  --metadata-allowlist-root "$FED_INPUT_ROOT" \
  --output-allowlist-root "$FED_MODEL_ROOT"
```

The exporter refuses to mark the bundle validated until the checkpoint schema
gate passes. `CENTRAL_TRAIN_MANIFEST`, `CENTRAL_VALIDATION_MANIFEST`, the
image, and all roots are site-local runtime values and must not be committed.
The server requires its `initial_bundle` to be inside `input_allowlist_root`.
After validating the exported hybrid seed, stage that bundle at the configured
server input path (the example uses
`/server/inputs/checkpoints/hybrid_central_pretrain.bundle`). Keep the
centralized 80% comparator in the evaluation artifact allowlist instead.

## Pinned software and starting model

These tags match the centralized setup in
[`environment_setup.sh`](../deepvariant_centralized/environment_setup.sh):

| Role | Image |
|---|---|
| Parabricks make-examples/training data preparation | `nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1` |
| DeepVariant training and model reconstruction | `google/deepvariant:1.10.0-gpu` |
| Parabricks calling | `nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1` |

`deepvariant_train:4.3.2-1` prepares training examples; it is not a model
checkpoint. The two central WES training actions start from the compatible WGS
checkpoint at `workflows/deepvariant_centralized/checkpoints/wgs_pretrained/`.
The Flower server starts round zero from the validated central WES pretraining
bundle, and clients load that global model for local FedProx updates. Central
training uses the WGS config, learning rate `0.0001`, and batch size `1024`;
the shipped config supplies remaining optimizer and EMA defaults.
The pilot records 10 epochs for both central and local training and sets
FedProx `mu=0.01`; `mu` is not a centralized default.

Record resolved image digests plus `dv_config.py` and `example_info.json`
hashes before opening the checkpoint gate. The seed is a WGS model, not a WES
pretrained model. Keep the centralized reference split: samtools, TensorFlow
DeepVariant, and hap.py use full GRCh38; Parabricks uses the matching
header-trimmed `GRCh38_pb.fa`.

## Pilot settings and remaining gates

`config/federation.yaml` sets five silos (`AFR`, `AMR`, `EAS`, `EUR`, `SAS`),
two rounds, a five-client quorum, fail-round behavior, and unbounded waits in
the testing profile. The allocation fractions and role proportions are also
part of the hashed experiment config. Change them before assignments are built,
not after inspecting test results.

The implementation is not ready for the full run until the staged 1KGP files
pass identity/reference/target/callability/relatedness audits, checkpoint
restore and EMA reconstruction pass with the pinned container, the FedProx
math and `mu=0` probe passes in that container, and Cannon validates a real
client update and Flower round. Do not promote either gate from its checked-in
status without the corresponding evidence.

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
export FED_MODEL_ROOT="/approved/server/experiment/wes_deepvariant_fedprox_v1/artifacts/checkpoint_bundles"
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

The central workflow's checked-in chr20 comparison is only a WGS-style
baseline. For this 1KGP design, train the central WES model from the generated
central train/validation manifests. After the checkpoint gate passes, export
the central checkpoint with `scripts/make_model_provenance.py` and
`scripts/export_checkpoint_bundle.py`; the evaluation runtime requires this
validated bundle. `infer_global_checkpoint.py` then verifies stock,
centralized-fine-tuned, and federated-final bundles against the same schema,
calls the same locked 1KGP WES samples/regions, and writes the three-model
hap.py comparison. The matched 30x WGS VCFs are comparators, not independent
truth labels.
