# Implementation Spec: Federated WES DeepVariant with Flower, FedProx, and hap.py

## Purpose

Implement a WES-oriented federated DeepVariant workflow orchestrated by Flower, with isolated run storage and server-side hap.py evaluation of global model checkpoints. Use genuine FedProx local optimization and document the compatible server aggregation rule. Preserve the existing centralized workflow as a baseline.

This document is a directly copyable implementation brief. It describes the target, existing repository constraints, interfaces, deliverables, and acceptance criteria. It is not a claim that the federated WES workflow already exists.

## Agreed 1KGP pilot cohort protocol

This pilot amendment supersedes any earlier GIAB/HG001 test-cohort example or
generic client/server split in this brief. Use the eligible intersection of
1KGP WES exome reads and matched 1KGP high-coverage WGS genotype calls for
training, validation, and held-out testing. First hold out a family-disjoint
20% test set, stratified across the eligible cohort's superpopulations. Split
the remaining 80% development pool into 60% central pretraining and 40% across
five population-enriched silos (`AFR`, `AMR`, `EAS`, `EUR`, `SAS`). The
centralized comparator trains on the full 80% development pool; the hybrid
arm pretrains centrally on 60% of the development pool and then federates
over the other 40%.
Keep family and close-relatedness components intact. The locked test is never
passed to central or client training. Centralized comparator, central
pretraining, and each client's local data use 90/10 train/validation roles;
family indivisibility means achieved sample counts can differ from targets.
The expectation that both models will be near-perfect and similar is a
hypothesis to evaluate, not an existing result.

Restrict pilot regions to chromosomes 1–19 and intersect each sample's WES
capture targets with callable/confident regions. Require matched WES-to-WGS
sample identity, capture-kit/target metadata, GRCh38 compatibility, and an
audited pedigree/relatedness graph before creating manifests. The held-out
1KGP 30x WGS callset is a high-coverage genotype comparator, not independent
GIAB truth; report WES-to-WGS concordance and do not claim GIAB truth accuracy.
Compare stock, centralized-fine-tuned, and final federated models on identical
locked individuals and intervals. No HG001 sample or relative is part of this
pilot test cohort unless it independently belongs to the defined 1KGP cohort;
the current protocol does not add GIAB as an external test set.

## Repository findings to honor

- The centralized baseline is `workflows/deepvariant_centralized/dv_central_pipeline.nf`, using Nextflow and SLURM. It streams CRAM regions, builds training examples, fine-tunes DeepVariant, converts checkpoints to Parabricks engines, calls variants, and evaluates against GIAB truth with hap.py/vcfeval.
- Its current manifests are small WGS-style regions: calling uses chr20:1–2 Mb and the training manifest uses chr1–21 windows. The centralized README says WES data sourcing and workflow adaptation are still planned. Do not call these checked-in inputs WES.
- The existing evaluation process `HapPyEval` is a useful implementation reference. It uses the sample-specific truth VCF, region-restricted confident BED, matching reference/SDF, and hap.py 0.3.14. The PASS rows in `.summary.csv` are the stated primary accuracy metrics; ALL rows can be retained as secondary metrics.
- Existing Flower orchestration is under `workflows/deepvariant_federated/flower_app/`, and the configured five silos are AFR, AMR, EAS, EUR, SAS. It currently trains a synthetic PyTorch classifier; it is not DeepVariant training.
- `adapters/deepvariant.py` intentionally fails closed. It documents that the current Nextflow workflow has no round-specific output root or external global-checkpoint parameter. The Flower integration audit also says TensorFlow checkpoint variable compatibility, EMA handling, and averaging safety are unresolved.
- Current DeepVariant summaries in `reports/happy/deepvariant/` compare one NA12878/HG001 region for stock and fine-tuned models. They are baselines, not federated or WES results.

## Required outcomes

1. Add a separate workflow area for federated WES DeepVariant. Do not place federated outputs or mutable round state in the centralized workflow's existing `results/`, `training/`, or work directories.
2. Connect Flower client/server orchestration to local, site-scoped DeepVariant training, with round-scoped, immutable inputs and outputs.
3. Implement actual FedProx local training and server aggregation semantics. Do not describe ordinary FedAvg as FedProx.
4. Evaluate the server's aggregated global model on a server-held-out benchmark using hap.py, and save round/final reports with provenance. Keep that evaluation set outside all client training and validation manifests.
5. Compare stock, centralized fine-tuned, and federated global models on the same fixed server-side evaluation cohort/regions where available.

## Target layout

Create a distinct workflow folder, initially with the following structure (adjust names only when necessary to fit existing repository conventions):

```text
workflows/deepvariant_federated/
  README.md
  nextflow.config
  dv_federated_pipeline.nf
  run_federated.sbatch
  config/
    federation.yaml
    sites.example.yaml
    server_eval_manifest.example.csv
  manifests/
    README.md
  schemas/
    checkpoint_bundle.schema.json
    round_result.schema.json
  scripts/
    validate_manifest.py
    export_checkpoint_bundle.py
    import_checkpoint_bundle.py
    collect_happy_metrics.py
  results/                         # runtime only; ignored by git
  work/                            # runtime only; ignored by git
```

Integrate reusable Flower code under `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/` rather than cloning the Flower implementation. Add or adapt a DeepVariant client adapter, a round/checkpoint bridge, FedProx strategy/config, and a server evaluation controller. Keep per-site paths and credentials site-local. Do not commit paths containing private data or credentials.

## Proposed execution model

```text
Site-local train/validation manifests + read access
        │
        ▼
Flower client for site i ──> round-scoped local DeepVariant training
        │                         input: global checkpoint at round t
        │                         output: validated local parameter update
        └──────── only approved tensors, example count, and scalar metrics ───┐
                                                                            ▼
                                              Flower server / FedProx strategy
                                                                            │
                                                    committed global model t+1
                                                                            │
                         server-side inference on locked evaluation cohort ──┘
                                                                            ▼
                                        joint VCF as required → hap.py/vcfeval
                                                                            ▼
                                          round metrics, final report, ROC plots
```

For the initial single-cluster pilot, the Flower server and client controllers may run under one approved SLURM allocation while each client's files remain in its own allowlisted site root. The design must not rely on Flower messages containing file paths that grant access to other sites. The server-side evaluation data is the separately authorized, family-disjoint 20% test partition; it is not a client silo and is not used for training, validation, or FedProx updates.

For testing, disable the orchestration deadline: a Flower round/client call and its SLURM/Nextflow job wait must be allowed to remain pending indefinitely while the scheduler queue is backed up. This is a test-profile setting, not a production default. Operators may stop a test manually; do not auto-cancel a still-pending job due to elapsed time.

## WES data and manifest contract

Before calling the implementation WES-ready, identify and document the actual 1KGP WES CRAM/BAM inputs, matched 1KGP high-coverage WGS genotype labels, reference build, sample-specific capture kit/target intervals, and callable/confident regions. The current WGS manifests must not be silently reused as a WES cohort. WES coverage and target capture differences must be represented in the manifests and evaluation strata.

Use versioned, validated manifests with explicit disjoint roles:

- `train`: central examples or site-local examples used for training;
- `validation`: central validation data or site-local data used for training control/model selection;
- `server_eval_test`: the locked, family-disjoint 20% test partition, run at predeclared milestones and never used for training, tuning, or round selection.

For the initial pilot, the centralized comparator receives pooled train/validation rows from the full 80% development pool. Hybrid central pretraining uses 60% of the development pool; five federated sites use their 90/10 local train/validation roles across the remaining 40%. The same family-disjoint 20% 1KGP test is withheld from both arms. No training process receives the locked test manifest. Do not use `server_eval_validation` in this pilot.

Every row should identify sample, individual/family, superpopulation, region/interval, split, data source identifier, reference/build, and capture kit. Restrict pilot intervals to chr1–chr19 and intersect with each WES target and matched WGS callable regions. Use a headered TSV/CSV schema and reject duplicate sample-region-split rows, overlapping train/test intervals for the same individual, unrecognized split names, missing indexes, and regions unsupported by the reference. Require the audited 1KGP family/relatedness graph and keep each related component in one allocation and role. The WGS callset used for held-out evaluation is a high-coverage comparator, not independent GIAB truth.

## Flower round contract and isolated storage

Each attempt must have a unique, immutable run path:

```text
<experiment_root>/
  sites/<site_id>/rounds/<round_id>/attempts/<attempt_id>/
    request.json
    nextflow/                 # controller metadata and logs
    local_checkpoint/         # site-private local result, not server-visible by default
    update.bundle/            # only the validated shareable tensor payload
    metrics.json
    status.json
  server/rounds/<round_id>/
    received_updates/<site_id>.json
    global_checkpoint.bundle/
    status.json
  evaluation/<model_id>/<sample_id>/<region_id>/
    happy/                    # server-side benchmark artifacts
  logs/
```

Requirements:

- Set `output_root` and Nextflow `workDir` beneath the site/round/attempt root. A fresh attempt never overwrites a prior attempt. Resume only an explicitly named, compatible attempt.
- Validate all input and output paths against site-specific allowlists before launching Nextflow. Reject symlink/path traversal escapes.
- Each client sees only its site-local manifests, reads, truth/training labels, and local output root. The server aggregates the explicitly shared model tensors and approved scalar metrics only.
- In the testing profile, set Flower fit/round timeouts and the controller's SLURM/Nextflow completion timeout to disabled/unbounded (`null` or the framework's documented no-timeout value). Poll pending/running jobs until they reach a terminal state; do not convert `PENDING` into `timed_out` or call `scancel` because of elapsed wall time. Keep an explicit finite-timeout setting for production profiles, but do not apply it to testing runs.
- Store only final compact evaluation artifacts in backed-up project storage; keep large CRAM-derived intermediates/checkpoints in configured scratch with a retention policy. Record where each artifact lives.
- Emit machine-readable `request.json`, `metrics.json`, and terminal `status.json`, including experiment, site, round, attempt, inputs/config hashes, timestamps, workflow/SLURM IDs, exit status, checkpoint IDs, and checksums.
- Publish a checkpoint/update only after its schema, checksum, TensorFlow restore, and inference smoke validation succeed. A partial or timed-out task never returns an update.

## DeepVariant checkpoint compatibility gate

Do not begin real aggregation until a versioned checkpoint bundle contract is implemented and experimentally verified. The existing pipeline currently consumes a fixed WGS pretrained checkpoint and produces TensorFlow/EMA state before Parabricks conversion; no supported Flower TensorFlow parameter schema exists yet.

The bundle must define:

- exact DeepVariant version and container image digest, `dv_config.py` hash, reference/build, channel list and `example_info.json` hash;
- exact ordered variable names, shapes, dtypes, and included/excluded variable classes (trainable weights, EMA weights, optimizer slots, counters);
- rules for encoding, decoding, comparing, and reconstructing tensors, plus a schema/config hash;
- checksums for every payload, source global model ID, site/round/attempt IDs, and number of eligible local examples;
- how optimizer state is initialized or carried across rounds and how EMA inference weights are produced;
- a deterministic round-trip test and successful local DeepVariant restore + inference test.

Reject incompatible or missing variables before training and before server aggregation. Never average arbitrary checkpoint files, optimizer slots, or EMA state by filename. If safe aggregation of the chosen model variables cannot be demonstrated, report the integration as blocked at this gate and do not present a run as federated DeepVariant.

## FedProx requirements (mandatory)

Implement the FedProx algorithm, not a renamed FedAvg configuration. For site `k` in round `t`, each local optimizer step must optimize the task loss plus the proximal penalty to the server model received for that same round:

```text
F_k(w) + (mu / 2) * ||w - w_t||^2
```

Here `w_t` is the immutable round-start global parameter vector/bundle and `mu >= 0` is an explicit, logged experiment parameter. The penalty applies to precisely the federated variables in the checkpoint schema. Compute it in the training loss/gradient path; do not substitute weight decay, gradient clipping, parameter interpolation, or a post-training correction. Keep `w_t` fixed throughout local optimization. Validate the `mu=0` path against the corresponding non-proximal local training behavior.

The existing DeepVariant `train` CLI path must be assessed for supporting a custom proximal loss. If it does not, implement a maintainable DeepVariant-compatible training hook/custom loop that preserves the model, data, checkpoint, EMA, and inference contracts. Do not claim FedProx while invoking an unmodified local training command that lacks the proximal term. Document any change to DeepVariant internals and pin its source/container version.

The server's aggregation after receiving valid client models is the sample/example-count-weighted parameter average over the configured participating clients, with strict schema validation and an explicit quorum policy. FedProx's defining change is the proximal term in local optimization; its common server combination is weighted averaging. Name the strategy `FedProx` only when the client-side proximal objective is active and logged. Do not implement an invented server-side formula and call it FedProx.

Log at minimum: `mu`, local epochs/steps, optimizer and learning rate, number of examples/weights per client, round-start checkpoint ID, accepted clients, aggregation weights, local train/validation metrics, update norm, and global checkpoint checksum. A client that fails or returns an invalid/incompatible update must not be silently included; behavior follows an explicit quorum/fail-round configuration.

## Server-side hap.py evaluation flow

After committing global checkpoint `t`, optionally run server-side validation on a designated validation benchmark. At the predeclared final milestone, run the locked server test benchmark. For an initial proof of concept, run stock baseline and final federated model; only add every-round test evaluation if the protocol explicitly accepts repeated test inspection and its effects on model selection are prevented.

The server evaluation flow must:

1. Verify the global checkpoint bundle, provenance, checksum, and DeepVariant compatibility before inference.
2. Run inference on the server-owned evaluation CRAM/BAM manifest using the same reference build, target/callable regions, caller settings, and region definitions for stock and federated models.
3. If evaluating a cohort, run the required joint genotyping step (e.g. GLnexus) consistently by model/version, then extract each benchmark sample for evaluation. Record whether evaluation is per-sample or joint-called.
4. For every benchmark sample/model/region, compare query VCF against that sample's truth VCF with hap.py and its matching confident BED restricted to the evaluated WES target/region. Never pass a genome-wide confident BED to a region-limited call set.
5. Use the pinned `happy_eval` environment/hap.py 0.3.14 and vcfeval engine pattern established by the centralized workflow, with the matching reference/SDF. Resolve paths and environment activation through configurable values; remove hard-coded user-specific conda paths.
6. Save raw hap.py summary, extended, ROC outputs and plot, plus a normalized JSON/CSV summary keyed by model ID, checkpoint/round, sample, region, variant type, and filter.
7. Treat `PASS` SNP and INDEL precision, recall, and F1 as primary metrics; preserve `ALL` metrics and counts as secondary. Record truth total, TP, FN, query total, FP, unknown/uncertain calls, confident bases, and all hap.py settings. Do not average precision/recall/F1 naïvely across samples; report per-sample values and a clearly defined pooled or weighted summary if needed.
8. Store metrics and plots under the separate federated experiment root and never publish private training artifacts into the server evaluation directory.

Client training metrics and server hap.py metrics are distinct. Label them as such in logs/reports. Only server-side benchmark metrics assess global model performance for this requirement; hap.py results must not be fabricated from synthetic Flower classifier metrics.

## Parameters and configuration

Add a validated federated config with fields equivalent to:

```yaml
experiment:
  id: wes_deepvariant_fedprox_v1
  seed: 42
federation:
  sites: [AFR, AMR, EAS, EUR, SAS]
  rounds: 3
  min_clients: 5
  strategy: fedprox
  aggregation: weighted_mean
  mu: 0.01
execution:
  profile: testing
  orchestrator_timeout_seconds: null  # no deadline while Flower/SLURM jobs are pending
  job_timeout_seconds: null           # no automatic timeout/cancel for test jobs
training:
  local_epochs: 1
  batch_size: 1024
  learning_rate: 0.0001
data:
  manifest_version: replace_with_validated_wes_manifest_version
  reference_build: GRCh38
  capture_kit: replace_with_actual_kit
checkpoint:
  schema_version: replace_after_checkpoint_gate
evaluation:
  validation_manifest: /server/allowlisted/path/validation.csv
  test_manifest: /server/allowlisted/path/locked_test.csv
  eval_every_round: false
  happy_version: 0.3.14
  engine: vcfeval
storage:
  experiment_root: /allowlisted/experiment/root
```

Values above are examples requiring validation, not established production choices. In particular, select `mu`, data paths, WES capture kit, cohort, and rounds through an explicit pilot protocol. Validate all keys/types/ranges and reject unknown settings. Permit `null` timeouts only in the testing profile; production profiles must define finite operational deadlines. The test file must not be accepted as a client training input.

## Implementation sequence

1. **Input and WES readiness:** identify actual WES data and benchmarks; create disjoint, audited site and server manifests; pin reference, intervals, capture kit, and provenance.
2. **Checkpoint gate:** implement and validate the DeepVariant tensor schema, restore/reconstruction, checksum, and inference round trip.
3. **Isolated Nextflow workflow:** create the separate federated workflow folder and parameterize local training with site, round, attempt, manifests, checkpoint, and output/work roots. Preserve centralized workflow behavior.
4. **FedProx trainer:** verify the DeepVariant training path can apply the round-fixed proximal penalty; if not, build and validate a supported training path. Implement weighted server aggregation and round/quorum validation.
5. **Flower adapter/runner:** connect Flower messages to the validated adapter and local SLURM/Nextflow runner. Return only schema-approved tensor updates, example counts, and approved scalar metrics.
6. **Server hap.py flow:** build server-side global-checkpoint inference, optional joint calling, hap.py evaluation, normalized metrics, and report/plot collection.
7. **One-site pilot then multi-site pilot:** begin with one site and `mu > 0`, validate the round/checkpoint/evaluation lifecycle, then run the declared multi-site configuration. Record any stage that remains unvalidated; do not imply production readiness.

## Required deliverables

- New `workflows/deepvariant_federated/` workflow, config examples, and operator README.
- Flower DeepVariant client integration and FedProx implementation with explicit `mu` and weighted server aggregation.
- Versioned checkpoint bundle and round result schemas plus validation/import/export helpers.
- Site/round/attempt isolation, SLURM/Nextflow lifecycle status, disabled orchestration/job timeouts in the testing profile, configurable finite production timeouts, failure handling, and immutable retry behavior.
- Server-side hap.py evaluation flow for global checkpoints, using a locked benchmark manifest and the existing hap.py conventions.
- A concise report comparing stock baseline, centralized fine-tuned baseline where available, and final federated global model on identical held-out server data.
- Updated Flower and workflow documentation describing what is implemented, validated, and still gated.

## Acceptance criteria

- The new federated workflow has a distinct output/work root and cannot overwrite centralized baseline outputs.
- A site request fails closed when any input/output path escapes that site's allowlist; a new retry uses a new attempt path.
- Two independently launched clients can decode the same global bundle and report identical schema/config hashes; incompatible tensor sets are rejected.
- A training-step check demonstrates the specified FedProx term is included, uses a fixed round-start model, and is scaled by the configured `mu`. The `mu=0` case matches the non-proximal objective. A run is not labeled FedProx otherwise.
- Server aggregation uses the documented example counts and validates complete compatible updates and the quorum rule before atomically committing the next checkpoint.
- A timed-out/failed client returns no update; partial bundles cannot be committed or evaluated.
- In the testing profile, Flower and the job controller continue waiting through an arbitrarily long `PENDING` period without emitting a timeout or cancelling the SLURM job; terminal failures still fail the client and return no update. Production profiles enforce their configured finite deadlines.
- Held-out server test samples/regions are absent from all client train/validation manifests and never reach the DeepVariant training process.
- Server evaluation successfully produces non-empty hap.py summary, extended, ROC, and normalized metric outputs for each required model/sample/region; region-restricted confident BED and matching truth/reference are recorded.
- Reports include per-sample SNP/INDEL PASS metrics plus ALL metrics, counts, model/checkpoint IDs, config hashes, and evaluation provenance.
- Stock and federated model comparisons use identical evaluation samples, regions, truth, confident BED policy, and compatible reference/caller settings.

## Non-goals and scientific cautions

- Do not federate VCF/GVCF outputs or hap.py scores as model parameters. Those are evaluation artifacts/metrics, not DeepVariant weights.
- Do not treat current synthetic Flower success as a genomics federation result.
- Do not use server test performance to tune `mu`, select intermediate rounds, or make implementation decisions. Use a separate validation benchmark for those decisions.
- Do not claim WES validity until actual WES inputs and capture-target handling are verified.
- Do not claim FedProx unless the proximal term is part of every participating client's local objective.
- Do not aggregate DeepVariant TensorFlow checkpoints until the variable/EMA/optimizer and reconstruction contract is experimentally verified.
