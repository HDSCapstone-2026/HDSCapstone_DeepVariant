# 06 — Implementation plan

## Confirmed pilot decisions

- Use five logically isolated population silos on the same SLURM cluster. Build their membership with the existing family-safe silo builder and documented cross-population mixing policy.
- Require all five silos to return a valid update before committing a round.
- Flower carries full shared model weights and FedAvg weights them by the actual DeepVariant training-example count. Optimizer state remains local and is reset for each round.
- Keep the fixed test sets out of training, tuning, and model selection. Run final inference and benchmarking after federated training.
- The candidate training cohort is the 3,202 1000 Genomes samples across the selected chr20–22 regions. For this pilot, per-sample genotypes from the matching 1KGP/DRAGEN cohort VCF are pseudo-labels for training and validation; this measures fit to that callset, not independent variant-calling accuracy. Use GIAB benchmark truth only for final post-training evaluation where sample truth is available.
- Keep the family-safe train/validation/test assignments fixed. Test-role samples do not enter training-mode read/example generation, shuffling, tuning, or training. Each silo trains one local model on the combined examples from all its train samples and uses its combined validation examples for tuning. A silo needs nonempty train and validation partitions before training.

## Phase 0 — Repair the baseline and freeze the training/model contract

Complexity: medium  
Dependency: DeepVariant environment and representative checkpoint available  

Tasks:

- repair `environment_setup.sh` and verify it with `bash -n`;
- obtain the WGS checkpoint index and every associated data file, and checksum each file;
- run a lightweight baseline preflight that checks all required paths before submitting GPU work;
- materialize the family-safe assignments using the documented population-mixing policy, explicitly promote the 3,202 cohort rows from `eda_only` to `train_validation_test`, and expand the assignments into per-sample/per-region training rows with `sample_id`, `silo_id`, `split`, and `region`; retain test assignments but exclude them before the training-mode branch; verify cohort pseudo-label availability, remote reads, references, and selected chr20–22 regions, and fail preflight if any silo lacks train or validation examples;

- pin the exact DeepVariant image digest and `dv_config.py` version;
- identify all checkpoint variables, shapes, dtypes, EMA/optimizer behavior, and channel metadata;
- implement the selected full-shared-model-weight contract; enumerate inference-affecting variables, EMA and non-trainable state, BatchNorm state if present, and excluded optimizer slots/counters; reset local optimizer state each round and define how the aggregate is reconstructed as a valid next-round DeepVariant checkpoint;
- define checkpoint and metric schemas;
- define global and local checkpoint versioning;
- define the validated round-zero DeepVariant bundle used when no committed federated checkpoint exists.

Acceptance criteria:

- two independent processes load the same bundle and report the same architecture/config hash;
- a round-trip bundle preserves every federated tensor exactly;
- an aggregated bundle can be materialized as a valid DeepVariant starting checkpoint, loaded for another local training round, and consumed by the inference/calling path;
- the shared-state, EMA, non-trainable-state, and optimizer-state policies are documented and exercised by the round-trip.

Risk: DeepVariant's EMA and optimizer state may not be valid to average directly. This is the highest-priority technical uncertainty.

## Phase 1 — Parameterize the existing Nextflow pipeline

Complexity: medium-high  
Dependency: Phase 0

Tasks:

- add silo, round, manifest, checkpoint, and output parameters to a separate federated workflow entrypoint; leave `dv_central_pipeline.nf` and its default config unchanged;
- train one model per silo by grouping generated examples by `silo_id` and split, combining all train samples into one local train dataset and all validation samples into one tuning dataset; use the per-sample 1KGP cohort VCF pseudo-labels and selected chromosome 20–22 regions;
- separate train/validation/test manifests;
- exclude test-role samples before entering the training-mode example-generation branch; do not generate test examples as part of training or validation preparation;
- make the checkpoint input explicit rather than fixed to `checkpoints/wgs_pretrained`;
- scope `publishDir` and work directories by site and round;
- keep a versioned Nextflow task cache per silo across rounds and attempts, use `-resume` so unchanged preparation tasks are reused, and retain attempt-scoped logs/checkpoints/results; serialize Nextflow runs that share a silo cache;
- emit `status.json`, `metrics.json`, and a validated local checkpoint bundle;
- preserve the centralized baseline invocation and outputs. Federated behavior must be opt-in through explicit parameters or a separate Nextflow profile; do not change the defaults used by the current centralized invocation, its pretrained checkpoint selection, or its publish/work paths;
- keep federated round outputs under a separate experiment/site/round/attempt root so they cannot overwrite centralized outputs.

Acceptance criteria:

- one silo can run from an externally supplied checkpoint;
- one silo's combined train and validation dataset is used for one local model update, regardless of its number of samples;
- the existing centralized command, run without federated parameters, retains its current behavior and output locations;
- a federated invocation requires explicit federated mode and writes only under its configured federated output root;
- test-role samples never enter any training-mode example-generation, shuffle, tuning, or training branch; final test evaluation uses the post-training inference/benchmark path;
- only train/validation rows from the 3,202 cohort enter training; test-role rows never enter training-mode example generation, shuffle, tuning, or training;
- preflight confirms every required silo has nonempty train and validation examples, or stops before GPU work with a clear infeasibility report;
- rerunning the same completed round with `-resume` does not corrupt outputs;
- a later round reuses completed preparation tasks when their input and task hashes are unchanged, while changed/failed tasks rerun and model outputs remain attempt-scoped;
- a failed task produces a clear terminal status and nonzero workflow result.

Risk: running the full example-generation/shuffle graph for every federated round may dominate total runtime and storage.

## Phase 2 — Implement checkpoint and adapter primitives

Complexity: high  
Dependency: Phase 0 and a parameterized pipeline from Phase 1

Create the modules specified in `04_ADAPTER_DESIGN.md`.

Tasks:

- implement named, ordered tensor extraction and reconstruction;
- validate shapes/dtypes/config hashes before training and before aggregation;
- implement a distinct `DeepVariantFederatedAdapter` with local `get_parameters`, `set_parameters`, `train`, and `evaluate`; keep the existing execution-only `DeepVariantAdapter` and its VCF/workflow-result contract separate;
- atomically publish result/checkpoint manifests;
- unit-test malformed bundles, stale input versions, missing EMA pointers, and partial output directories.

Acceptance criteria:

- fake-runner tests complete without SLURM;
- one real local round produces a valid update and approved metrics;
- client training returns only named model arrays, the actual DeepVariant training-example count from the generated dataset config, and allowlisted aggregate metrics; it does not return VCFs or workflow artifacts;
- no raw local genomic artifact is included in the returned Flower payload.

## Phase 3 — Implement SLURM/Nextflow lifecycle

Complexity: medium-high  
Dependency: Phase 1

Tasks:

- for the same-cluster pilot, run the Flower server and five logical clients in one SLURM allocation; each client launches Nextflow directly, and Nextflow submits workflow tasks through its SLURM executor;
- for multi-process deployment, use `sbatch --parsable` only to launch a client controller allocation if required by cluster policy; that client launches Nextflow directly. Do not wrap Nextflow task submissions in another `sbatch` layer;
- persist job and Nextflow IDs;
- poll `squeue`/`sacct` with bounded intervals;
- handle pending, running, completed, failed, cancelled, and timeout states;
- use `scancel` for a timed-out SLURM-hosted client controller and cancel its tracked Nextflow tasks; for the single-allocation pilot, terminate the client/Nextflow controller and cancel its tracked tasks;
- retry into a new attempt directory only for explicitly retryable failures;
- collect stdout/stderr and resource usage.

Acceptance criteria:

- fake Slurm command tests cover all terminal states;
- a timeout never returns a model update;
- duplicate client attempts cannot overwrite each other;
- a completed result is atomically discoverable by the Flower client;
- Flower/client request and response timeouts cover the configured maximum local workflow/job duration, including queue time and result validation.

## Phase 4 — Connect Flower for one-client and five-client simulations

Complexity: medium  
Dependency: Phases 2–3

Tasks:

- route DeepVariant-mode `ClientApp` training through a distinct `DeepVariantFederatedAdapter`; keep synthetic mode and standalone workflow invocation as separate paths;
- use one local client first, then five clients in one allocation;
- implement FedAvg over the Phase 0 full-shared-weight contract, weighted by actual generated DeepVariant training-example counts; keep and reset each client's optimizer state locally each round;
- require all five clients for a round to commit; bind each accepted update to its trusted configured silo identity, round, and parent global checkpoint ID, and reject stale or duplicate updates;
- on startup/restart, initialize from the latest committed DeepVariant global bundle; never fall back to the synthetic initial model in DeepVariant mode;
- require retries to use a new attempt directory and the same parent global checkpoint for that round;
- record per-round global checkpoint metadata and aggregate metrics;
- add leave-one-silo-out and N+1 evaluation controls from the silo README.

Acceptance criteria:

- two rounds complete with five logically isolated site roots on the same SLURM cluster, using the family-safe builder's documented assignment policy;
- global checkpoint IDs advance monotonically;
- each round's accepted updates share the same parent checkpoint ID;
- a failed client contributes no partial update, and the round commits only after all five clients return valid updates;
- fixed test sets are used only for final post-training inference and benchmark evaluation, unchanged by training.

## Phase 5 — Validate multi-process cluster deployment

Complexity: high  
Dependency: Phase 4 and cluster networking approval

Tasks:

- deploy a SuperLink/ServerApp in an approved controller allocation on the same SLURM cluster;
- launch one client controller per logical silo, with each client starting Nextflow directly and Nextflow submitting its workflow tasks through the SLURM executor; do not add a second submission layer around Nextflow tasks;
- validate ports, DNS, authentication, job lifetimes, and reconnection behavior;
- measure Nextflow/SLURM submission overhead per federated round;
- test cancellation and controller restart.

Acceptance criteria:

- all five clients connect without exposing raw data;
- a controller restart resumes from the last committed global checkpoint;
- a late or failed site does not silently enter aggregation;
- logs and metrics identify site, round, job, and checkpoint versions.

## Phase 6 — Scientific evaluation and production hardening

Complexity: high  
Dependency: Phase 5

Tasks:

- compare local, centralized, federated, leave-one-population-out, N+1, and IID controls;
- report SNP/INDEL precision, recall, and F1 by silo and variant category;
- audit private/shared/unseen categories using training partitions only;
- lock container/config/reference provenance;
- add retention, permission, and cleanup policies.

Acceptance criteria:

- the evaluation matrix in `POPULATION_SILOING_README.md` is reproducible from recorded manifests and seeds;
- no test-set leakage is detected;
- every reported model has a complete checkpoint/config/data provenance record.

## Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| TensorFlow/DeepVariant checkpoint state is not safely averageable | Invalid global model or silent degradation | Freeze variable contract; begin with restricted trainable variables; validate local reload and inference before Flower. |
| Full Nextflow graph repeats expensive preprocessing every round | Federated training becomes impractically slow | Keep a versioned, silo-local Nextflow cache and use `-resume`; task hashes reuse unchanged preparation outputs, while changed inputs or scripts trigger recomputation. |
| Cluster blocks client-to-SuperLink networking | Multi-process deployment cannot start | Use single-allocation simulation first; obtain approved controller/port design. |
| Shared filesystem allows cross-silo reads | Privacy/data-isolation failure | Per-site roots, allowlists, permissions, container mount checks, and tests. |
| SLURM timeout or preemption leaves partial checkpoints | Corrupted aggregation | Attempt-scoped directories, checksums, atomic publish, and no partial-update return. |
| Inconsistent references/configs across sites | Non-comparable model updates | Bundle provenance hashes and reject mismatches before local training. |
| Current manifest is not yet a five-silo training manifest | Invalid scientific comparison | Generate per-silo train/validation/test manifests from the family-safe assignments and validate eligibility. |

## Recommended file-level changes

Keep `workflows/deepvariant_centralized/dv_central_pipeline.nf` and `nextflow.config` as the centralized baseline. Use a separate `dv_federated_pipeline.nf` and `nextflow.federated.config` for Flower experiments so federated parameters, outputs, and behavior cannot affect centralized runs. Add the adapter/runner/checkpoint/schema modules listed in `04_ADAPTER_DESIGN.md`, plus tests. Add a thin site-client SLURM wrapper only if cluster policy requires the ClientApp to run inside an allocation.
