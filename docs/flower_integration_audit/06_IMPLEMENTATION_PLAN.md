# 06 — Implementation plan

## Phase 0 — Repair the baseline and freeze the training/model contract

Complexity: medium  
Dependency: DeepVariant environment and representative checkpoint available  

Tasks:

- repair `environment_setup.sh` and verify it with `bash -n`;
- download and checksum both WGS checkpoint shards, not only the index;
- run a lightweight baseline preflight that checks all required paths before submitting GPU work;

- pin the exact DeepVariant image digest and `dv_config.py` version;
- identify all checkpoint variables, shapes, dtypes, EMA/optimizer behavior, and channel metadata;
- decide whether the federated update is full model state or a restricted trainable-variable set;
- define checkpoint and metric schemas;
- define global and local checkpoint versioning.

Acceptance criteria:

- two independent processes load the same bundle and report the same architecture/config hash;
- a round-trip bundle preserves every federated tensor exactly;
- a reconstructed local checkpoint can be consumed by `DeepVariantFineTuned`.

Risk: DeepVariant's EMA and optimizer state may not be valid to average directly. This is the highest-priority technical uncertainty.

## Phase 1 — Parameterize the existing Nextflow pipeline

Complexity: medium-high  
Dependency: Phase 0

Tasks:

- add silo, round, manifest, checkpoint, and output parameters;
- separate train/validation/test manifests;
- make the checkpoint input explicit rather than fixed to `checkpoints/wgs_pretrained`;
- scope `publishDir` and work directories by site and round;
- emit `status.json`, `metrics.json`, and a validated local checkpoint bundle;
- preserve the centralized baseline invocation and outputs.

Acceptance criteria:

- one silo can run from an externally supplied checkpoint;
- the test manifest is not passed to `MakeExamplesTrain`;
- rerunning the same completed round with `-resume` does not corrupt outputs;
- a failed task produces a clear terminal status and nonzero workflow result.

Risk: running the full example-generation/shuffle graph for every federated round may dominate total runtime and storage.

## Phase 2 — Implement checkpoint and adapter primitives

Complexity: high  
Dependency: Phase 0 and a parameterized pipeline from Phase 1

Create the modules specified in `04_ADAPTER_DESIGN.md`.

Tasks:

- implement named, ordered tensor extraction and reconstruction;
- validate shapes/dtypes/config hashes before training and before aggregation;
- implement local adapter `train` and `evaluate` around the runner;
- atomically publish result/checkpoint manifests;
- unit-test malformed bundles, stale input versions, missing EMA pointers, and partial output directories.

Acceptance criteria:

- fake-runner tests complete without SLURM;
- one real local round produces a valid update and approved metrics;
- no raw local genomic artifact is included in the returned Flower payload.

## Phase 3 — Implement SLURM/Nextflow lifecycle

Complexity: medium-high  
Dependency: Phase 1

Tasks:

- submit with `sbatch --parsable`;
- persist job and Nextflow IDs;
- poll `squeue`/`sacct` with bounded intervals;
- handle pending, running, completed, failed, cancelled, and timeout states;
- use `scancel` on timeout;
- retry into a new attempt directory only for explicitly retryable failures;
- collect stdout/stderr and resource usage.

Acceptance criteria:

- fake Slurm command tests cover all terminal states;
- a timeout never returns a model update;
- duplicate client attempts cannot overwrite each other;
- a completed result is atomically discoverable by the Flower client.

## Phase 4 — Connect Flower for one-client and five-client simulations

Complexity: medium  
Dependency: Phases 2–3

Tasks:

- replace toy adapter with a feature-flagged DeepVariant adapter;
- use one local client first, then five clients in one allocation;
- implement FedAvg with explicit update validation and sample/example weighting;
- record per-round global checkpoint metadata and aggregate metrics;
- add leave-one-silo-out and N+1 evaluation controls from the silo README.

Acceptance criteria:

- two rounds complete with five isolated site roots;
- global checkpoint IDs advance monotonically;
- one failed site is handled according to configured quorum policy;
- fixed silo test sets are evaluated unchanged before and after federation.

## Phase 5 — Validate multi-process cluster deployment

Complexity: high  
Dependency: Phase 4 and cluster networking approval

Tasks:

- deploy a SuperLink/ServerApp in an approved controller allocation;
- launch one client controller per silo;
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
| Full Nextflow graph repeats expensive preprocessing every round | Federated training becomes impractically slow | Benchmark once; persist/reuse site-local examples where scientifically valid. |
| Cluster blocks client-to-SuperLink networking | Multi-process deployment cannot start | Use single-allocation simulation first; obtain approved controller/port design. |
| Shared filesystem allows cross-silo reads | Privacy/data-isolation failure | Per-site roots, allowlists, permissions, container mount checks, and tests. |
| SLURM timeout or preemption leaves partial checkpoints | Corrupted aggregation | Attempt-scoped directories, checksums, atomic publish, and no partial-update return. |
| Inconsistent references/configs across sites | Non-comparable model updates | Bundle provenance hashes and reject mismatches before local training. |
| Current manifest is not yet a five-silo training manifest | Invalid scientific comparison | Generate per-silo train/validation/test manifests from the family-safe assignments and validate eligibility. |

## Recommended file-level changes

Reuse and parameterize `workflows/deepvariant_centralized/dv_central_pipeline.nf` and `nextflow.config`; do not fork the training logic initially. Add the adapter/runner/checkpoint/schema modules listed in `04_ADAPTER_DESIGN.md`, plus tests and a federated config. Add a thin site-client SLURM wrapper only if cluster policy requires the ClientApp to run inside an allocation.
