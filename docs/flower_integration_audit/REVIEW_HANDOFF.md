# Flower integration audit — review handoff

This file consolidates the audit findings for review by another agent. It is a summary of the detailed documents in this directory; it does not authorize or implement source-code changes.

## Scope and repository state

- Branch audited: `alex/silo_creation`
- Audited commit: `c8328c7` (`feat:silo_creation-v2`)
- Repository: `HDSCapstone_DeepVariant`
- Audit type: read-only architecture audit
- Source/workflow changes made during audit: none

The audit covers the centralized DeepVariant Nextflow/SLURM pipeline, the Flower synthetic harness, the population silo builder, and the proposed integration boundary.

## Executive verdict

The repository contains two separate capabilities:

1. A centralized DeepVariant workflow that creates supervised examples, fine-tunes a pretrained WGS checkpoint, calls variants with stock and fine-tuned models, jointly genotypes with GLnexus, and evaluates with hap.py.
2. A Flower proof of concept that performs synthetic PyTorch FedAvg over local NumPy datasets.

They are not yet connected for federated DeepVariant training. The current Flower adapter boundary is reusable, but the real DeepVariant adapter, TensorFlow checkpoint exchange contract, Nextflow round parameters, SLURM lifecycle wrapper, five-client deployment, and production recovery logic are absent.

Recommended integration: **Flower ClientApp → local DeepVariant adapter → parameterized Nextflow → SLURM training job → validated checkpoint/metrics → Flower FedAvg**.

A persistent job-management service is not recommended for the first implementation because SLURM already supplies job identity and state, and the repository has no demonstrated service/networking requirement.

## Findings requiring attention

### Critical blockers

1. **No DeepVariant parameter contract.** Flower currently exchanges positional NumPy arrays from a toy PyTorch `state_dict`; DeepVariant uses TensorFlow checkpoints and EMA artifacts.
2. **No local job adapter.** The DeepVariant training command exists only inside a Nextflow process. No Python layer submits, polls, cancels, retries, or validates a local Nextflow/SLURM round.
3. **No per-round checkpoint input.** The current workflow reads fixed pretrained checkpoint paths rather than a Flower-supplied global checkpoint.
4. **Current training data is not five-silo data.** The checked-in training manifest contains one training sample (`NA12878`) and representative regions. The silo assignment output is metadata and is not consumed by Nextflow.
5. **Baseline setup failure.** `workflows/deepvariant_centralized/environment_setup.sh` fails `bash -n` because of unclosed `if` blocks. It also uses `WGS_CKPT_IDX = ...`, which is not valid Bash assignment syntax, and does not download the checkpoint data shard required by `dv_central_pipeline.nf`.

### Important partial capabilities

- Nextflow already uses the SLURM executor and defines process-specific CPU, memory, GPU, queue, and wall-time settings.
- DeepVariant training already accepts an initialization checkpoint through `--config.init_checkpoint`.
- The fine-tuned inference process already reads the current EMA checkpoint from `ema/checkpoint`.
- The Flower harness already has a model adapter interface, weighted FedAvg prototype, metric files, and synthetic data-isolation tests.
- The silo builder creates deterministic, family/relatedness-safe population-enriched assignments with configurable cross-population mixing.
- Nextflow `-resume` provides centralized task reuse, but it is not a federated round/checkpoint transaction protocol.

## Compatibility assessment

| Requirement | Assessment | Review conclusion |
|---|---|---|
| Local DeepVariant training invocation | Partial | Existing shell invocation must be wrapped by a runner. |
| External global model initialization | Partial | Existing flag is usable after path parameterization. |
| Checkpoint extraction | Partial | EMA selection exists; federated export/validation does not. |
| Model consistency | Partial/Unknown | Common image/config is present; variable and architecture validation is absent. |
| Nextflow silo/round integration | Partial | Existing params and channels need extension. |
| SLURM scheduling | Compatible centrally / Partial for Flower | Existing scheduler setup can be reused; lifecycle API is missing. |
| Async completion and failure handling | Partial | Nextflow is asynchronous, but no Flower-visible state machine exists. |
| Data isolation | Partial | Synthetic path isolation exists; real genomic filesystem/container isolation is unverified. |
| Metrics | Partial | DeepVariant/Hap.py outputs exist; no approved Flower result schema exists. |
| FedAvg aggregation | Partial for toy / Missing for DeepVariant | TensorFlow checkpoint aggregation is not implemented. |
| SuperLink/SuperNode communication | Missing/Unknown | No deployment, ports, identity, or authentication configuration exists. |
| Recovery | Partial | `-resume` exists; atomic federated checkpoints and stale-client policy do not. |

## Recommended implementation boundary

The other agent should preserve the current centralized workflow and add an adapter around it rather than rewrite DeepVariant training.

### New modules recommended

```text
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/adapters/deepvariant.py
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/checkpoint.py
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/runners/nextflow.py
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/runners/slurm.py
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/schemas.py
workflows/deepvariant_federated/flower_app/src/federated_variant_calling/client_runtime.py
workflows/deepvariant_federated/flower_app/configs/deepvariant_federated.yaml
workflows/deepvariant_federated/flower_app/slurm/flower_client.sbatch
```

The existing `workflows/deepvariant_centralized/dv_central_pipeline.nf` and `nextflow.config` should be parameterized rather than duplicated initially.

### Required Nextflow parameters

```text
--silo_id
--round_id
--training_manifest
--validation_manifest
--evaluation_manifest
--global_checkpoint_index
--global_checkpoint_data
--global_checkpoint_metadata
--output_root
```

### Required checkpoint metadata

Every model bundle should record:

- ordered variable names;
- shapes and dtypes;
- DeepVariant image/version or digest;
- `dv_config.py` hash;
- `example_info.json` hash and channel list;
- reference/build and region identifiers;
- source global checkpoint ID;
- site and round IDs;
- training example count;
- payload checksums;
- completion/status marker.

The aggregation policy for raw variables, optimizer slots, and EMA variables must be decided experimentally. Do not assume that every TensorFlow checkpoint file is safe to average.

## Proposed round lifecycle

1. Create an immutable site/round request manifest.
2. Validate all local paths against a site allowlist.
3. Stage the global checkpoint read-only.
4. Submit Nextflow with `sbatch --parsable`.
5. Persist SLURM and Nextflow IDs.
6. Poll `squeue`/`sacct` until completion, failure, cancellation, or timeout.
7. Cancel timed-out jobs with `scancel`.
8. Collect logs into an attempt-specific directory.
9. Validate checkpoint metadata, checksums, metrics, and example counts.
10. Atomically publish the local result.
11. Return only parameters, example count, and approved aggregate metrics to Flower.

Failed or retried attempts must never overwrite a previous attempt. A global checkpoint should be committed only after the required valid client updates have been received and validated.

## Deployment recommendation

### First test: single-cluster simulation

Run five isolated clients in one SLURM allocation or a controlled local simulation. This validates:

- checkpoint conversion;
- silo path isolation;
- round semantics;
- metric schemas;
- global checkpoint reconstruction;
- failure and retry behavior.

It does not validate inter-node Flower networking.

### Second test: multi-process cluster deployment

Only after the single-allocation test passes:

- place ServerApp/SuperLink in an approved long-lived controller allocation;
- run one client controller per silo;
- submit local GPU work through SLURM;
- verify outbound/inbound network policy, ports, DNS, client identity, authentication, and job lifetimes.

Do not assume compute nodes accept inbound connections or that login nodes may host long-lived services.

## Review checklist for the other agent

### Baseline correctness

- [ ] Repair `environment_setup.sh` syntax before integration testing.
- [ ] Download and checksum both WGS checkpoint shards.
- [ ] Confirm the centralized baseline still runs after setup repair.
- [ ] Confirm current DeepVariant image/config/reference versions.
- [ ] Confirm whether the current training process actually produces a valid EMA checkpoint and SavedModel.

### Model/checkpoint contract

- [ ] Enumerate TensorFlow variables, shapes, dtypes, and trainability.
- [ ] Decide how EMA and optimizer state are handled.
- [ ] Define a stable serialization format and compatibility hash.
- [ ] Prove checkpoint round-trip and local inference reload.
- [ ] Define update weighting by eligible training examples.

### Silo/data contract

- [ ] Generate per-silo train/validation/test manifests from the family-safe assignments.
- [ ] Confirm `data_role` and role overrides are respected.
- [ ] Enforce site path allowlists and independent writable directories.
- [ ] Keep test partitions unchanged and out of training.
- [ ] Define shared/private/unseen variant categories from training data only.

### Orchestration

- [ ] Parameterize Nextflow by site, round, checkpoint, manifest, and output root.
- [ ] Implement `sbatch` submission and `sacct`/`squeue` polling.
- [ ] Test timeout, cancellation, nonzero exit, retry, and partial-output cleanup.
- [ ] Avoid nested allocations and concurrent duplicate attempts.
- [ ] Add atomic result publication and checkpoint registry.

### Flower deployment

- [ ] Decide whether the first test uses simulation or real SuperLink/SuperNode processes.
- [ ] Verify cluster networking and approved ports.
- [ ] Define client identity/authentication.
- [ ] Define missing-client quorum and stale-update policy.
- [ ] Record global round, checkpoint, job, and metric events as JSONL.

## Detailed documents

- [01_CODEBASE_INVENTORY.md](01_CODEBASE_INVENTORY.md)
- [02_CURRENT_WORKFLOW.md](02_CURRENT_WORKFLOW.md)
- [03_COMPATIBILITY_MATRIX.md](03_COMPATIBILITY_MATRIX.md)
- [04_ADAPTER_DESIGN.md](04_ADAPTER_DESIGN.md)
- [05_DEPLOYMENT_ARCHITECTURE.md](05_DEPLOYMENT_ARCHITECTURE.md)
- [06_IMPLEMENTATION_PLAN.md](06_IMPLEMENTATION_PLAN.md)
- [SUMMARY.md](SUMMARY.md)
