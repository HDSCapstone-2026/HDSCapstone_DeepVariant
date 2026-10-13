# 04 — Flower–Nextflow–SLURM adapter design

## Recommendation

Use **Approach B**:

```text
Flower ClientApp
    ↓
DeepVariantAdapter / round runner
    ↓ subprocess
Nextflow with silo + round + checkpoint parameters
    ↓ executor = slurm
SLURM DeepVariant training job
    ↓
Validated local checkpoint + metrics manifest
    ↓
DeepVariantAdapter converts the update to the Flower contract
    ↓
Flower client returns parameters, example count, and approved metrics
```

Approach A—calling a Python training function directly—is not available because the current DeepVariant training entrypoint is a shell command inside a Nextflow process (`dv_central_pipeline.nf:162-169`). Approach C—a persistent asynchronous job-management service—adds operational complexity that the current repository does not require. SLURM already provides durable job IDs and state; a client-local runner can poll those states.

## Required new modules/files

The following are the recommended implementation units; they do not yet exist in the repository.

| Path | Responsibility |
|---|---|
| `federated_variant_calling/src/federated_variant_calling/adapters/deepvariant.py` | Implement the real `FederatedModelAdapter` boundary for local DeepVariant rounds. |
| `federated_variant_calling/src/federated_variant_calling/checkpoint.py` | Read/write/version TensorFlow checkpoint bundles; validate variable names, shapes, dtypes, architecture hash, and `example_info.json`. |
| `federated_variant_calling/src/federated_variant_calling/nextflow_runner.py` | Construct and launch the parameterized Nextflow command; capture run ID, work directory, and completion state. |
| `federated_variant_calling/src/federated_variant_calling/slurm_runner.py` | Submit with `sbatch --parsable`, poll `squeue`/`sacct`, cancel with `scancel`, enforce timeouts, and collect logs. |
| `federated_variant_calling/src/federated_variant_calling/schemas.py` | Typed schemas for round requests, job records, checkpoint manifests, local results, and approved metrics. |
| `federated_variant_calling/src/federated_variant_calling/client_runtime.py` | Connect the Flower client lifecycle to the adapter and round runner. |
| `federated_variant_calling/configs/deepvariant_federated.yaml` | Five-silo paths, round policy, resources, checkpoint policy, timeouts, and metric allowlist. |
| `federated_variant_calling/slurm/flower_client.sbatch` | Optional thin controller wrapper if the client process itself must be placed on a compute node. |
| `federated_variant_calling/tests/test_deepvariant_adapter.py` | Unit tests using a fake runner and tiny checkpoint fixture; no genomic data required. |
| `federated_variant_calling/tests/test_slurm_runner.py` | Tests fake `sbatch`/`sacct` states, timeout, cancellation, retry, and malformed outputs. |

The existing `FederatedModelAdapter` in `adapters/base.py` can remain the abstract boundary, but its `Any` data type should become a typed round/checkpoint contract once implementation begins.

## Proposed interfaces

Illustrative interfaces:

```python
class DeepVariantAdapter(FederatedModelAdapter):
    def __init__(self, site_id: str, work_root: Path, runner: NextflowRunner,
                 checkpoint_store: CheckpointStore, policy: RoundPolicy): ...

    def get_parameters(self) -> list[np.ndarray]: ...
    def set_parameters(self, parameters: list[np.ndarray]) -> None: ...
    def train(self, data: LocalRoundData, config: Mapping[str, Any]) -> Mapping[str, float]: ...
    def evaluate(self, data: LocalRoundData) -> Mapping[str, float]: ...
```

The adapter should not pass BAMs, truth VCFs, or sample-level predictions to Flower. `data` should be a local manifest/path contract used only by the client process.

```python
class SlurmNextflowRunner:
    def submit(self, request: RoundRequest) -> JobRecord: ...
    def wait(self, job: JobRecord, timeout_seconds: int) -> JobResult: ...
    def cancel(self, job: JobRecord) -> None: ...
    def collect(self, job: JobRecord) -> LocalRoundResult: ...
```

## Round request schema

Every round should be represented by a durable manifest such as:

```json
{
  "experiment_id": "dv_federated_chr20_22",
  "round": 1,
  "site_id": "silo_AFR",
  "input_checkpoint": ".../global/round_0001/model_bundle.tar",
  "training_manifest": ".../silo_AFR/train_manifest.tsv",
  "validation_manifest": ".../silo_AFR/validation_manifest.tsv",
  "test_manifest": ".../silo_AFR/test_manifest.tsv",
  "reference": ".../GRCh38_full.fa",
  "config_hash": "sha256:...",
  "timeout_seconds": 86400
}
```

The test manifest must be present for evaluation but must never be included in `MakeExamplesTrain`.

## Nextflow changes required

The current pipeline hard-codes parameters and checkpoint files (`nextflow.config:1-12` and `dv_central_pipeline.nf:419-421`). It must accept at least:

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

The workflow should publish into an isolated path such as:

```text
<experiment_root>/sites/<silo_id>/rounds/<round_id>/
  examples/
  checkpoints/
  results/
  metrics/
  status.json
```

The process graph can be reused, but the following behavior must be made explicit:

- each silo's training branch uses only its own eligible train/validation manifest;
- each round starts from the server-supplied global checkpoint;
- the workflow writes a local update or checkpoint bundle, not just an inference checkpoint;
- metrics are written as one structured JSON document with status and provenance;
- output publication is atomic only after validation;
- the evaluation branch uses the unchanged silo test set and does not feed test examples into training.

## Checkpoint contract

The checkpoint bundle should include:

- TensorFlow variable names and ordered tensors or a documented serialized representation;
- variable shapes and dtypes;
- DeepVariant version/container digest;
- `dv_config.py` hash;
- `example_info.json` hash and channel list;
- reference/build and region identifiers;
- training seed and round/site identifiers;
- number of eligible training examples;
- source global checkpoint ID;
- checksum for every payload;
- local result status.

Use a temporary directory and atomic rename for completed bundles. Never let Flower read a checkpoint while Nextflow is still writing it.

The audit does not establish whether all DeepVariant optimizer slots and EMA variables are safe to average. This must be experimentally resolved. A conservative first pilot should define an explicit set of trainable variables and reconstruct EMA/inference artifacts locally, rather than blindly averaging every file in a TensorFlow checkpoint directory.

## Job lifecycle

1. Create `round_<r>/site_<s>/request.json`.
2. Validate all local paths against the site's allowlist.
3. Stage the input global bundle read-only.
4. Submit the parameterized Nextflow wrapper with `sbatch --parsable`.
5. Record the SLURM job ID and Nextflow run ID immediately.
6. Poll `squeue` while pending/running and `sacct` for terminal state.
7. On timeout, call `scancel`, write a terminal timeout record, and do not return an update.
8. On nonzero exit, collect stderr and mark the client failed; retry only with a new attempt directory.
9. Validate checkpoint metadata, checksums, metrics schema, and example count.
10. Atomically publish `result.json` and the local update bundle.
11. Return only approved parameters, training example count, and aggregate metrics to Flower.

Retries must never overwrite a previous attempt. A global round is complete only after the server receives the required number of valid updates and atomically writes the next global checkpoint.

## Metrics

The local result should contain:

- `site_id`, `round`, `attempt`, and timestamps;
- `slurm_job_id`, `nextflow_run_id`, and terminal states;
- eligible train/validation/test example counts;
- training duration and resource usage if available;
- training loss and validation loss;
- SNP and INDEL precision, recall, and F1 where truth evaluation is available;
- shared, silo-private, unseen, and unclassifiable variant strata;
- checkpoint ID, input checkpoint ID, update norm, and checksum;
- error code and log paths on failure.

Only aggregate metrics should cross the Flower boundary. The full local JSONL log remains in the silo output area.

## Concurrency

For the first implementation, use one client controller per silo and one active DeepVariant training job per silo per round. Do not submit multiple attempts for the same site/round concurrently. The Flower server should wait for a configured minimum set of valid clients and explicitly define behavior for missing clients; do not silently average stale or partial checkpoints.
