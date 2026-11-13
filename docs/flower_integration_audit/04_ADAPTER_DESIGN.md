# 04 — Flower–Nextflow–SLURM adapter design

## Recommendation

Use **Approach B**:

```text
Flower ClientApp
    ↓
DeepVariantFederatedAdapter / round runner
    ↓ subprocess
Nextflow with silo + round + checkpoint parameters
    ↓ executor = slurm
SLURM DeepVariant training job
    ↓
Validated local checkpoint + metrics manifest
    ↓
DeepVariantFederatedAdapter converts the update to the Flower contract
    ↓
Flower client returns parameters, example count, and approved metrics
```

Approach A—calling a Python training function directly—is not available because the current DeepVariant training entrypoint is a shell command inside a Nextflow process (`dv_central_pipeline.nf:162-169`). Approach C—a persistent asynchronous job-management service—adds operational complexity that the current repository does not require.

## Required new modules/files

The following are the implementation units. Some already exist for synthetic or workflow-only operation and must be extended without changing those paths' contracts.

| Path | Responsibility |
|---|---|
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/adapters/deepvariant_federated.py` | New `FederatedModelAdapter` for local DeepVariant rounds. Keep `adapters/deepvariant.py` as the existing execution-only `WorkflowAdapter`. |
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/deepvariant_checkpoint.py` | New DeepVariant tensor bundle codec; validate variable names, shapes, dtypes, architecture hash, and `example_info.json`. Keep the existing synthetic `checkpoint.py` contract separate. |
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/runners/nextflow.py` | Extend the existing runner to construct and launch the parameterized Nextflow command; capture run ID, work directory, and completion state. |
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/runners/slurm.py` | Extend only if needed for client-controller allocation/submission; poll `squeue`/`sacct`, cancel with `scancel`, enforce timeouts, and collect logs. Do not wrap Nextflow task submissions in another `sbatch` layer. |
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/schemas.py` | Extend existing typed workflow schemas with round requests, checkpoint manifests, local results, and approved metrics. |
| `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/client_runtime.py` | New runtime dispatch connecting the Flower client lifecycle to the selected adapter and round runner. |
| `workflows/deepvariant_federated/flower_app/configs/deepvariant_federated.yaml` | Five-silo paths, round policy, resources, checkpoint policy, timeouts, and metric allowlist. |
| `workflows/deepvariant_federated/flower_app/slurm/flower_client.sbatch` | Optional thin controller wrapper if the client process itself must be placed on a compute node. |
| `workflows/deepvariant_federated/flower_app/tests/test_deepvariant_federated_adapter.py` | Unit tests using a fake runner and tiny checkpoint fixture; no genomic data required. |
| `workflows/deepvariant_federated/flower_app/tests/test_slurm_runner.py` | Tests fake `sbatch`/`sacct` states, timeout, cancellation, retry, and malformed outputs. |

The existing `FederatedModelAdapter` in `adapters/base.py` can remain the abstract boundary, but its `Any` data type should become a typed round/checkpoint contract once implementation begins.

## Proposed interfaces

Illustrative interfaces:

```python
class DeepVariantFederatedAdapter(FederatedModelAdapter):
    def __init__(self, site_id: str, work_root: Path, runner: NextflowRunner,
                 bundle_codec: DeepVariantBundleCodec, policy: RoundPolicy): ...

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
  "round_id": 1,
  "site_id": "silo_AFR",
  "attempt_id": "attempt_001",
  "parent_checkpoint_id": "global_round_000",
  "input_checkpoint_bundle": ".../global/global_round_000/",
  "training_manifest": ".../silo_AFR/train_manifest.tsv",
  "validation_manifest": ".../silo_AFR/validation_manifest.tsv",
  "reference": ".../GRCh38_full.fa",
  "config_hash": "sha256:...",
  "timeout_seconds": 86400
}
```

Test data is excluded from the round request and from all training-mode example generation, shuffling, tuning, and training. The final global model is evaluated against the fixed test manifest locally after training, through the inference/benchmark path.

## Nextflow changes required

The current pipeline hard-codes parameters and checkpoint files (`nextflow.config:1-12` and `dv_central_pipeline.nf:419-421`). It must accept at least:

```text
--silo_id
--round_id
--training_manifest
--validation_manifest
--global_checkpoint_bundle
--output_root
```

The workflow should publish into an isolated path such as:

```text
<experiment_root>/sites/<silo_id>/rounds/<round_id>/<attempt_id>/
  examples/
  checkpoints/
  results/
  metrics/
  status.json
```

The process graph can be reused, but the following behavior must be made explicit:

- each of the five logical silos is built using the existing family-safe builder and documented population-mixing policy;
- each silo's training branch combines all its eligible sample examples by `(silo_id, split)` and uses only its own train/validation manifests;
- each round starts from the server-supplied global checkpoint;
- Flower carries full shared model weights, averaged by actual DeepVariant training-example counts; local optimizer state is excluded from aggregation and reset for each round;
- the workflow writes a local full-shared-weight update bundle with the parent checkpoint ID, not just an unrelated inference checkpoint;
- metrics are written as one structured JSON document with status and provenance;
- output publication is atomic only after validation;
- test data is absent from the training-round workflow; final evaluation uses the unchanged silo test set after training and does not feed test examples into training.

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

The audit does not establish which EMA, BatchNorm, and other non-trainable tensors must be included in the full shared model state, or how DeepVariant's trainer reconstructs them. Phase 0 must resolve this experimentally. Average the documented full shared model state only; do not average optimizer slots, counters, or every file in a TensorFlow checkpoint directory by default. Reset local optimizer state each round.

## Job lifecycle

1. Create `sites/<silo>/rounds/<r>/<attempt>/request.json`; round 1 consumes `global_round_000` and produces a candidate `global_round_001` update.
2. Validate all local paths against the site's allowlist.
3. Stage the input global bundle read-only.
4. For the first same-cluster pilot, run the Flower server and five logically isolated silo clients in one SLURM allocation. Each client launches Nextflow directly, and Nextflow submits its workflow tasks through the SLURM executor.
5. For multi-process deployment, launch a client controller allocation with `sbatch --parsable` only if required by cluster policy; that client launches Nextflow directly. Record the controller job ID, if used, and Nextflow run ID immediately. Do not submit the Nextflow workflow as another wrapper job when it already manages SLURM tasks.
6. Poll a SLURM-hosted client controller with `squeue`/`sacct`; for the single-allocation pilot, wait on the Nextflow controller process, which tracks its SLURM tasks.
7. On timeout, cancel the client controller and its outstanding Nextflow/SLURM tasks, write a terminal timeout record, and do not return an update.
8. On nonzero exit, collect stderr and mark the client failed; retry only with a new attempt directory.
9. Validate checkpoint metadata, checksums, metrics schema, and example count.
10. Atomically publish `result.json` and the local update bundle.
11. Return only approved parameters, training example count, and aggregate metrics to Flower.

Retries must never overwrite a previous attempt. A global round is complete only after the server receives the required number of valid updates and atomically writes the next global checkpoint.

## Metrics

The local result should contain:

- `site_id`, `round`, `attempt`, and timestamps;
- `slurm_job_id`, `nextflow_run_id`, and terminal states;
- actual eligible train-example count and validation-example count;
- training duration and resource usage if available;
- training loss and validation loss;
- checkpoint ID, input checkpoint ID, update norm, and checksum;
- error code and log paths on failure.

Only aggregate metrics should cross the Flower boundary. The full local JSONL log remains in the silo output area.

Do not include test example counts or test metrics in a round request or round result. Produce a separate final-evaluation result after training, with SNP/INDEL metrics and shared, silo-private, unseen, and unclassifiable variant strata.

## Concurrency

For the first implementation, use five clients, one per logical silo on the same SLURM cluster, and one active DeepVariant training job per silo per round. All five clients must return valid updates before a round commits. Do not submit multiple attempts for the same site/round concurrently. The Flower server must bind each update to the configured silo identity, round, and parent checkpoint; never average stale or partial updates.
