# Flower orchestration architecture

Implementation branch: `alex/flower`  
Audit baseline: `c8328c7`  
Target: five logical silos (`AFR`, `AMR`, `EAS`, `EUR`, `SAS`) on a SLURM-managed HPC system.

## Two deliberately separate paths

The synthetic path is the only path that performs FedAvg. It runs a small
PyTorch classifier against five site-local partitions. A client returns
same-shaped parameters, a positive `num_examples`, and finite scalar metrics.
The server rejects partial, duplicate, stale, malformed, incompatible, or
non-finite updates before committing a round.

The workflow path executes an existing genomics workflow and returns a typed
`WorkflowResult`. VCFs, GVCFs, GATK recalibration artifacts, and DeepVariant
workflow outputs are never interpreted as Flower model weights.

```text
ServerApp / strict offline server
        | five validated updates
        v
  weighted FedAvg + checkpoint registry

ClientApp ---- synthetic mode ----> local PyTorch SGD
       \
        \--- workflow mode -------> typed adapter -> controller -> SLURM
```

## State and recovery

Each committed synthetic round writes:

```text
results/<experiment>/
  server/rounds.jsonl
  checkpoints/global_round_000.pt
  checkpoints/global_round_000.json
  checkpoints/global_round_001.pt
  checkpoints/latest.json
  rounds/global_metrics.csv
  clients/site_<n>_metrics.csv
```

Checkpoint payloads are written to a temporary file, flushed, fsynced, and
renamed. The metadata sidecar is also atomic and includes participant IDs,
example counts, model schema hash, checkpoint SHA-256, timestamps, and round
ID. Recovery loads only a payload with a valid committed sidecar. A stale or
partial payload is ignored.

`global_round_000.pt` is the deterministic initial synthetic model. It is not
a DeepVariant TensorFlow checkpoint.

## Flower compatibility

The project declares `flwr[simulation]>=1.21,<2` because the implementation
uses the modern `ServerApp`/`ClientApp` Message API imports documented for that
API family. The source checks whether Flower is importable and exposes the
modern `app` entrypoints only when it is installed. The deterministic
`run_federated` function is the offline acceptance path and supplies stricter
transaction/checkpoint checks than the basic application skeleton.

At implementation time, the current local environment reported Flower,
PyTorch, NumPy, pandas, scikit-learn, PyYAML, and pytest as unavailable. The
HPC or development environment must install the project before claiming a
runtime smoke test.

## Workflow boundary

`schemas.py` validates immutable run/silo/round identity, path allowlists,
finite metrics, status, and defensible example counts. Commands are argument
arrays with `shell=False`; arbitrary flags are rejected.

The checked-in GATK workflow is actually
`workflows/gatk_joint_vqsr/scripts/submit_pipeline.sh`, which submits a
dependency chain of SLURM jobs using `CONFIG_FILE`. The adapter therefore
invokes that exact script with a validated environment variable. The current
DeepVariant workflow is
`workflows/deepvariant_centralized/dv_central_pipeline.nf`; it does not expose
a per-round output-root or global-checkpoint contract. The adapter reports
`unsupported_parameter` for those missing controls instead of substituting
fixed centralized paths.

