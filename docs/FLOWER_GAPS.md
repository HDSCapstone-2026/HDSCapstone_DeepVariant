# Flower implementation gaps and blockers

## Resolved in this milestone

- Five logical silo configuration with all-five participation.
- Real local SGD and weighted FedAvg on same-shaped synthetic PyTorch arrays.
- Strict update validation and round failure on any invalid client.
- Atomic checkpoint payload/sidecar writes, SHA-256 and schema validation.
- Restart from the last fully committed checkpoint.
- Append-only server round events and per-client CSV metrics.
- Typed workflow request/result contracts with path and metric validation.
- Safe argument-array controller with timeout and process-group cleanup.
- Explicit GATK and DeepVariant adapter boundaries.

## Current limitations

1. The local development environment used for source checks does not contain
   Flower, PyTorch, NumPy, pandas, scikit-learn, PyYAML, or pytest. Install the
   project extras before running the acceptance test; no dependency install or
   HPC job was performed automatically.
2. The modern Flower `ServerApp`/`ClientApp` entrypoints are guarded imports.
   Runtime verification must be done with the installed Flower version and
   its exact Message API. The declared lower bound is `flwr>=1.21`.
3. The current DeepVariant workflow does not expose a transaction-safe,
   per-round output root or a global TensorFlow checkpoint parameter. It is
   execution-only for this milestone; TensorFlow checkpoint FedAvg is not
   implemented.
4. The checked-in GATK workflow is a shell/SLURM dependency chain rather than
   a Nextflow entrypoint. Its adapter invokes the actual checked-in script via
   `CONFIG_FILE`; it does not claim GATK results are FedAvg-compatible.
5. No HPC workflow was submitted. Cannon execution requires a separately
   reviewed configuration, real resource paths, account/partition settings,
   and explicit approval.
6. The baseline
   `workflows/deepvariant_centralized/environment_setup.sh` remains outside
   this implementation because the audit identified syntax and checkpoint
   shard issues. Repairing it is a separate dependency.

## Required future work for real DeepVariant federation

- Define a versioned TensorFlow checkpoint schema: variable names, ordering,
  shapes, dtypes, optimizer/EMA state, and compatibility hash.
- Parameterize the DeepVariant workflow with validated per-round input and
  output paths while preserving its scientific logic.
- Define how training examples and checkpoint artifacts are counted and
  authenticated per silo.
- Add a conversion/aggregation adapter with checkpoint-level tests before any
  real federated training claim.
- Resolve cross-silo truth, reference, callability, and evaluation governance.

