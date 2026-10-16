# 03 — Flower compatibility matrix

Status meanings:

- **Compatible:** directly supported by inspected code for the stated scope.
- **Partial:** a usable mechanism exists, but it is not connected to real DeepVariant federated training.
- **Missing:** the repository contains no implementation for the requirement.
- **Unknown:** the repository does not provide enough evidence to decide.

| Requirement | Status | Evidence | Audit finding |
|---|---|---|---|
| Local training invocation | Partial | `dv_central_pipeline.nf:162-169` invokes DeepVariant `train`; `adapters/base.py:5-18` defines a Python boundary. | DeepVariant can be launched by Nextflow shell, but no Python function or adapter launches it from Flower. |
| Model initialization from external global weights | Partial | `dv_central_pipeline.nf:138-169`, especially `:162-165`, uses `--config.init_checkpoint`; checkpoint inputs are fixed by `:419-421`. | The DeepVariant binary supports initialization, but the workflow does not accept a per-round global checkpoint parameter. |
| Checkpoint extraction | Partial | `dv_central_pipeline.nf:141-142` outputs `checkpoints`; `:225-231` reads `ema/checkpoint`. | Best EMA selection exists, but no exporter packages validated federated weights and metrics. |
| Model consistency | Partial/Unknown | All centralized tasks use the same image/config paths (`nextflow.config:35-59`; `dv_central_pipeline.nf:162-169`). | No cross-silo architecture/config hash, variable-order, dtype, or shape validation exists. Exact compatibility of all DeepVariant variables is therefore unverified. |
| Nextflow integration | Partial | Parameters are declared in `nextflow.config:1-12`; channels are built in `dv_central_pipeline.nf:365-397`. | Nextflow accepts paths and manifests, but no `silo_id`, `round_id`, external checkpoint bundle, or federated output contract is defined. |
| SLURM integration | Compatible for centralized execution; Partial for Flower | `nextflow.config:20-24` uses `executor='slurm'`; `dv_central_nextflow.sbatch:1-27` launches the controller. | The existing pipeline schedules tasks on SLURM. Flower has no safe submission/polling wrapper for a local round. |
| Asynchronous completion detection | Partial | Nextflow/SLURM naturally run tasks asynchronously; `dv_central_nextflow.sbatch:27` uses `-resume`. | No adapter maps `sbatch` IDs and Nextflow task states to Flower success, timeout, cancellation, or retry outcomes. |
| Data isolation | Partial | Synthetic per-site loading is explicit in `data.py:13-18,38-47`; test coverage is in `test_data_isolation.py:5-10`. | Real DeepVariant uses project paths and shared/reference/remote resources. There is no silo ACL, path allowlist, or production five-silo data contract. |
| Metrics return | Partial | Synthetic metrics are approved in `train.py:17-22`; CSV fields are in `metrics.py:6-13`; DeepVariant produces Hap.py files in `dv_central_pipeline.nf:312-342`. | No adapter parses local DeepVariant training/evaluation outputs into a round-scoped Flower metric schema. |
| FedAvg parameter aggregation | Partial for toy model; Missing for DeepVariant | `train.py:24-31` implements weighted NumPy FedAvg; `test_aggregation.py:4-6` tests it. | It only aggregates toy PyTorch arrays. TensorFlow DeepVariant checkpoint conversion and validation are absent. |
| Flower client/server communication | Missing/Unknown | `client_app.py:4-24` has optional `NumPyClient`/empty `ClientApp`; `server_app.py:9-14` only constructs a strategy when Flower is installed. | No actual SuperLink, SuperNode, ServerApp startup, port configuration, authentication, or production client registration is present. |
| Recovery and checkpoint safety | Partial | Nextflow `-resume` is documented; checkpoint pointer is read from `ema/checkpoint` (`dv_central_pipeline.nf:225-226`). | No round manifest, atomic global checkpoint commit, stale-client handling, update validation, or interrupted-round resume protocol exists. |
| Five-silo population assignment | Compatible as metadata | `build_population_silos.py` and `POPULATION_SILOING_README.md` define deterministic family-safe population-enriched assignments. | Assignment files are not wired into `params.training_samples` or the Flower client data root. |
| Fixed local/test evaluation | Partial | Current DeepVariant evaluation flow uses GIAB truth and confident BED (`dv_central_pipeline.nf:312-342`); silo README defines fixed splits. | The silo test partitions and shared/private/unseen variant categories are not consumed by the current Nextflow evaluation branch. |

## Model consistency requirements that must be made explicit

Before implementing FedAvg, the project must document and test:

1. exact DeepVariant image/version and `dv_config.py` version;
2. exact WGS architecture and `example_info.json` channel/shape contract;
3. ordered TensorFlow variable names, shapes, dtypes, and trainability;
4. whether optimizer slots and EMA variables are aggregated or reset locally;
5. whether the federated object is the raw checkpoint, EMA checkpoint, exported SavedModel, or a restricted trainable-variable bundle;
6. how the server reconstructs a valid inference checkpoint after aggregation; and
7. a compatibility hash included in every local update and global checkpoint manifest.

The current `ToyModelAdapter` uses `state_dict().values()` positional ordering (`adapters/toy_model.py:16-21`). That pattern is not sufficient for a cross-process TensorFlow checkpoint protocol.
