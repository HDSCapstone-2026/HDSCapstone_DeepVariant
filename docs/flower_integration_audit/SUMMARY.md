# Flower integration audit — executive summary

Audit date: 2026-10-08  
Branch: `alex/silo_creation`  
Audited commit: `c8328c7` (`feat:silo_creation-v2`)

## Architecture verdict

The current repository is **not directly compatible with federated DeepVariant training**. It contains:

1. a centralized, end-to-end DeepVariant fine-tuning and evaluation workflow using Nextflow and SLURM; and
2. a Flower proof-of-concept that federates a small PyTorch classifier over synthetic NumPy data.

The Flower harness demonstrates the orchestration pattern and a model-adapter boundary, but it does not load DeepVariant checkpoints, launch the DeepVariant Nextflow workflow, export DeepVariant weights, or aggregate TensorFlow checkpoints. The integration is therefore **partial at the infrastructure level and missing at the model/checkpoint boundary**.

The most important blocker is the absence of a stable, tested DeepVariant parameter contract: the repository has a TensorFlow checkpoint used by the Nextflow `Train` and `DeepVariantFineTuned` processes, while the Flower code currently exchanges NumPy arrays from a toy PyTorch `state_dict`. A separate pre-integration blocker is that the checked-in `environment_setup.sh` fails `bash -n`: the WGS checkpoint URL assignment contains spaces, the checkpoint setup has unclosed `if` blocks, and the checkpoint data shard expected by Nextflow is not downloaded by that script.

## Compatibility summary

| Area | Status | Finding |
|---|---|---|
| Centralized DeepVariant fine-tuning | Compatible | `dv_central_pipeline.nf` creates examples, shuffles them, fine-tunes a WGS checkpoint, and runs inference/evaluation. |
| Fresh environment setup | Missing until repaired | `environment_setup.sh` currently has a shell syntax error and does not fetch the checkpoint data shard consumed by the workflow. |
| Nextflow on SLURM | Compatible for centralized workflow | `nextflow.config` sets `executor = 'slurm'` and process-level resources. |
| Flower smoke-test orchestration | Compatible for synthetic model | The harness performs weighted FedAvg over three synthetic sites and records metrics. |
| Python model adapter boundary | Partial | `FederatedModelAdapter` exists, but only `ToyModelAdapter` is implemented. |
| Local DeepVariant launch from Flower | Missing | No Python runner submits or monitors a Nextflow/SLURM training job. |
| Global DeepVariant model initialization | Partial | DeepVariant accepts `--config.init_checkpoint`, but the path is static in the current workflow. |
| DeepVariant checkpoint export/import for FedAvg | Missing | No variable-order, dtype, architecture, or TensorFlow checkpoint serialization contract exists. |
| Per-silo data isolation | Partial | Synthetic site isolation is tested; real DeepVariant data remains project/global and remote-resource based. |
| Round lifecycle, timeout, retry, recovery | Partial | Nextflow has `-resume`; no federated round/job/checkpoint transaction protocol exists. |
| Flower SuperLink/SuperNode deployment | Missing/Unknown | No deployment configuration, authentication, port policy, or cluster networking implementation is present. |

## Recommended integration approach

Use **Approach B: Flower ClientApp → adapter → Nextflow subprocess → SLURM**, with one short-lived client controller per silo and no persistent custom service at this stage.

The adapter should:

1. receive a versioned global model bundle and round configuration;
2. stage it into a silo-local round directory;
3. submit a parameterized Nextflow workflow to SLURM;
4. poll the SLURM job and Nextflow completion state;
5. validate and atomically collect the local checkpoint and metrics;
6. convert the checkpoint into the agreed federated parameter representation; and
7. return only the model update, example count, and approved aggregate metrics to Flower.

This reuses the existing DeepVariant commands, containers, reference resources, checkpoint selection logic, and evaluation processes. It avoids a persistent job-management service until actual cluster networking or throughput requirements justify one.

## Existing components that can be reused

- Nextflow process graph in `workflows/deepvariant_centralized/dv_central_pipeline.nf`.
- SLURM executor and per-process resource settings in `workflows/deepvariant_centralized/nextflow.config`.
- DeepVariant `make_examples`, `train`, and `run_deepvariant` invocations.
- EMA checkpoint selection through `ema/checkpoint`.
- Singularity images and conda environments described by `environment_setup.sh`.
- Family-safe, population-enriched silo assignments in `workflows/deepvariant_federated/flower_app/scripts/build_population_silos.py`.
- Flower-facing adapter interface in `workflows/deepvariant_federated/flower_app/src/federated_variant_calling/adapters/base.py`.
- Synthetic FedAvg weighting and metrics schema as a prototype.

## Missing components

- A real `DeepVariantAdapter`.
- A stable TensorFlow checkpoint-to-federated-parameters contract.
- Nextflow parameters for `silo_id`, `round_id`, global checkpoint, local manifest, and output directory.
- A SLURM/Nextflow job runner with polling, timeout, cancellation, retries, and atomic artifact collection.
- Five-silo data-root and access-control contracts.
- Flower SuperLink/SuperNode deployment and cluster networking configuration.
- Federated round manifests, checkpoint registry, and recovery tests.
- Evaluation logic that preserves fixed silo test sets and shared/private/unseen variant categories.

## First three engineering tasks

1. **Repair and freeze the training environment/model contract.** Fix the checked-in setup script, confirm the exact DeepVariant version, checkpoint variables, `example_info.json`, channel layout, architecture/config hash, dtype policy, and whether FedAvg will aggregate full variables or a restricted trainable-variable subset.
2. **Parameterize the existing Nextflow workflow.** Add explicit inputs for silo manifests, round directories, global checkpoint bundles, and output paths; prove one silo can run from an externally supplied checkpoint without changing the centralized baseline.
3. **Build and test the adapter lifecycle.** Implement checkpoint packaging, `sbatch` submission/polling/cancellation, atomic result validation, and structured metrics before connecting five clients to Flower.

See the detailed evidence and design in the other files in this directory.
