# Federated Variant Calling — Flower orchestration layer

This is an infrastructure proof of concept, not a genomic model. Five logical
ancestry-enriched silos (`AFR`, `AMR`, `EAS`, `EUR`, `SAS`) train a small
PyTorch classifier through weighted FedAvg. Only model parameters, example
counts, and approved scalar metrics cross the client/server boundary; raw
observations and predictions do not.

## Run

```bash
cd federated_variant_calling
pip install -e '.[test]'
bash scripts/run_local_test.sh
```

The command generates five site-local partitions, runs pytest, executes three
federated rounds, and validates `outputs/`. Each committed round has an
immutable `checkpoints/global_round_NNN.pt` plus a JSON sidecar and an event in
`server/rounds.jsonl`. `.pt` files are synthetic PyTorch checkpoints; they are
not DeepVariant TensorFlow checkpoints.

`server_app.py` exposes the modern Flower `ServerApp` when Flower >=1.21 is
installed, and also provides the deterministic offline acceptance runner used
by tests and login-node checks. `client_app.py` exposes `ClientApp` when the
same Flower runtime is installed. The local runner is intentionally strict:
all five configured clients must return one valid, finite, same-schema update
in every round.

Workflow execution is separate from aggregation. Use the standalone adapter
interface for the existing workflows:

```bash
PYTHONPATH=src python scripts/run_workflow.py --pipeline gatk_vqsr \
  --manifest /path/to/sample_map.tsv --reference /path/to/reference.fa \
  --output-root /path/to/run --config-file /path/to/config.sh --dry-run
```

The checked-in GATK workflow is a SLURM submission script, so the adapter
passes a validated `CONFIG_FILE` environment variable. The current DeepVariant
workflow is execution-only and fails closed with `unsupported_parameter` for
per-round output/checkpoint arguments that it does not expose. Neither GATK
VCFs nor DeepVariant workflow artifacts are sent to FedAvg.
The current implementation's local runner provides the same FedAvg orchestration used by the tests. Flower's `NumPyClient` boundary is defined in `client_app.py`; a deployment can connect it to a Flower `ServerApp`/FedAvg strategy without changing the adapter or data isolation boundary.

## Population-enriched siloing

The family-safe, population-enriched assignment tool and its experimental controls are documented in [`POPULATION_SILOING_README.md`](POPULATION_SILOING_README.md). Run it from the repository root with:

```bash
python3 federated_variant_calling/scripts/build_population_silos.py --help
```

The tool produces deterministic silo assignments, train/validation/test splits, relatedness audits, and per-silo distribution summaries. It is an assignment and diagnostics tool; it does not itself train DeepVariant or create joint-called VCFs.
