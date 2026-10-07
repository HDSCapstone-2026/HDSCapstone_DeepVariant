# Federated Variant Calling — Flower Test Harness

This is an infrastructure proof of concept, not a genomic model. Three synthetic, heterogeneous site datasets train a small PyTorch classifier through weighted FedAvg. Only model parameters, example counts, and approved scalar metrics cross the client/server boundary; raw observations and predictions do not.

## Run

```bash
cd federated_variant_calling
pip install -e '.[test]'
bash scripts/run_local_test.sh
```

The command generates site-local data, runs pytest, executes three federated rounds, and validates `outputs/`. The future DeepVariant integration point is `FederatedModelAdapter`: replace `ToyModelAdapter` with `DeepVariantAdapter` while preserving client/server orchestration. Future site data can be laid out as `data/site_N/{bam,truth,reference}/`.

The current implementation's local runner provides the same FedAvg orchestration used by the tests. Flower's `NumPyClient` boundary is defined in `client_app.py`; a deployment can connect it to a Flower `ServerApp`/FedAvg strategy without changing the adapter or data isolation boundary.

## Population-enriched siloing

The family-safe, population-enriched assignment tool and its experimental controls are documented in [`POPULATION_SILOING_README.md`](POPULATION_SILOING_README.md). Run it from the repository root with:

```bash
python3 federated_variant_calling/scripts/build_population_silos.py --help
```

The tool produces deterministic silo assignments, train/validation/test splits, relatedness audits, and per-silo distribution summaries. It is an assignment and diagnostics tool; it does not itself train DeepVariant or create joint-called VCFs.
