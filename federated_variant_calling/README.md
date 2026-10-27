# Federated Variant Calling — Flower orchestration layer

This package contains two distinct paths. The original infrastructure proof of
concept trains a small synthetic PyTorch classifier through weighted FedAvg;
that is not genomic federation. A separate DeepVariant integration now has
Flower site dispatch, a round-pinned DeepVariant FedProx source hook, weighted
aggregation, and a server inference/hap.py controller. Those new components
remain behind explicit runtime/data gates described below.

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

`server_app.py` and `client_app.py` contain the original synthetic Flower
demo. The DeepVariant-specific implementation is kept in its own package:

```text
src/federated_variant_calling/
  adapters/                    # workflow adapters, including site-local DeepVariant launch
  deepvariant_federated/
    config.py                  # strict federation config and timeout validation
    proximal.py                # FedProx objective and weighted tensor aggregation helpers
    rounds.py                  # immutable attempt and status records
    client.py                  # schema checks and site-local Nextflow round dispatch
    flower_client.py           # Flower NumPyClient transport
    strategy.py                # strict FedProx Flower server strategy
    server.py                  # checkpoint lifecycle and server evaluation controller
  runners/                     # shared SLURM and Nextflow process runners
  schemas.py                   # shared requests, results, and path contracts
  client_main.py               # stable installed CLI wrapper
  server_main.py               # stable installed CLI wrapper
```

The DeepVariant package is separate from the synthetic FedAvg demo. Shared
workflow runners, monitoring, and request schemas remain reusable at the
parent package level. The installed command names continue to resolve through
the small `client_main.py` and `server_main.py` wrappers. The local synthetic
runner is intentionally strict: all five configured clients must return one
valid, finite, same-schema update in every round.

Workflow execution is separate from aggregation. Use the standalone adapter
interface for the existing workflows:

```bash
PYTHONPATH=src python scripts/run_workflow.py --pipeline gatk_vqsr \
  --manifest /path/to/sample_map.tsv --reference /path/to/reference.fa \
  --output-root /path/to/run --config-file /path/to/config.sh --dry-run
```

The checked-in GATK workflow is a SLURM submission script, so the adapter
passes a validated `CONFIG_FILE` environment variable. The centralized
DeepVariant adapter still fails closed for per-round output/checkpoint
arguments its baseline workflow does not expose. The separate
`workflows/deepvariant_federated` path has its own Flower client dispatch and
round-scoped Nextflow parameters. Neither GATK VCFs nor workflow artifacts are
sent to the synthetic FedAvg runner.
The local synthetic runner is still FedAvg. It must not be used as evidence for
the separate DeepVariant FedProx workflow.

## DeepVariant FedProx integration status

The separate implementation area is [`../workflows/deepvariant_federated/README.md`](../workflows/deepvariant_federated/README.md). The DeepVariant Flower client dispatch and source-patched proximal loss are implemented in that path. The patch inserts the proximal penalty in DeepVariant 1.10's gradient-tape loss and the server uses example-count-weighted averaging over approved trainable, EMA, and non-trainable state tensors. The proximal penalty applies only to trainable weights. Neither the exact pinned-container patch run nor the optimizer-step comparison has been executed on Cannon. Do not label a run FedProx until the runtime evidence exists.

The checkpoint gate is still blocked because the raw trainable tensors, EMA inference tensors, and any non-trainable inference state have not been experimentally mapped and round-tripped. The WES input manifests are also not staged or audited. The workflow correctly refuses to train until both gates are validated. No WES or federated performance result is available.

The guarded strategy requires a server-provisioned `ClientProxy.cid` to site allowlist, rejects mismatches with the client-reported site, and carries each committed checkpoint ID into the following round. The server operator must provision that identity map from trusted site registration before starting the server.

## Population-enriched siloing

The generic `build_population_silos.py` tool and its historical train/test
controls are documented in [`POPULATION_SILOING_README.md`](POPULATION_SILOING_README.md).
The 1KGP WES pilot has a separate cohort allocator: it first holds out a
family-disjoint 20% test set, then divides the remaining 80% into a 60% central
pretraining subset and 40% across five federated silos. The centralized
comparator uses the full 80% development pool. Use the pilot-specific tools:

```bash
python3 workflows/deepvariant_federated/scripts/build_1kgp_cohort_assignments.py --help
python3 workflows/deepvariant_federated/scripts/build_1kgp_manifests.py --help
```

Do not use the generic splitter's default test partition for this WES pilot; it
would create a second role layout and violate the configured central/federated
allocation.
