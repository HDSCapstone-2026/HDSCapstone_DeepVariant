# 07 — DeepVariant Flower smoke setup

The federated path is now wired as a separate Flower mode and a separate
Nextflow entrypoint. The centralized `dv_central_pipeline.nf` remains the
baseline. Before running on Cannon, create the checkpoint tensor policy from
the actual pinned DeepVariant checkpoint; tensor names are intentionally not
guessed in this repository.

## Tensor policy that must be frozen

Use the helper inside the same DeepVariant container used by `Train` to inspect
both the round-zero checkpoint and a representative trained checkpoint:

```bash
apptainer exec workflows/deepvariant_centralized/containers/deepvariant_latest-gpu.sif \
  python3 workflows/deepvariant_centralized/src/deepvariant_checkpoint_bridge.py inspect \
  --checkpoint-prefix workflows/deepvariant_centralized/checkpoints/wgs_pretrained/deepvariant.wgs.ckpt \
  > /tmp/deepvariant_round_zero_variables.json
```

The tensor-policy `shared_tensors` list is ordered and each entry maps the
Flower name to three TensorFlow checkpoint names. For ordinary model variables
all three names may match. If local training returns EMA tensors, set
`local_checkpoint_name` to the EMA checkpoint key and set
`template_checkpoint_name` to the regular model key that DeepVariant restores
for training. `initial_checkpoint_name` must exist in the pretrained
round-zero checkpoint. Include only floating point tensors that are part of
the chosen federated model state. The policy explicitly resets every other
checkpoint value, including optimizer state and counters, from round zero.

Create the initial Flower bundle with `checkpoint-kind initial`, and use the
same policy file for every client and the server. The server does not need
TensorFlow; each client materializes the aggregated arrays into its local
round-zero template inside the DeepVariant container.

For the first inventory pass, use the pretrained checkpoint prefix (the path
without `.index` or `.data-*`). After filling the policy and a small metadata
JSON, create the initial Flower bundle like this:

```bash
apptainer exec workflows/deepvariant_centralized/containers/deepvariant_latest-gpu.sif \
  python3 workflows/deepvariant_centralized/src/deepvariant_checkpoint_bridge.py export \
  --checkpoint-prefix workflows/deepvariant_centralized/checkpoints/wgs_pretrained/deepvariant.wgs.ckpt \
  --output-dir /path/to/flower/round_zero_bundle \
  --tensor-policy /path/to/deepvariant_tensor_policy.json \
  --metadata-json /path/to/round_zero_metadata.json \
  --checkpoint-kind initial
```

The deployment template is
`federated_variant_calling/configs/deepvariant_federated.yaml`. Replace its
`/REPLACE/...` paths with the Cannon checkout, shared output root, and a
train/validation manifest for each silo. Set
`DEEPVARIANT_FEDERATED_CONFIG` to that YAML for the Flower server and client
processes.

The Flower application is registered in `federated_variant_calling/pyproject.toml`.
With Flower 1.21–1.22 installed in the Cannon Python 3.10 environment, run the
local simulation inside a SLURM allocation with five supernodes:

```bash
cd federated_variant_calling
python -m pip install -e .
export DEEPVARIANT_FEDERATED_CONFIG="$PWD/configs/deepvariant_federated.yaml"
flwr run . --run-config "mode=deepvariant num-server-rounds=2" --stream
```

Flower reads app components and simulation settings from `pyproject.toml` and
runtime values from `--run-config`, as documented in [Flower's
guide](https://flower.ai/docs/framework/1.21/en/how-to-configure-pyproject-toml.html).

## Runtime flow

1. The Flower ServerApp loads the initial named-tensor bundle or resumes from
   the latest committed global bundle.
2. It selects all five configured logical silos. Each client identifies its
   silo using local Flower `site-id` and a local YAML `silo_sites` entry.
3. The client stages the server arrays and starts
   `dv_federated_pipeline.nf` with only that silo's train/validation manifest.
4. Nextflow generates pseudo-label examples from the configured 1KGP cohort
   VCFs, shuffles by silo and split, trains one local model, and exports the
   configured tensor update and `result.json` under the silo/round/attempt
   directory.
5. The server checks the five distinct silo IDs, round IDs, parent checkpoint
   IDs, tensor schemas, and positive training example counts. FedAvg uses those
   counts and commits an immutable global bundle only after all checks pass.

The Flower payload contains model arrays, the training-example count,
round lineage IDs, and approved scalar metrics. The per-silo result JSON and
checkpoint bundle remain in that silo's output root.

## Decisions still dependent on the Cannon checkpoint

- the exact shared tensor allowlist and order;
- whether EMA tensors are shared, and the source-to-training-variable mapping;
- the pinned DeepVariant container version/digest and matching `dv_config.py`
  and `example_info.json` hashes.

I still need the output of the Cannon `inspect` command for the pretrained
checkpoint and one representative trained checkpoint to fill the tensor-name
mapping and provenance hashes. If no trained checkpoint exists yet, run one
silo locally to produce the trained inventory, then finalize the EMA mapping
before the five-silo Flower round.

These are required inputs for a scientifically valid round-zero bundle. The
source code now validates them and rejects absent names, shape/dtype changes,
non-floating shared tensors, stale parent IDs, and incomplete client rounds.
