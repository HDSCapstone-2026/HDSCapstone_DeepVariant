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
`workflows/deepvariant_federated/flower_app/configs/deepvariant_federated.yaml`. Replace its
`/REPLACE/...` paths with the Cannon checkout, shared output root, and a
train/validation manifest for each silo. Set
`DEEPVARIANT_FEDERATED_CONFIG` to that YAML for the Flower server and client
processes.

## Build per-silo train/validation manifests

The Cannon configuration is
`workflows/deepvariant_federated/flower_app/configs/deepvariant_federated.cannon.yaml`. First
rebuild assignments from the curated 3,202-sample manifest with
`--override-data-role train_validation_test`; the override promotes every row
in its input, so do not point it at the broader EDA manifest. The command below
uses the established seed, 20% cross-population mixing, 10% validation, and 20%
held-out test split. It then expands every train and validation sample in each
silo across one 1 Mb interval inside the configured confident BED on each of
chr20–22. Test rows go to separate files and are never given to Flower. This
full manifest has no group cap. For a temporary smaller connectivity smoke,
add `--max-groups-per-silo-split N` to the helper invocation; that selects
complete family groups deterministically.

```bash
cd "$HOME/HDSCapstone_DeepVariant"
SOURCE_MANIFEST="$PWD/eda/data/processed/sample_manifest_3202.tsv"
ASSIGNMENTS="$PWD/workflows/deepvariant_federated/flower_app/outputs/cannon_3202_silo_assignments.tsv"
SUMMARY="$PWD/workflows/deepvariant_federated/flower_app/outputs/cannon_3202_silo_summary.tsv"
DIAGNOSTICS="$PWD/workflows/deepvariant_federated/flower_app/outputs/cannon_3202_silo_diagnostics.json"
REGIONS="$PWD/workflows/deepvariant_federated/flower_app/outputs/cannon_chr20_22_smoke_regions.txt"
OUT="$PWD/workflows/deepvariant_federated/flower_app/outputs/cannon_3202_silo_manifests"
BED="$PWD/workflows/deepvariant_centralized/training_config/wgs_calling_regions.hg38.bed"
test "$(wc -l < "$SOURCE_MANIFEST")" -eq 3203
test -s "$BED"
mkdir -p "$OUT"

"$CONDA" run -n silo_builder python \
  workflows/deepvariant_federated/flower_app/scripts/build_population_silos.py \
  --manifest "$SOURCE_MANIFEST" \
  --output "$ASSIGNMENTS" \
  --summary-output "$SUMMARY" \
  --diagnostics-output "$DIAGNOSTICS" \
  --seed 20261007 \
  --cross-population-fraction 0.20 \
  --validation-fraction 0.10 \
  --test-fraction 0.20 \
  --override-data-role train_validation_test

"$CONDA" run -n silo_builder python - "$BED" "$REGIONS" <<'PY'
import sys
from pathlib import Path

bed_path, regions_path = map(Path, sys.argv[1:3])
wanted = {"chr20", "chr21", "chr22"}
intervals = {chrom: [] for chrom in wanted}
with bed_path.open() as handle:
    for line in handle:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        chrom, start, end = fields[0], int(fields[1]), int(fields[2])
        if chrom in intervals:
            intervals[chrom].append((start, end))

regions = []
for chrom in ("chr20", "chr21", "chr22"):
    merged = []
    for start, end in sorted(intervals[chrom]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    candidates = [(start, end) for start, end in merged if end - start >= 1_000_000]
    if not candidates:
        raise SystemExit(f"No 1 Mb confident interval for {chrom}; inspect BED contig names/coverage")
    start, end = max(candidates, key=lambda pair: (pair[1] - pair[0], -pair[0]))
    window_start = start + (end - start - 1_000_000) // 2
    regions.append(f"{chrom}:{window_start + 1}-{window_start + 1_000_000}")

regions_path.parent.mkdir(parents=True, exist_ok=True)
regions_path.write_text("".join(region + "\n" for region in regions))
print("Selected confident smoke regions:")
print("\n".join(regions))
PY

for SILO in silo_AFR silo_AMR silo_EAS silo_EUR silo_SAS; do
  "$CONDA" run -n silo_builder python \
    workflows/deepvariant_federated/flower_app/scripts/prepare_silo_training_manifest.py \
    --assignments "$ASSIGNMENTS" \
    --regions "$REGIONS" \
    --silo-id "$SILO" \
    --output "$OUT/${SILO}_train_validation.csv" \
    --test-output "$OUT/${SILO}_test.csv"
done
```

The Cannon YAML points at these five train/validation manifests. Each contains
all assigned train and validation members, across the listed intervals, from
exactly one silo. For a temporary bounded connectivity smoke, the helper also
supports `--max-groups-per-silo-split N`; it selects whole family assignment
groups deterministically. Do not use that option for the run intended to train
on every assigned member. Keep the separate test CSVs out of Flower and all
training-mode workflow inputs.

The Flower application is registered in `workflows/deepvariant_federated/flower_app/pyproject.toml`.
With Flower 1.21–1.22 installed in the Cannon Python 3.10 environment, run the
local simulation inside a SLURM allocation with five supernodes:

```bash
cd workflows/deepvariant_federated/flower_app
python -m pip install -e .
export DEEPVARIANT_FEDERATED_CONFIG="$PWD/configs/deepvariant_federated.cannon.yaml"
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

## Four-silo FedAvg smoke

The normal DeepVariant server path requires all five configured silos. For a
bounded adapter/FedAvg smoke only, `pyproject.toml` exposes the separate
`four-site-smoke` local federation (four Flower supernodes). The server accepts
four silos only when the temporary deployment YAML explicitly sets
`allow_reduced_federation_smoke: true` and lists exactly four unique silo IDs.
Keep its `storage_root` separate from the five-silo experiment so a four-site
aggregate cannot be mistaken for a committed pilot round. The default
`local-simulation` and five-silo server requirement remain unchanged.

For recovery after a client produced a complete local update but Flower did
not receive its reply, a temporary smoke YAML can explicitly replay that
clients' prior attempts instead of training them again. Set
`flower_reply_timeout_seconds: null` for this recovery smoke: Flower waits
until replies arrive from all selected clients, with no reply-wait deadline.
The default remains 3600 seconds when the setting is omitted. This is
independent of the per-client Nextflow `timeout_seconds`.

```yaml
flower_reply_timeout_seconds: null
reuse_completed_update_attempts:
  silo_AFR: attempt_53cc22f40ca1
  silo_AMR: attempt_36685b0a10a0
  silo_EUR: attempt_19144f921d64
  silo_SAS: attempt_1f7cb047e6f9
```

The runtime validates the attempt's round, silo, parent checkpoint, tensor
schema, payload checksum, training-example count, and the exact parent tensors
before returning it as that client's Flower update. Replace these attempt IDs
with the completed attempts for the run being recovered. The replay option
defaults to an empty mapping and is intended only when the retry uses the same
round inputs and training configuration. Keep each silo's `output_root`
pointing to the experiment root containing its attempt directory; the new
four-silo aggregation run should use a separate `storage_root`.
