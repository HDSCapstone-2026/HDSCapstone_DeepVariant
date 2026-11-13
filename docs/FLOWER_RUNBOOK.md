# Flower runbook

## Offline synthetic acceptance

From the repository root:

```bash
cd workflows/deepvariant_federated/flower_app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
bash scripts/run_local_test.sh
```

The test creates five synthetic partitions, runs three rounds with all five
clients, verifies the existing unit tests, writes checkpoints and events, and
validates the result directory. Run it from a clean output directory or use a
new output path so old CSV rows are not mistaken for a fresh experiment.

To run the server directly:

```bash
PYTHONPATH=src python - <<'PY'
import yaml
from federated_variant_calling.data import generate_synthetic_data
from federated_variant_calling.server_app import run_federated

with open('configs/flower.yaml') as handle:
    config = yaml.safe_load(handle)
generate_synthetic_data(
    num_clients=5,
    samples_per_site=config['data']['samples_per_site'],
    num_features=config['data']['num_features'],
    seed=config['experiment']['seed'],
    data_root='data',
)
run_federated(config, data_root='data', output_dir='outputs/flower_synthetic_smoke')
PY
```

Expected committed rounds are `000` through `003`; round `000` is the initial
model and rounds `001`–`003` are FedAvg results. Inspect:

```bash
python scripts/validate_results.py outputs/flower_synthetic_smoke
cat outputs/flower_synthetic_smoke/server/rounds.jsonl
cat outputs/flower_synthetic_smoke/summary/experiment_summary.json
```

## Workflow dry run

Use dry-run by default on a login node:

```bash
PYTHONPATH=src python scripts/run_workflow.py \
  --pipeline gatk_vqsr \
  --manifest /path/to/sample_map.tsv \
  --reference /path/to/GRCh38.fa \
  --output-root /path/to/results/run_001 \
  --config-file /path/to/workflows/gatk_joint_vqsr/config/config.sh \
  --dry-run
```

Use `--execute` only after the paths, SLURM account/partition, resource
bundles, and output allowlist have been reviewed. The controller itself is a
lightweight process; the GATK script submits the compute jobs. Do not put a
GPU allocation around the controller or add nested `sbatch` layers.

DeepVariant dry-run requests that require a per-round output directory or
checkpoint return `unsupported_parameter` until the centralized workflow is
explicitly parameterized in a separate change.

## SLURM smoke wrapper

```bash
sbatch --export=ALL,PROJECT_ROOT="$PWD" \
  workflows/deepvariant_federated/flower_app/slurm/flower_test.sbatch
```

This is optional and requires an environment with the declared Python
dependencies. No genomic workflow is submitted by the synthetic smoke test.

