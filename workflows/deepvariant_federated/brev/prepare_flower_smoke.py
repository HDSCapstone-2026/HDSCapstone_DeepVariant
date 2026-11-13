#!/usr/bin/env python3
"""Prepare a copied Flower app and generated toy partitions for Brev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys


def toml_string(value: str) -> str:
    # JSON strings use the same escaping rules needed for ordinary TOML strings.
    return json.dumps(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-project", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()

    source = args.source_project.expanduser().resolve(strict=True)
    run_root = args.run_root.expanduser().resolve()
    if not (source / "pyproject.toml").is_file() or not (source / "src/federated_variant_calling").is_dir():
        raise SystemExit(f"not a federated_variant_calling project root: {source}")
    if run_root.exists() and any(run_root.iterdir()):
        raise SystemExit(f"run directory is not empty: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)

    app_root = run_root / "flower_app"
    shutil.copytree(
        source,
        app_root,
        ignore=shutil.ignore_patterns(
            ".git", ".pytest_cache", "__pycache__", "*.pyc", "data", "outputs"
        ),
    )

    data_root = run_root / "synthetic_data"
    flower_output = run_root / "flower_output"
    client_output = run_root / "client_output"
    config_path = app_root / "pyproject.toml"
    config_text = config_path.read_text(encoding="utf-8")
    header = "[tool.flwr.app.config]\n"
    if config_text.count(header) != 1:
        raise SystemExit("expected exactly one [tool.flwr.app.config] table in copied Flower app")
    additions = "".join(
        (
            f"storage_root = {toml_string(str(flower_output))}\n",
            f"data-root = {toml_string(str(data_root))}\n",
            f"output-root = {toml_string(str(client_output))}\n",
            "seed = 42\n",
            "local_epochs = 1\n",
            "batch_size = 32\n",
            "learning_rate = 0.01\n",
        )
    )
    config_path.write_text(config_text.replace(header, header + additions, 1), encoding="utf-8")

    sys.path.insert(0, str(app_root / "src"))
    from federated_variant_calling.data import generate_synthetic_data

    generate_synthetic_data(
        num_clients=5,
        samples_per_site=500,
        num_features=20,
        seed=42,
        data_root=data_root,
    )

    metadata = {
        "status": "prepared",
        "purpose": "Brev software/GPU smoke only",
        "data": "generated synthetic binary-classification arrays; no genomic data",
        "flower_app": "copied from federated_variant_calling",
        "clients": 5,
        "rounds": 3,
        "aggregation": "Flower synthetic FedAvg",
        "data_root": str(data_root),
        "flower_output": str(flower_output),
    }
    (run_root / "smoke_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
