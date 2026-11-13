#!/usr/bin/env python3
"""Write provenance for a compatible centralized model checkpoint bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import canonical_config_hash, load_federated_config


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--model-id")
    parser.add_argument("--model-role", choices=("centralized_30_train_baseline", "centralized_stage35_baseline"))
    parser.add_argument("--source-checkpoint-id", default="official-deepvariant-1.10.0-wes")
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--training-dataset-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    default_role = "centralized_stage35_baseline" if config["cohort"]["roster_size"] == 35 else "centralized_30_train_baseline"
    model_role = args.model_role or default_role
    if ((config["cohort"]["roster_size"] == 35 and model_role != "centralized_stage35_baseline")
            or (config["cohort"]["roster_size"] == 70 and model_role != "centralized_30_train_baseline")):
        raise SystemExit("--model-role does not match the selected cohort config")
    model_id = args.model_id or model_role
    default_checkpoint_id = "centralized-finetuned-stage35-v1" if config["cohort"]["roster_size"] == 35 else "centralized-finetuned-30-train-v1"
    checkpoint_id = args.checkpoint_id or default_checkpoint_id
    train_manifest = args.training_manifest.expanduser().resolve(strict=True)
    validation_manifest = args.validation_manifest.expanduser().resolve(strict=True)
    train_config = args.training_dataset_config.expanduser().resolve(strict=True)
    match = re.search(r"(?m)^\s*num_examples:\s*(\d+)\s*$", train_config.read_text(encoding="utf-8"))
    if not match or int(match.group(1)) < 1:
        raise SystemExit("central training dataset config must contain a positive num_examples")
    record = {
        "bundle_type": "global_checkpoint",
        "source_global_model_id": args.source_checkpoint_id,
        "source_checkpoint_id": args.source_checkpoint_id,
        "checkpoint_id": checkpoint_id,
        "model_id": model_id,
        "experiment_id": config["experiment"]["id"],
        "config_hash": canonical_config_hash(config),
        "round_id": 0,
        "eligible_examples": int(match.group(1)),
        "mu": None,
        "model_role": model_role,
        "training_manifest_sha256": sha256(train_manifest),
        "validation_manifest_sha256": sha256(validation_manifest),
        "training_dataset_config_sha256": sha256(train_config),
        "test_manifest_used": False,
    }
    output = args.output.expanduser().resolve(strict=False)
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable provenance: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"provenance": str(output), "config_hash": record["config_hash"],
                      "checkpoint_id": checkpoint_id}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
