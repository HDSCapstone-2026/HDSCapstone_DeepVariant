#!/usr/bin/env python3
"""Create provenance for the official DeepVariant 1.10.0 WES seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import canonical_config_hash, load_federated_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    config_hash = canonical_config_hash(config)
    record = {
        "bundle_type": "global_checkpoint",
        "source_global_model_id": args.checkpoint_id,
        "source_checkpoint_id": args.checkpoint_id,
        "checkpoint_id": args.checkpoint_id,
        "experiment_id": config["experiment"]["id"],
        "config_hash": config_hash,
        "round_id": 0,
        "eligible_examples": 0,
        "mu": None,
        "seed_source": "official_deepvariant_1.10.0_wes",
    }
    output = args.output.expanduser().resolve(strict=False)
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable provenance: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"provenance": str(output), "config_hash": config_hash,
                      "checkpoint_id": args.checkpoint_id}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
