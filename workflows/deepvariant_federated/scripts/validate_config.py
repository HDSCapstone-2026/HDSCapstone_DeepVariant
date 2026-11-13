#!/usr/bin/env python3
"""Validate federation configuration and reject unknown settings."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_PACKAGE = Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"
sys.path.insert(0, str(REPO_PACKAGE))

from federated_variant_calling.deepvariant_federated.config import load_federated_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_federated_config(args.config)
    print(f"validated config for experiment {config['experiment']['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
