#!/usr/bin/env python3
"""Fail closed on central WES training input, runtime, and output paths."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "federated_variant_calling" / "src"))
from federated_variant_calling.schemas import ContractError, path_is_within


def allowed_file(raw: str, root: Path, label: str) -> Path:
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_file() or not path_is_within(path, root):
        raise ContractError(f"central {label} is missing or escapes its allowlist: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--attempt-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dv-config", required=True)
    parser.add_argument("--checkpoint-index", required=True)
    parser.add_argument("--checkpoint-data", required=True)
    parser.add_argument("--make-examples-image", required=True)
    parser.add_argument("--training-image", required=True)
    parser.add_argument("--samtools", required=True)
    parser.add_argument("--singularity", required=True)
    parser.add_argument("--shuffle-python", required=True)
    parser.add_argument("--shuffle-script", required=True)
    args = parser.parse_args()

    input_root = args.input_root.expanduser().resolve(strict=True)
    runtime_root = args.runtime_root.expanduser().resolve(strict=True)
    attempt_root = args.attempt_root.expanduser().resolve(strict=True)
    output_root = args.output_root.expanduser().resolve(strict=False)
    if not attempt_root.is_dir():
        raise ContractError("central attempt root must already exist")
    if output_root == attempt_root or not path_is_within(output_root, attempt_root):
        raise ContractError("central output root must be nested beneath the unique attempt root")
    if output_root.exists() and any(output_root.iterdir()):
        raise ContractError("central output root is nonempty; use a fresh attempt")

    for label, value in (
        ("dv_config", args.dv_config),
        ("checkpoint index", args.checkpoint_index),
        ("checkpoint data", args.checkpoint_data),
    ):
        allowed_file(value, input_root, label)
    for label, value in (
        ("make-examples image", args.make_examples_image),
        ("training image", args.training_image),
        ("samtools", args.samtools),
        ("Singularity wrapper", args.singularity),
        ("shuffle Python", args.shuffle_python),
        ("shuffle script", args.shuffle_script),
    ):
        allowed_file(value, runtime_root, label)
    print("central training paths passed allowlist checks")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ContractError) as exc:
        print(f"central training preflight failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
