#!/usr/bin/env python3
"""Fail closed on central WES training input, runtime, and output paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.schemas import ContractError, SILO_IDS, path_is_within


def allowed_file(raw: str, root: Path, label: str) -> Path:
    path = Path(raw).expanduser().resolve(strict=True)
    if not path.is_file() or not path_is_within(path, root):
        raise ContractError(f"central {label} is missing or escapes its allowlist: {path}")
    return path


def validate_isolated_input_roots(raw: str, central_root: Path, runtime_root: Path) -> None:
    """Require disjoint central, client, and locked-test input roots."""
    roots_file = allowed_file(raw, runtime_root, "storage input roots map")
    try:
        value = json.loads(roots_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"storage input roots map is not valid JSON: {exc}") from exc
    expected_roots = set(SILO_IDS) | {"CENTRAL_BASELINE", "SERVER_EVAL"}
    if not isinstance(value, dict) or set(value) != expected_roots:
        raise ContractError(
            "storage input roots map must contain CENTRAL_BASELINE, SERVER_EVAL, "
            f"and exactly these sites: {list(SILO_IDS)}"
        )

    roots: dict[str, Path] = {}
    for owner in ("CENTRAL_BASELINE", *SILO_IDS, "SERVER_EVAL"):
        raw_root = value[owner]
        if not isinstance(raw_root, str) or not raw_root or not Path(raw_root).is_absolute():
            raise ContractError(f"{owner} input root must be an absolute path")
        roots[owner] = Path(raw_root).expanduser().resolve(strict=False)
    if roots["CENTRAL_BASELINE"] != central_root.resolve(strict=False):
        raise ContractError("storage input roots map disagrees with the central baseline input root")

    names = list(roots)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            left, right = roots[left_name], roots[right_name]
            if path_is_within(left, right) or path_is_within(right, left):
                raise ContractError(
                    f"input allowlists overlap for {left_name} and {right_name}; "
                    "central baseline, server evaluation, and each client need distinct non-nested roots"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--storage-input-roots-file", required=True)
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

    validate_isolated_input_roots(args.storage_input_roots_file, input_root, runtime_root)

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
    print("central training paths and central/client input-root separation passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ContractError) as exc:
        print(f"central training preflight failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
