#!/usr/bin/env python3
"""Seed one silo's reusable TFRecord example-count attestation from a completed round.

This does not read TFRecord payloads. The source counts come from the validated
DeepVariant dataset configs produced by a completed round, while the supplied
shard digests come from the frozen, read-only VM mount contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dataset_count(path: Path, expected_name: str) -> int:
    text = path.read_text(encoding="utf-8")
    if f'name: "{expected_name}"' not in text:
        raise ValueError(f"dataset config does not name {expected_name}: {path}")
    match = re.search(r"(?m)^num_examples:\s*(\d+)\s*$", text)
    if match is None or int(match.group(1)) < 1:
        raise ValueError(f"dataset config has no positive num_examples: {path}")
    return int(match.group(1))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-id", required=True, choices=["S1", "S2", "S3", "S4", "S5"])
    parser.add_argument("--assignment-id", required=True)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--validation-manifest", required=True, type=Path)
    parser.add_argument("--train-view-digest", required=True)
    parser.add_argument("--tune-view-digest", required=True)
    parser.add_argument("--train-dataset-config", required=True, type=Path)
    parser.add_argument("--tune-dataset-config", required=True, type=Path)
    parser.add_argument("--validation-examples-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.assignment_id):
        raise ValueError("assignment ID is not a safe cache key")
    for label, value in (("train-view", args.train_view_digest), ("tune-view", args.tune_view_digest)):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{label} digest must be a SHA-256 hex string")
    marker = json.loads(args.validation_examples_manifest.read_text(encoding="utf-8"))
    if marker.get("site_id") != args.site_id or marker.get("schema_version") != "1":
        raise ValueError("validation shard provenance belongs to another site or schema")
    train_count = dataset_count(args.train_dataset_config, f"{args.site_id}_train")
    tune_count = dataset_count(args.tune_dataset_config, f"{args.site_id}_tune")
    if tune_count != marker.get("num_examples"):
        raise ValueError("completed tune config count differs from the frozen shard provenance")
    payload = {
        "schema_version": 1,
        "status": "validated",
        "site_id": args.site_id,
        "assignment_id": args.assignment_id,
        "train_manifest_sha256": sha256(args.train_manifest),
        "validation_manifest_sha256": sha256(args.validation_manifest),
        "train_shards_sha256": args.train_view_digest,
        "tune_shards_sha256": args.tune_view_digest,
        "num_train_examples": train_count,
        "num_tune_examples": tune_count,
        "reference_sha256": marker["reference_sha256"],
        "parabricks_reference_sha256": marker["parabricks_reference_sha256"],
        "example_info_sha256": marker["example_info_sha256"],
        "source_example_info_sha256": marker["example_info_sha256"],
        "seeded_from_completed_round": True,
        "tune_provenance_sha256": sha256(args.validation_examples_manifest),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if prior != payload:
            raise ValueError(f"refusing to replace a different count attestation: {args.output}")
        return 0
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"site_id": args.site_id, "assignment_id": args.assignment_id,
                      "num_train_examples": train_count, "num_tune_examples": tune_count,
                      "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
