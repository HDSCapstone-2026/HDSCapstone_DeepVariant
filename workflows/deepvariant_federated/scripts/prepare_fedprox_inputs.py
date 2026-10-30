#!/usr/bin/env python3
"""Validate a committed global bundle and extract its trainable model tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output-npz", required=True, type=Path)
    parser.add_argument("--output-schema", required=True, type=Path)
    parser.add_argument("--expected-schema-hash", required=True)
    parser.add_argument("--expected-source-model-id", required=True)
    args = parser.parse_args()

    manifest_path = args.bundle / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("round-start bundle is missing manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "validated" or manifest.get("bundle_type") != "global_checkpoint":
        raise SystemExit("round-start bundle is not a committed global checkpoint")
    gate = manifest.get("compatibility_gate", {})
    if gate.get("status") != "passed" or any(
            gate.get(name, {}).get("status") != "passed"
            or not re.fullmatch(r"[a-f0-9]{64}", str(gate.get(name, {}).get("evidence_sha256", "")))
            for name in ("round_trip", "restore_smoke", "inference_smoke")):
        raise SystemExit("round-start bundle has not passed all checkpoint gates")
    if manifest.get("schema_hash") != args.expected_schema_hash:
        raise SystemExit("round-start checkpoint schema hash mismatch")
    if manifest.get("model_id") != args.expected_source_model_id and manifest.get("checkpoint_id") != args.expected_source_model_id:
        raise SystemExit("round-start checkpoint ID differs from Flower fit configuration")
    payload = (args.bundle / manifest.get("payload_file", "")).resolve(strict=False)
    if args.bundle.resolve(strict=False) not in payload.parents or not payload.is_file():
        raise SystemExit("round-start bundle payload is missing or escapes the bundle")
    if not re.fullmatch(r"[a-f0-9]{64}", str(manifest.get("payload_sha256", ""))) or sha256(payload) != manifest["payload_sha256"]:
        raise SystemExit("round-start checkpoint payload checksum mismatch")

    supported_classes = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    selected = [item for item in manifest.get("variables", [])
                if item.get("variable_class") in supported_classes]
    trainable = [item for item in selected if item["variable_class"] == "trainable_weight"]
    if not trainable or any(not item.get("model_variable_name") for item in selected):
        raise SystemExit("checkpoint schema must map every federated model variable to DeepVariant")
    names_by_class = {}
    for item in selected:
        names_by_class.setdefault(item["variable_class"], []).append(item["model_variable_name"])
    if any(len(names) != len(set(names)) for names in names_by_class.values()):
        raise SystemExit("checkpoint schema contains duplicate variable names within a model state class")
    archive = np.load(payload, allow_pickle=False)
    expected_keys = {item.get("payload_key") for item in selected}
    if set(archive.files) != {item.get("payload_key") for item in manifest.get("variables", [])}:
        raise SystemExit("bundle payload tensors do not match the complete approved schema")
    output_arrays = {}
    for index, item in enumerate(selected):
        value = archive[item["payload_key"]]
        if list(value.shape) != item.get("shape") or str(value.dtype) != item.get("dtype"):
            raise SystemExit(f"round-start tensor differs from schema: {item['name']}")
        if hashlib.sha256(value.tobytes(order="C")).hexdigest() != manifest.get("tensor_sha256", {}).get(item["name"]):
            raise SystemExit(f"round-start tensor checksum mismatch: {item['name']}")
        output_arrays[f"tensor_{index:05d}"] = value
        item["round_start_index"] = index
    if args.output_npz.exists() or args.output_schema.exists():
        raise SystemExit("refusing to overwrite immutable FedProx round-start files")
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_npz, **output_arrays)
    schema = {
        "schema_hash": manifest["schema_hash"],
        "bundle_schema_version": manifest["bundle_schema_version"],
        "optimizer_state_policy": manifest["optimizer_state_policy"],
        "ema_inference_policy": manifest["ema_inference_policy"],
        "deepvariant_version": manifest["deepvariant_version"],
        "container_image_digest": manifest["container_image_digest"],
        "dv_config_sha256": manifest["dv_config_sha256"],
        "reference_build": manifest["reference_build"],
        "channel_list": manifest["channel_list"],
        "example_info_sha256": manifest["example_info_sha256"],
        "initial_checkpoint_files": manifest["initial_checkpoint_files"],
        "variables": selected,
        "round_start_checkpoint_id": args.expected_source_model_id,
        "round_start_payload_sha256": manifest["payload_sha256"],
    }
    args.output_schema.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"schema_hash": schema["schema_hash"], "federated_variables": len(selected),
                      "proximal_variables": len(trainable),
                      "round_start_checkpoint_id": args.expected_source_model_id}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
