#!/usr/bin/env python3
"""Verify and reconstruct a named TensorFlow checkpoint from a tensor bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.schemas import path_is_within


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def schema_hash(schema: dict) -> str:
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    return digest_bytes(json.dumps(material, sort_keys=True, separators=(",", ":")).encode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--schema", required=True, type=Path)
    ap.add_argument("--output-prefix", required=True, type=Path)
    ap.add_argument("--input-allowlist-root", required=True, type=Path)
    ap.add_argument("--output-allowlist-root", required=True, type=Path)
    args = ap.parse_args()
    input_root = args.input_allowlist_root.expanduser().resolve(strict=False)
    output_root = args.output_allowlist_root.expanduser().resolve(strict=False)
    bundle = args.bundle.expanduser().resolve(strict=False)
    schema_path = args.schema.expanduser().resolve(strict=False)
    output_prefix = args.output_prefix.expanduser().resolve(strict=False)
    if not path_is_within(bundle, input_root) or not path_is_within(schema_path, input_root):
        raise SystemExit("bundle and schema must remain inside the approved input root")
    if not path_is_within(output_prefix, output_root):
        raise SystemExit("reconstructed checkpoint escapes the approved output root")
    manifest_path = (bundle / "manifest.json").resolve(strict=False)
    if not path_is_within(manifest_path, bundle) or not manifest_path.is_file():
        raise SystemExit("bundle manifest is missing or escapes the bundle directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("payload_file"), str) or not manifest["payload_file"]:
        raise SystemExit("bundle manifest has no payload file")
    payload = (bundle / manifest["payload_file"]).resolve(strict=False)
    if not path_is_within(payload, bundle) or not payload.is_file():
        raise SystemExit("bundle payload is missing or escapes the bundle directory")
    if manifest.get("status") != "validated" or manifest.get("bundle_type") not in {"global_checkpoint", "client_update"} or manifest.get("compatibility_gate", {}).get("status") != "passed":
        raise SystemExit("bundle lacks a passed checkpoint compatibility gate")
    for name in ("round_trip", "restore_smoke", "inference_smoke"):
        proof = manifest.get("compatibility_gate", {}).get(name, {})
        if proof.get("status") != "passed" or not isinstance(proof.get("evidence_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", proof["evidence_sha256"]):
            raise SystemExit(f"bundle lacks passed {name} evidence")
    if manifest.get("schema_hash") != schema_hash(schema):
        raise SystemExit("bundle schema hash does not match the requested checkpoint schema")
    if not re.fullmatch(r"[a-f0-9]{64}", str(manifest.get("payload_sha256", ""))) or digest_file(payload) != manifest.get("payload_sha256"):
        raise SystemExit("bundle payload checksum mismatch")
    declared = [v for v in schema.get("variables", [])
                if v.get("variable_class") in {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}]
    bundled = manifest.get("variables", [])
    signature = lambda v: (v.get("name"), v.get("model_variable_name"), v.get("shape"),
                           v.get("dtype"), v.get("variable_class"), v.get("paired_trainable_name"))
    if [signature(v) for v in declared] != [signature(v) for v in bundled]:
        raise SystemExit("bundle variable order or schema differs from the approved schema")
    arrays = np.load(payload, allow_pickle=False)
    if set(arrays.files) != {item["payload_key"] for item in bundled}:
        raise SystemExit("bundle payload contains missing or unapproved tensors")
    if set(manifest.get("tensor_sha256", {})) != {item["name"] for item in bundled}:
        raise SystemExit("bundle tensor checksum list does not exactly match approved variables")
    values = {}
    for item in bundled:
        name, key = item["name"], item["payload_key"]
        if key not in arrays:
            raise SystemExit(f"bundle payload is missing {name}")
        value = arrays[key]
        if list(value.shape) != item["shape"] or str(value.dtype) != item["dtype"]:
            raise SystemExit(f"tensor shape or dtype mismatch: {name}")
        if digest_bytes(value.tobytes(order="C")) != manifest.get("tensor_sha256", {}).get(name):
            raise SystemExit(f"tensor checksum mismatch: {name}")
        values[name] = value
    if Path(str(output_prefix) + ".index").exists():
        raise SystemExit(f"refusing to overwrite checkpoint: {output_prefix}")

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is required in the pinned DeepVariant runtime") from exc
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    graph = tf.Graph()
    with graph.as_default():
        variables = {name: tf.compat.v1.get_variable(name=name, initializer=value)
                     for name, value in values.items()}
        saver = tf.compat.v1.train.Saver(var_list=variables)
    with tf.compat.v1.Session(graph=graph) as session:
        session.run(tf.compat.v1.global_variables_initializer())
        saver.save(session, str(output_prefix), write_meta_graph=False)
    restored = tf.train.load_checkpoint(str(output_prefix))
    restored_names = set(restored.get_variable_to_shape_map())
    if restored_names != set(values):
        raise SystemExit("reconstructed checkpoint variable names differ from bundle")
    for name, expected in values.items():
        actual = np.asarray(restored.get_tensor(name))
        if not np.array_equal(actual, expected):
            raise SystemExit(f"reconstructed checkpoint tensor differs: {name}")
    print(json.dumps({"checkpoint_prefix": str(output_prefix),
                      "schema_hash": manifest["schema_hash"], "variables": len(values)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
