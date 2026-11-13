#!/usr/bin/env python3
"""Export only schema-approved variables from a TensorFlow checkpoint.

The schema must contain a passed compatibility gate backed by round-trip,
restore, and inference smoke evidence. This tool does not establish those
scientific compatibility results itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.schemas import path_is_within


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schema_hash(schema: dict) -> str:
    # Validation timestamps/evidence are provenance, not model compatibility
    # settings; excluding them lets independent clients agree on one schema.
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    payload = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return digest_bytes(payload)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-prefix", required=True, type=Path)
    ap.add_argument("--schema", required=True, type=Path, help="approved variable and compatibility contract JSON")
    ap.add_argument("--provenance", required=True, type=Path, help="round/site/attempt and example-count JSON")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--input-allowlist-root", required=True, type=Path)
    ap.add_argument("--checkpoint-allowlist-root", type=Path,
                    help="optional separate allowlist for the source TensorFlow checkpoint")
    ap.add_argument("--metadata-allowlist-root", type=Path,
                    help="optional separate allowlist for the schema and provenance JSON")
    ap.add_argument("--output-allowlist-root", required=True, type=Path)
    ap.add_argument(
        "--candidate-for-validation", action="store_true",
        help="write an uncommittable candidate bundle before compatibility evidence exists",
    )
    args = ap.parse_args()
    input_root = args.input_allowlist_root.expanduser().resolve(strict=False)
    checkpoint_root = (args.checkpoint_allowlist_root or input_root).expanduser().resolve(strict=False)
    metadata_root = (args.metadata_allowlist_root or input_root).expanduser().resolve(strict=False)
    output_root = args.output_allowlist_root.expanduser().resolve(strict=False)
    checkpoint_prefix = args.checkpoint_prefix.expanduser().resolve(strict=False)
    schema_path = args.schema.expanduser().resolve(strict=False)
    provenance_path = args.provenance.expanduser().resolve(strict=False)
    output_path = args.output.expanduser().resolve(strict=False)
    index_path = Path(str(checkpoint_prefix) + ".index")
    data_shards = sorted(checkpoint_prefix.parent.glob(f"{checkpoint_prefix.name}.data-*"))
    checkpoint_files = [index_path, *data_shards]
    if (any(not path_is_within(path, checkpoint_root) for path in (checkpoint_prefix, *checkpoint_files))
            or not index_path.is_file() or not data_shards
            or any(not shard.is_file() for shard in data_shards)):
        raise SystemExit("checkpoint prefix must remain inside its approved checkpoint root")
    if any(not path_is_within(path, metadata_root) for path in (schema_path, provenance_path)):
        raise SystemExit("checkpoint schema and provenance must remain inside their approved metadata root")
    if not path_is_within(output_path, output_root):
        raise SystemExit("checkpoint bundle output escapes the approved output root")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    gate = schema.get("compatibility_gate", {})
    gate_passed = gate.get("status") == "passed" and all(
        isinstance(gate.get(key, {}).get("evidence_sha256"), str)
        and re.fullmatch(r"[a-f0-9]{64}", gate[key]["evidence_sha256"])
        and gate[key].get("status") == "passed"
        for key in ("round_trip", "restore_smoke", "inference_smoke"))
    if not gate_passed and not args.candidate_for_validation:
        raise SystemExit("checkpoint compatibility gate has not passed; use --candidate-for-validation for a non-aggregatable bundle")
    if provenance.get("bundle_type") not in {"global_checkpoint", "client_update"}:
        raise SystemExit("provenance.bundle_type must be global_checkpoint or client_update")
    for key in ("source_global_model_id", "checkpoint_id", "experiment_id", "config_hash", "round_id", "eligible_examples"):
        if key not in provenance or provenance[key] is None:
            raise SystemExit(f"provenance is missing {key}")
    if len(str(provenance["config_hash"])) != 64 or any(ch not in "0123456789abcdef" for ch in str(provenance["config_hash"])):
        raise SystemExit("provenance.config_hash must be a lowercase SHA-256 digest")
    if int(provenance["round_id"]) < 0 or int(provenance["eligible_examples"]) < 0:
        raise SystemExit("round_id and eligible_examples must be non-negative")
    variables = schema.get("variables", [])
    supported_classes = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    selected = [{**item} for item in variables if item.get("variable_class") in supported_classes]
    if not selected or len({item.get("name") for item in selected}) != len(selected):
        raise SystemExit("schema must list unique federated variable names")
    trainable_by_schema_name = {item["name"]: item for item in selected
                                if item["variable_class"] == "trainable_weight"}
    if not index_path.is_file():
        raise SystemExit(f"TensorFlow checkpoint index is missing: {checkpoint_prefix}.index")

    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is required in the pinned DeepVariant runtime") from exc
    reader = tf.train.load_checkpoint(str(checkpoint_prefix))
    available = reader.get_variable_to_shape_map()
    arrays = {}
    tensor_digests = {}
    for index, item in enumerate(selected):
        name = item["name"]
        if item["variable_class"] == "ema_inference_weight":
            paired = item.get("paired_trainable_name")
            if paired not in trainable_by_schema_name:
                raise SystemExit(f"EMA variable {name} has no paired trainable schema entry")
            # The official initial WES model has no learned optimizer EMA. Initialize its
            # inference state from the same pretrained model; later rounds
            # receive and aggregate actual local DeepVariant EMA weights.
            source_name = trainable_by_schema_name[paired].get(
                "source_checkpoint_name", trainable_by_schema_name[paired]["name"]
            )
        else:
            source_name = item.get("source_checkpoint_name", name)
        if source_name not in available:
            raise SystemExit(f"checkpoint is missing schema variable: {source_name}")
        array = np.asarray(reader.get_tensor(source_name))
        if list(array.shape) != item.get("shape") or str(array.dtype) != item.get("dtype"):
            raise SystemExit(f"checkpoint schema mismatch for {name}")
        if array.dtype.kind != "f" or not np.isfinite(array).all():
            raise SystemExit(f"federated variable is not finite floating point: {name}")
        key = f"tensor_{index:05d}"
        item["payload_key"] = key
        arrays[key] = array
        tensor_digests[name] = digest_bytes(array.tobytes(order="C"))

    if output_path.exists():
        raise SystemExit(f"immutable bundle path already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.", dir=output_path.parent))
    try:
        payload = temporary / "tensors.npz"
        np.savez(payload, **arrays)
        manifest = {
            "bundle_schema_version": schema["bundle_schema_version"],
            "bundle_type": provenance["bundle_type"],
            "status": "validated" if gate_passed else "candidate",
            "schema_hash": schema_hash(schema),
            "config_hash": provenance["config_hash"],
            "deepvariant_version": schema["deepvariant_version"],
            "container_image_digest": schema["container_image_digest"],
            "dv_config_sha256": schema["dv_config_sha256"],
            "reference_build": schema["reference_build"],
            "channel_list": schema["channel_list"],
            "example_info_sha256": schema["example_info_sha256"],
            "initial_checkpoint_files": schema["initial_checkpoint_files"],
            "variables": selected,
            "excluded_variable_classes": schema["excluded_variable_classes"],
            "payload_file": payload.name,
            "payload_sha256": digest_file(payload),
            "tensor_sha256": tensor_digests,
            "source_global_model_id": provenance["source_global_model_id"],
            "checkpoint_id": provenance.get("checkpoint_id") or provenance.get("source_checkpoint_id"),
            "source_checkpoint_id": provenance.get("source_checkpoint_id"),
            "model_id": provenance.get("model_id"),
            "experiment_id": provenance["experiment_id"],
            "round_id": int(provenance["round_id"]),
            "site_id": provenance.get("site_id"),
            "attempt_id": provenance.get("attempt_id"),
            "eligible_examples": int(provenance["eligible_examples"]),
            "mu": provenance.get("mu"),
            "optimizer_state_policy": schema["optimizer_state_policy"],
            "ema_inference_policy": schema["ema_inference_policy"],
            "compatibility_gate": gate,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.rename(temporary, output_path)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"bundle": str(output_path), "schema_hash": manifest["schema_hash"],
                      "payload_sha256": manifest["payload_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
