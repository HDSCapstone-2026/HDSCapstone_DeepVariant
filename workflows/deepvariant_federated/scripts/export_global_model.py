#!/usr/bin/env python3
"""Rebuild a DeepVariant SavedModel from schema-approved global tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np
import tensorflow as tf


def variable_name(variable) -> str:
    return getattr(variable, "path", variable.name).split(":")[0]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--schema", required=True, type=Path)
    ap.add_argument("--example-info", required=True, type=Path)
    ap.add_argument("--base-checkpoint-prefix", required=True, type=Path,
                     help="official DeepVariant 1.10.0 WES checkpoint used to restore unchanged model state")
    ap.add_argument("--train-zip", required=True, type=Path)
    ap.add_argument("--source-root", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--roundtrip-output-npz", type=Path)
    ap.add_argument("--allow-candidate", action="store_true")
    args = ap.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    permitted_statuses = {"validated"} | ({"candidate"} if args.allow_candidate else set())
    if manifest.get("status") not in permitted_statuses or manifest.get("bundle_type") != "global_checkpoint":
        raise SystemExit("global model bundle is not eligible for this reconstruction mode")
    gate = manifest.get("compatibility_gate", {})
    if manifest.get("status") == "validated" and (
            gate.get("status") != "passed" or any(
                gate.get(name, {}).get("status") != "passed"
                or not re.fullmatch(r"[a-f0-9]{64}", str(gate.get(name, {}).get("evidence_sha256", "")))
                for name in ("round_trip", "restore_smoke", "inference_smoke"))):
        raise SystemExit("validated global model bundle has incomplete compatibility evidence")
    schema_material = {key: value for key, value in schema.items()
                       if key not in {"schema_hash", "compatibility_gate"}}
    computed_schema_hash = hashlib.sha256(json.dumps(schema_material, sort_keys=True,
                                                     separators=(",", ":")).encode()).hexdigest()
    if (schema.get("schema_hash") != computed_schema_hash
            or manifest.get("schema_hash") != computed_schema_hash):
        raise SystemExit("global model schema hash mismatch")
    supported = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    variables = [item for item in schema["variables"] if item["variable_class"] in supported]
    bundled = [item for item in manifest["variables"] if item["variable_class"] in supported]
    if [(item["name"], item["shape"], item["dtype"], item["variable_class"]) for item in variables] != [
            (item["name"], item["shape"], item["dtype"], item["variable_class"]) for item in bundled]:
        raise SystemExit("global bundle tensor schema/order mismatch")
    source = args.source_root.resolve(strict=False)
    source.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.train_zip) as archive:
        root = source.resolve()
        for member in archive.infolist():
            target = (source / member.filename).resolve()
            if target != root and root not in target.parents:
                raise SystemExit(f"unsafe path in DeepVariant source ZIP: {member.filename}")
        archive.extractall(source)
    modeling_files = list(source.rglob("deepvariant/keras_modeling.py"))
    if len(modeling_files) != 1:
        raise SystemExit(
            "expected one DeepVariant keras_modeling.py in train.zip, "
            f"found {len(modeling_files)}"
        )
    # Bazel packages sources below runfiles/com_google_deepvariant; put that
    # workspace root on sys.path so both deepvariant and third_party imports resolve.
    sys.path.insert(0, str(modeling_files[0].parent.parent))
    from deepvariant import keras_modeling  # pylint: disable=g-import-not-at-top

    example = json.loads(args.example_info.read_text(encoding="utf-8"))
    model = keras_modeling.inceptionv3(
        input_shape=example["shape"], weights=str(args.base_checkpoint_prefix),
        init_backbone_with_imagenet=False,
    )
    ema_model = tf.keras.models.clone_model(model)
    ema_model.set_weights(model.get_weights())
    trainable_variables = {variable_name(var): var for var in model.trainable_variables}
    non_trainable_variables = {variable_name(var): var for var in model.non_trainable_variables}
    trainable_items = [item for item in variables if item["variable_class"] == "trainable_weight"]
    ema_items = [item for item in variables if item["variable_class"] == "ema_inference_weight"]
    state_items = [item for item in variables if item["variable_class"] == "non_trainable_model_state"]
    if [item["model_variable_name"] for item in trainable_items] != list(trainable_variables):
        raise SystemExit("DeepVariant trainable variable order differs from approved checkpoint schema")
    if [item["model_variable_name"] for item in state_items] != list(non_trainable_variables):
        raise SystemExit("DeepVariant non-trainable state differs from approved checkpoint schema")
    raw_names = [variable_name(var) for var in model.trainable_variables]
    if len(ema_model.trainable_variables) != len(raw_names):
        raise SystemExit("DeepVariant EMA clone has a different trainable tensor count")
    ema_variables = {name: variable for name, variable in zip(raw_names, ema_model.trainable_variables)}
    if ema_items and [item["model_variable_name"] for item in ema_items] != raw_names:
        raise SystemExit("DeepVariant EMA variable order differs from approved checkpoint schema")
    if ema_items and [item.get("paired_trainable_name") for item in ema_items] != [item["name"] for item in trainable_items]:
        raise SystemExit("EMA variables are not paired in the approved trainable-weight order")
    payload = (args.bundle / manifest["payload_file"]).resolve(strict=True)
    if args.bundle.resolve(strict=True) not in payload.parents:
        raise SystemExit("global bundle payload escapes the bundle directory")
    if sha256(payload) != manifest.get("payload_sha256"):
        raise SystemExit("global bundle payload checksum mismatch")
    tensors = np.load(payload, allow_pickle=False)
    expected_keys = {item["payload_key"] for item in bundled}
    if set(tensors.files) != expected_keys:
        raise SystemExit("global bundle tensor payload does not match the declared variables")
    assigned_arrays = {}
    for item in bundled:
        model_name = item["model_variable_name"]
        array = tensors[item["payload_key"]]
        if (array.dtype.kind != "f" or not np.isfinite(array).all()
                or hashlib.sha256(array.tobytes(order="C")).hexdigest()
                != manifest.get("tensor_sha256", {}).get(item["name"])):
            raise SystemExit(f"global bundle tensor checksum or value is invalid: {item['name']}")
        variable_class = item["variable_class"]
        if variable_class == "trainable_weight":
            variable = trainable_variables[model_name]
        elif variable_class == "non_trainable_model_state":
            variable = non_trainable_variables[model_name]
        elif variable_class == "ema_inference_weight":
            variable = ema_variables[model_name]
        else:
            raise SystemExit(f"unsupported variable class: {variable_class}")
        if (list(array.shape) != item["shape"] or str(array.dtype) != item["dtype"]
                or list(variable.shape) != item["shape"] or variable.dtype.name != item["dtype"]):
            raise SystemExit(f"DeepVariant model tensor differs from schema: {item['name']}")
        variable.assign(array)
        assigned_arrays[item["payload_key"]] = np.asarray(variable.numpy())
        if variable_class == "non_trainable_model_state":
            # DeepVariant's EMA model gets non-trainable state from the current
            # model before EMA trainable variables are substituted.
            ema_model.non_trainable_variables[list(non_trainable_variables).index(model_name)].assign(array)

    if args.roundtrip_output_npz:
        roundtrip_path = args.roundtrip_output_npz.expanduser().resolve(strict=False)
        if roundtrip_path.exists():
            raise SystemExit(f"refusing to overwrite round-trip tensor output: {roundtrip_path}")
        roundtrip_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(roundtrip_path, **assigned_arrays)

    shape = example["shape"]

    @tf.function(input_signature=[tf.TensorSpec([None] + shape, tf.float32, name="input")])
    def serve(images):
        return {"probs": ema_model(images, training=False) if ema_items else model(images, training=False)}

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite SavedModel output: {args.output}")
    serving_model = ema_model if ema_items else model
    tf.saved_model.save(serving_model, str(args.output), signatures={"serving_default": serve})
    print(json.dumps({"saved_model": str(args.output), "variables": len(variables),
                      "model_id": manifest.get("model_id"), "schema_hash": manifest["schema_hash"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
