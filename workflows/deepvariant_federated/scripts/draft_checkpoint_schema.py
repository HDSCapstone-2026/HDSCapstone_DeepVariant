#!/usr/bin/env python3
"""Draft a DeepVariant 1.10 tensor schema from the staged official WES checkpoint.

Run inside the pinned DeepVariant 1.10 container. This script deliberately
produces a blocked schema: successful name/shape discovery is not evidence that
Flower aggregation, TensorFlow restore, or inference is safe.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(schema: dict) -> str:
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    return hashlib.sha256(json.dumps(material, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-prefix", required=True, type=Path)
    parser.add_argument("--example-info", required=True, type=Path)
    parser.add_argument("--dv-config", required=True, type=Path)
    parser.add_argument("--deepvariant-version", default="1.10.0")
    parser.add_argument("--container-image-digest", required=True,
                        help="sha256 digest of the exact staged DeepVariant SIF")
    parser.add_argument("--reference-build", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input-allowlist-root", required=True, type=Path)
    args = parser.parse_args()

    if not re.fullmatch(r"sha256:[a-f0-9]{64}", args.container_image_digest):
        raise SystemExit("container-image-digest must be sha256:<64 lowercase hex characters>")
    input_root = args.input_allowlist_root.expanduser().resolve(strict=True)
    prefix = args.checkpoint_prefix.expanduser().resolve(strict=False)
    checkpoint_files = [Path(str(prefix) + ".index"), *prefix.parent.glob(prefix.name + ".data-*")]
    if (not checkpoint_files[0].is_file() or len(checkpoint_files) < 2
            or any(not path.resolve(strict=True).is_relative_to(input_root) for path in checkpoint_files)):
        raise SystemExit("initial TensorFlow checkpoint index/data shards are missing or escape the input allowlist")
    checkpoint_file_hashes = [
        {"name": path.name, "sha256": sha256(path.resolve(strict=True))}
        for path in sorted(checkpoint_files, key=lambda value: value.name)
    ]
    example_info_path = args.example_info.expanduser().resolve(strict=True)
    dv_config_path = args.dv_config.expanduser().resolve(strict=True)
    if (not example_info_path.is_relative_to(input_root) or not dv_config_path.is_relative_to(input_root)):
        raise SystemExit("example_info or dv_config escapes the input allowlist")
    example_info = json.loads(example_info_path.read_text(encoding="utf-8"))
    shape = example_info.get("shape")
    channels = example_info.get("channels")
    if (not isinstance(shape, list) or len(shape) != 3 or
            any(not isinstance(dimension, int) or dimension < 1 for dimension in shape) or
            not isinstance(channels, list) or not channels):
        raise SystemExit("example_info.json must declare a valid 3-D shape and non-empty channel list")

    import tensorflow as tf

    # The official DeepVariant release image ships its Python source inside
    # train.zip rather than as an importable `deepvariant` site package.
    # Extract it as validate_global_checkpoint.py/export_global_model.py do.
    train_zip = Path("/opt/deepvariant/bin/train.zip")
    if not train_zip.is_file():
        raise SystemExit(f"pinned DeepVariant image is missing its training source archive: {train_zip}")
    source_root = Path(tempfile.mkdtemp(prefix="dv-schema-source-"))
    atexit.register(shutil.rmtree, source_root, ignore_errors=True)
    try:
        with zipfile.ZipFile(train_zip) as archive:
            root = source_root.resolve()
            for member in archive.infolist():
                target = (source_root / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise SystemExit(f"unsafe path in DeepVariant source ZIP: {member.filename}")
            archive.extractall(source_root)
    except zipfile.BadZipFile as exc:
        raise SystemExit(f"invalid DeepVariant source archive in pinned image: {train_zip}") from exc
    modeling_files = list(source_root.rglob("deepvariant/keras_modeling.py"))
    if len(modeling_files) != 1:
        raise SystemExit(
            "expected one DeepVariant keras_modeling.py in train.zip, "
            f"found {len(modeling_files)}"
        )
    # Bazel packages sources below runfiles/com_google_deepvariant; put that
    # workspace root on sys.path so both deepvariant and third_party imports resolve.
    sys.path.insert(0, str(modeling_files[0].parent.parent))
    try:
        from deepvariant import keras_modeling
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "could not import DeepVariant Python source from the pinned image's train.zip; "
            f"missing module: {exc.name}"
        ) from exc

    model = keras_modeling.inceptionv3(
        input_shape=shape, weights=str(prefix), init_backbone_with_imagenet=False,
    )
    reader = tf.train.load_checkpoint(str(prefix))
    checkpoint_shapes = reader.get_variable_to_shape_map()

    # TensorFlow's object-based checkpoint uses Keras trackable paths such as
    # layer_with_weights-0/kernel, while DeepVariant exposes names such as
    # conv2d/kernel. Map by the model's weighted-layer order and variable leaf
    # name, then require exact restored-value equality for every model tensor.
    # This fails closed if the model/checkpoint ordering contract ever changes.
    source_by_model_name = {}
    checkpoint_variable_names = set()
    weighted_layers = [layer for layer in model.layers if layer.weights]
    for layer_index, layer in enumerate(weighted_layers):
        for variable in layer.weights:
            model_name = getattr(variable, "path", variable.name).split(":")[0]
            variable_leaf = model_name.rsplit("/", 1)[-1]
            source_name = (
                f"layer_with_weights-{layer_index}/{variable_leaf}/.ATTRIBUTES/VARIABLE_VALUE"
            )
            if source_name not in checkpoint_shapes:
                raise SystemExit(
                    f"checkpoint is missing trackable tensor {source_name!r} "
                    f"for model variable {model_name!r}"
                )
            if model_name in source_by_model_name or source_name in checkpoint_variable_names:
                raise SystemExit(f"duplicate checkpoint/model variable mapping for {model_name!r}")
            source_shape = checkpoint_shapes[source_name]
            variable_shape = [int(value) for value in variable.shape]
            dtype = variable.dtype.name
            if source_shape != variable_shape:
                raise SystemExit(
                    f"checkpoint shape mismatch for {model_name}: {source_shape} != {variable_shape}"
                )
            source_value = np.asarray(reader.get_tensor(source_name))
            variable_value = np.asarray(variable.numpy())
            if (str(source_value.dtype) != dtype or not np.isfinite(source_value).all()
                    or not np.array_equal(source_value, variable_value)):
                raise SystemExit(
                    f"trackable checkpoint tensor does not exactly restore model variable {model_name}; "
                    "restore/mapping contract remains blocked"
                )
            source_by_model_name[model_name] = source_name
            checkpoint_variable_names.add(source_name)

    variables = []
    model_variables = [
        ("trainable_weight", variable) for variable in model.trainable_variables
    ] + [
        ("non_trainable_model_state", variable) for variable in model.non_trainable_variables
    ]
    for variable_class, variable in model_variables:
        model_name = getattr(variable, "path", variable.name).split(":")[0]
        variable_shape = [int(value) for value in variable.shape]
        dtype = variable.dtype.name
        if variable.dtype != tf.float32 and variable.dtype != tf.float16 and variable.dtype != tf.bfloat16:
            raise SystemExit(f"unsupported non-floating DeepVariant model variable: {model_name} ({dtype})")
        source_name = source_by_model_name.get(model_name)
        if source_name is None:
            raise SystemExit(f"model variable was not mapped from the checkpoint: {model_name}")
        prefix_name = "trainable" if variable_class == "trainable_weight" else "state"
        variables.append({
            "name": f"{prefix_name}/{model_name}",
            "model_variable_name": model_name,
            "source_checkpoint_name": source_name,
            "shape": variable_shape,
            "dtype": dtype,
            "variable_class": variable_class,
        })

    trainable_variables = [variable for variable in model.trainable_variables]
    for variable in trainable_variables:
        model_name = getattr(variable, "path", variable.name).split(":")[0]
        raw_name = f"trainable/{model_name}"
        variables.append({
            "name": f"ema/{model_name}",
            "model_variable_name": model_name,
            "source_checkpoint_name": source_by_model_name[model_name],
            "shape": [int(value) for value in variable.shape],
            "dtype": variable.dtype.name,
            "variable_class": "ema_inference_weight",
            "paired_trainable_name": raw_name,
        })

    names = [item["name"] for item in variables]
    if len(names) != len(set(names)):
        raise SystemExit("DeepVariant model variable mapping generated duplicate schema names")
    schema = {
        "bundle_schema_version": "1.0.0",
        "deepvariant_version": args.deepvariant_version,
        "container_image_digest": args.container_image_digest,
        "dv_config_sha256": sha256(dv_config_path),
        "reference_build": args.reference_build,
        "channel_list": [str(value) for value in channels],
        "example_info_sha256": sha256(example_info_path),
        "initial_checkpoint_files": checkpoint_file_hashes,
        "checkpoint_variable_mapping": "keras_trackable_weighted_layer_order_exact_value_v1",
        "variables": variables,
        "excluded_variable_classes": [
            "optimizer_slots", "global_step", "training_metrics", "checkpoint_bookkeeping",
        ],
        "optimizer_state_policy": "reinitialize_optimizer_state_from_round_start_model_each_client_round",
        "ema_inference_policy": "weighted_mean_of_deepvariant_ema_model_variables_initialized_from_round_start_raw_weights",
        "compatibility_gate": {"status": "blocked"},
    }
    schema["schema_hash"] = canonical_hash(schema)
    output = args.output.expanduser().resolve(strict=False)
    if not output.is_relative_to(input_root):
        raise SystemExit("draft schema output escapes the input allowlist")
    if output.exists():
        raise SystemExit(f"refusing to overwrite checkpoint schema: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"schema": str(output), "schema_hash": schema["schema_hash"],
                      "tensor_count": len(variables), "status": "draft_blocked"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
