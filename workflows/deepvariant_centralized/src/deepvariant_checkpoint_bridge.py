#!/usr/bin/env python3
"""TensorFlow-side bridge for the Flower named-tensor bundle format.

This script is staged into the DeepVariant container task. It deliberately
uses the required shared tensor allowlist and the round-zero checkpoint as
the template, which restores a clean optimizer state for every local round.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import tensorflow as tf


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def policy(path):
    value = json.loads(Path(path).read_text())
    entries = tensor_entries(value)
    if not entries:
        raise ValueError("tensor policy needs a nonempty ordered shared_tensors list")
    for key in ("architecture_hash", "deepvariant_version", "dv_config_sha256", "example_info_sha256"):
        if not value.get(key):
            raise ValueError("tensor policy missing " + key)
    if value.get("optimizer_state_policy") != "reset_from_round_zero":
        raise ValueError("optimizer_state_policy must be reset_from_round_zero")
    if value.get("non_shared_checkpoint_policy") != "round_zero_template":
        raise ValueError("non_shared_checkpoint_policy must be round_zero_template")
    has_ema = any("ExponentialMovingAverage" in entry["local_checkpoint_name"]
                   for entry in entries)
    if has_ema and value.get("ema_policy") != "shared_explicitly":
        raise ValueError("EMA tensors require ema_policy=shared_explicitly")
    if value.get("ema_policy") not in {"shared_explicitly", "not_present_or_not_shared"}:
        raise ValueError("tensor policy must state ema_policy")
    return value


def tensor_entries(policy_value):
    entries = []
    for item in policy_value.get("shared_tensors", []):
        if isinstance(item, str):
            entry = {key: item for key in (
                "name", "initial_checkpoint_name", "local_checkpoint_name", "template_checkpoint_name"
            )}
        elif isinstance(item, dict):
            entry = {key: str(item.get(key, "")) for key in (
                "name", "initial_checkpoint_name", "local_checkpoint_name", "template_checkpoint_name"
            )}
        else:
            raise ValueError("shared_tensors must contain names or explicit mappings")
        if any(not entry[key] for key in entry):
            raise ValueError("each tensor needs its Flower, initial, local, and template names")
        entries.append(entry)
    names = [entry["name"] for entry in entries]
    if len(names) != len(set(names)):
        raise ValueError("duplicate Flower tensor name")
    return entries


def array_schema(names, arrays):
    if len(names) != len(arrays):
        raise ValueError("tensor count differs from configured name count")
    result = []
    for name, array in zip(names, arrays):
        array = np.asarray(array)
        if array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError("shared tensor must be finite floating point: " + name)
        result.append({"name": name, "shape": list(array.shape), "dtype": array.dtype.str})
    return result


def write_bundle(dest, names, arrays, metadata):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError("immutable bundle already exists: " + str(dest))
    schema = array_schema(names, arrays)
    schema_hash = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + dest.name + ".", dir=dest.parent))
    try:
        np.savez_compressed(temporary / "parameters.npz", **{
            "tensor_%05d" % i: array for i, array in enumerate(arrays)
        })
        manifest = {
            "schema_version": 1,
            "tensor_names": names,
            "tensor_schema": schema,
            "schema_hash": schema_hash,
            "parameters_file": "parameters.npz",
            "parameters_sha256": sha256(temporary / "parameters.npz"),
            **metadata,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, dest)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_bundle(bundle, expected_names, expected_architecture_hash):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("tensor_names") != expected_names:
        raise ValueError("bundle tensor name/order mismatch")
    if manifest.get("architecture_hash") != expected_architecture_hash:
        raise ValueError("bundle architecture hash mismatch")
    payload = bundle / manifest["parameters_file"]
    if sha256(payload) != manifest["parameters_sha256"]:
        raise ValueError("bundle payload checksum mismatch")
    with np.load(payload, allow_pickle=False) as archive:
        arrays = [archive["tensor_%05d" % i].copy() for i in range(len(expected_names))]
    if array_schema(expected_names, arrays) != manifest["tensor_schema"]:
        raise ValueError("bundle tensor shape/dtype schema mismatch")
    return arrays, manifest


def inventory(args):
    reader = tf.train.load_checkpoint(args.checkpoint_prefix)
    shapes = reader.get_variable_to_shape_map()
    dtypes = reader.get_variable_to_dtype_map()
    print(json.dumps([{
        "name": name,
        "shape": list(shapes[name]),
        "dtype": dtypes[name].name,
    } for name in sorted(shapes)], indent=2))


def materialize(args):
    policy_value = policy(args.tensor_policy)
    entries = tensor_entries(policy_value)
    names = [entry["name"] for entry in entries]
    arrays, bundle_manifest = load_bundle(args.bundle_dir, names, policy_value["architecture_hash"])
    if bundle_manifest.get("dv_config_sha256") != policy_value["dv_config_sha256"]:
        raise ValueError("bundle dv_config hash differs from tensor policy")
    reader = tf.train.load_checkpoint(args.template_checkpoint_prefix)
    values = {name: reader.get_tensor(name) for name in reader.get_variable_to_shape_map()}
    for entry, array in zip(entries, arrays):
        name = entry["template_checkpoint_name"]
        if name not in values:
            raise ValueError("configured tensor absent from round-zero template: " + name)
        old = np.asarray(values[name])
        if old.shape != array.shape or old.dtype != array.dtype:
            raise ValueError("configured tensor shape/dtype differs from template: " + name)
        values[name] = array
    graph = tf.Graph()
    with graph.as_default():
        var_map = {}
        for index, name in enumerate(sorted(values)):
            var_map[name] = tf.compat.v1.Variable(
                np.asarray(values[name]), name="federated_tensor_%05d" % index, trainable=False
            )
        saver = tf.compat.v1.train.Saver(var_list=var_map, max_to_keep=1)
        init = tf.compat.v1.global_variables_initializer()
    Path(args.output_prefix).parent.mkdir(parents=True, exist_ok=True)
    with tf.compat.v1.Session(graph=graph) as session:
        session.run(init)
        print(saver.save(session, args.output_prefix, write_meta_graph=False))


def export(args):
    policy_value = policy(args.tensor_policy)
    reader = tf.train.load_checkpoint(args.checkpoint_prefix)
    shapes = reader.get_variable_to_shape_map()
    entries = tensor_entries(policy_value)
    names = [entry["name"] for entry in entries]
    checkpoint_names = [entry["initial_checkpoint_name"] if args.checkpoint_kind == "initial"
                        else entry["local_checkpoint_name"] for entry in entries]
    missing = [name for name in checkpoint_names if name not in shapes]
    if missing:
        raise ValueError("configured shared tensors absent from checkpoint: " + ", ".join(missing))
    arrays = [np.asarray(reader.get_tensor(name)) for name in checkpoint_names]
    metadata = json.loads(Path(args.metadata_json).read_text())
    write_bundle(args.output_dir, names, arrays, {
        **{key: value for key, value in policy_value.items() if key != "shared_tensors"},
        **metadata,
    })


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    item = commands.add_parser("inspect")
    item.add_argument("--checkpoint-prefix", required=True)
    item.set_defaults(func=inventory)
    item = commands.add_parser("materialize")
    item.add_argument("--template-checkpoint-prefix", required=True)
    item.add_argument("--bundle-dir", required=True)
    item.add_argument("--tensor-policy", required=True)
    item.add_argument("--output-prefix", required=True)
    item.set_defaults(func=materialize)
    item = commands.add_parser("export")
    item.add_argument("--checkpoint-prefix", required=True)
    item.add_argument("--output-dir", required=True)
    item.add_argument("--tensor-policy", required=True)
    item.add_argument("--metadata-json", required=True)
    item.add_argument("--checkpoint-kind", choices=("initial", "local"), default="local")
    item.set_defaults(func=export)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
