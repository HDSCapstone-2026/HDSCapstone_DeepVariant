"""Named TensorFlow checkpoint bundles for the DeepVariant Flower path.

The ordered tensor list is deployment configuration because the repository
does not identify the model/EMA variables for the Cannon checkpoint. The
codec fails closed when a configured tensor is absent or its schema changes.
TensorFlow is imported lazily so the Flower server can store and aggregate
bundles without installing DeepVariant or TensorFlow.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .schemas import ContractError


SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_schema(names: Sequence[str], arrays: Sequence[np.ndarray]) -> list[dict[str, Any]]:
    if len(names) == 0 or len(names) != len(arrays) or len(set(names)) != len(names):
        raise ContractError("shared tensor names must be nonempty, unique, and match the arrays")
    entries = []
    for name, value in zip(names, arrays):
        array = np.asarray(value)
        if array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ContractError(f"shared tensor {name!r} must be a finite floating-point array")
        entries.append({"name": str(name), "shape": list(array.shape), "dtype": array.dtype.str})
    return entries


def load_tensor_policy(path: str | Path) -> dict[str, Any]:
    """Load an explicit, ordered tensor policy and require its model policy."""
    policy_path = Path(path)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    names = ordered_tensor_names(policy)
    if not names:
        raise ContractError("tensor policy must define a nonempty shared_tensors list")
    for key in ("architecture_hash", "deepvariant_version", "dv_config_sha256", "example_info_sha256"):
        if not policy.get(key):
            raise ContractError(f"tensor policy is missing required provenance field {key!r}")
    if policy.get("non_shared_checkpoint_policy") != "round_zero_template":
        raise ContractError("non_shared_checkpoint_policy must be round_zero_template")
    if policy.get("optimizer_state_policy") != "reset_from_round_zero":
        raise ContractError("optimizer_state_policy must be reset_from_round_zero")
    if policy.get("ema_policy") not in {"shared_explicitly", "not_present_or_not_shared"}:
        raise ContractError("ema_policy must explicitly describe whether EMA tensors are shared")
    includes_ema = any(
        "ExponentialMovingAverage" in entry["local_checkpoint_name"]
        for entry in tensor_policy_entries(policy)
    )
    if includes_ema and policy["ema_policy"] != "shared_explicitly":
        raise ContractError("EMA tensor names are present but ema_policy does not authorize sharing them")
    return policy


def tensor_policy_entries(policy: Mapping[str, Any]) -> list[dict[str, str]]:
    """Normalize explicit tensor mappings; strings mean all checkpoint names match."""
    raw = policy.get("shared_tensors", [])
    entries = []
    for item in raw:
        if isinstance(item, str):
            entry = {
                "name": item,
                "initial_checkpoint_name": item,
                "local_checkpoint_name": item,
                "template_checkpoint_name": item,
            }
        elif isinstance(item, Mapping):
            entry = {key: str(item.get(key, "")) for key in (
                "name", "initial_checkpoint_name", "local_checkpoint_name", "template_checkpoint_name"
            )}
        else:
            raise ContractError("shared_tensors entries must be names or explicit tensor mappings")
        if any(not entry[key] for key in entry):
            raise ContractError("each shared tensor requires name and checkpoint read/write names")
        entries.append(entry)
    names = [entry["name"] for entry in entries]
    if len(names) != len(set(names)):
        raise ContractError("tensor policy has duplicate Flower tensor names")
    for key in ("initial_checkpoint_name", "local_checkpoint_name", "template_checkpoint_name"):
        values = [entry[key] for entry in entries]
        if len(values) != len(set(values)):
            raise ContractError(f"tensor policy has duplicate {key} values")
    return entries


def ordered_tensor_names(policy: Mapping[str, Any]) -> list[str]:
    return [entry["name"] for entry in tensor_policy_entries(policy)]


def inspect_tensorflow_checkpoint(checkpoint_prefix: str | Path) -> list[dict[str, Any]]:
    """Return a sorted TensorFlow checkpoint inventory without choosing tensors."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - available in DeepVariant container
        raise ContractError("TensorFlow is required to inspect a TF checkpoint") from exc
    prefix = str(checkpoint_prefix)
    reader = tf.train.load_checkpoint(prefix)
    shapes = reader.get_variable_to_shape_map()
    dtypes = reader.get_variable_to_dtype_map()
    return [
        {"name": name, "shape": list(shapes[name]), "dtype": dtypes[name].name}
        for name in sorted(shapes)
    ]


def write_parameter_bundle(
    output_dir: str | Path,
    tensor_names: Sequence[str],
    parameters: Sequence[np.ndarray],
    *,
    metadata: Mapping[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a Flower-ready named tensor bundle with atomic directory publish."""
    target = Path(output_dir)
    if target.exists() and not overwrite:
        raise ContractError(f"immutable parameter bundle already exists: {target}")
    arrays = [np.asarray(value).copy() for value in parameters]
    schema = _tensor_schema(tensor_names, arrays)
    schema_hash = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        np.savez_compressed(tmp / "parameters.npz", **{f"tensor_{i:05d}": v for i, v in enumerate(arrays)})
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "tensor_names": list(tensor_names),
            "tensor_schema": schema,
            "schema_hash": schema_hash,
            "parameters_file": "parameters.npz",
            "parameters_sha256": _sha256(tmp / "parameters.npz"),
            **dict(metadata),
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if target.exists():
            if not overwrite:
                raise ContractError(f"immutable parameter bundle already exists: {target}")
            shutil.rmtree(target)
        os.replace(tmp, target)
        return manifest
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def read_parameter_bundle(
    bundle_dir: str | Path,
    *,
    expected_tensor_names: Sequence[str] | None = None,
    expected_architecture_hash: str | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    bundle = Path(bundle_dir)
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"parameter bundle has no manifest: {bundle}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("unsupported DeepVariant parameter bundle schema")
    names = manifest.get("tensor_names", [])
    if expected_tensor_names is not None and list(expected_tensor_names) != names:
        raise ContractError("parameter bundle tensor names/order differ from configured policy")
    if expected_architecture_hash and manifest.get("architecture_hash") != expected_architecture_hash:
        raise ContractError("parameter bundle architecture hash mismatch")
    payload = bundle / manifest.get("parameters_file", "")
    if not payload.is_file() or _sha256(payload) != manifest.get("parameters_sha256"):
        raise ContractError("parameter bundle payload missing or checksum mismatch")
    with np.load(payload, allow_pickle=False) as archive:
        arrays = [np.asarray(archive[f"tensor_{i:05d}"]).copy() for i in range(len(names))]
    schema = _tensor_schema(names, arrays)
    if schema != manifest.get("tensor_schema"):
        raise ContractError("parameter bundle tensor schema mismatch")
    schema_hash = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if schema_hash != manifest.get("schema_hash"):
        raise ContractError("parameter bundle schema hash mismatch")
    return arrays, manifest


def export_tensorflow_checkpoint(
    checkpoint_prefix: str | Path,
    output_dir: str | Path,
    tensor_policy_path: str | Path,
    *,
    metadata: Mapping[str, Any],
    checkpoint_kind: str = "local",
) -> dict[str, Any]:
    """Extract exactly the configured shared tensors from a TF checkpoint."""
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ContractError("TensorFlow is required to export a TF checkpoint") from exc
    policy = load_tensor_policy(tensor_policy_path)
    reader = tf.train.load_checkpoint(str(checkpoint_prefix))
    available = reader.get_variable_to_shape_map()
    if checkpoint_kind not in {"initial", "local"}:
        raise ContractError("checkpoint_kind must be 'initial' or 'local'")
    entries = tensor_policy_entries(policy)
    arrays = []
    for entry in entries:
        name = entry["initial_checkpoint_name"] if checkpoint_kind == "initial" else entry["local_checkpoint_name"]
        if name not in available:
            raise ContractError(f"configured shared tensor is absent from checkpoint: {name}")
        value = np.asarray(reader.get_tensor(name))
        if value.dtype.kind != "f":
            raise ContractError(f"shared tensor {name} must be floating point, got {value.dtype}")
        arrays.append(value)
    return write_parameter_bundle(
        output_dir, ordered_tensor_names(policy), arrays,
        metadata={**{k: v for k, v in policy.items() if k != "shared_tensors"}, **dict(metadata)},
    )


def materialize_tensorflow_checkpoint(
    template_checkpoint_prefix: str | Path,
    bundle_dir: str | Path,
    tensor_policy_path: str | Path,
    output_prefix: str | Path,
) -> str:
    """Create a valid TF checkpoint using shared tensors plus the fixed template.

    Starting from the fixed round-zero template resets local optimizer state.
    Non-shared tensors (including counters) are copied from that template and
    never enter the Flower aggregation payload.
    """
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise ContractError("TensorFlow is required to materialize a TF checkpoint") from exc
    policy = load_tensor_policy(tensor_policy_path)
    arrays, manifest = read_parameter_bundle(
        bundle_dir,
        expected_tensor_names=ordered_tensor_names(policy),
        expected_architecture_hash=policy["architecture_hash"],
    )
    if manifest.get("dv_config_sha256") != policy["dv_config_sha256"]:
        raise ContractError("parameter bundle dv_config.py hash differs from tensor policy")
    reader = tf.train.load_checkpoint(str(template_checkpoint_prefix))
    shapes = reader.get_variable_to_shape_map()
    values = {name: reader.get_tensor(name) for name in shapes}
    for entry, array in zip(tensor_policy_entries(policy), arrays):
        name = entry["template_checkpoint_name"]
        if name not in values:
            raise ContractError(f"shared tensor is absent from round-zero template: {name}")
        original = np.asarray(values[name])
        if original.shape != array.shape or original.dtype != array.dtype:
            raise ContractError(f"shared tensor schema differs from template for {name}")
        values[name] = array

    output = Path(output_prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    graph = tf.Graph()
    with graph.as_default():
        variables = {}
        for index, name in enumerate(sorted(values)):
            value = np.asarray(values[name])
            variable = tf.compat.v1.Variable(value, name=f"federated_tensor_{index:05d}", trainable=False)
            variables[name] = variable
        saver = tf.compat.v1.train.Saver(var_list=variables, max_to_keep=1)
        init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session(graph=graph) as session:
        session.run(init)
        saved_prefix = saver.save(session, str(output), write_meta_graph=False)
    return saved_prefix


def commit_global_bundle(
    root: str | Path,
    round_id: int,
    tensor_names: Sequence[str],
    parameters: Sequence[np.ndarray],
    *,
    parent_checkpoint_id: str,
    participant_ids: Sequence[str],
    example_counts: Mapping[str, int],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically publish an immutable aggregated model bundle."""
    if round_id < 0:
        raise ContractError("global round_id must be non-negative")
    if len(participant_ids) != len(set(participant_ids)) or set(participant_ids) != set(example_counts):
        raise ContractError("global bundle participants and example counts differ or repeat")
    if any(int(example_counts[site]) <= 0 for site in participant_ids):
        raise ContractError("every silo must contribute a positive training-example count")
    bundle_id = f"global_round_{round_id:04d}"
    destination = Path(root) / "global" / bundle_id
    return write_parameter_bundle(
        destination,
        tensor_names,
        parameters,
        metadata={
            **dict(metadata),
            "status": "committed",
            "checkpoint_id": bundle_id,
            "round_id": round_id,
            "parent_checkpoint_id": parent_checkpoint_id,
            "participant_ids": list(participant_ids),
            "example_counts": {key: int(value) for key, value in example_counts.items()},
            "num_examples_total": sum(int(example_counts[key]) for key in participant_ids),
        },
    )


def load_latest_global_bundle(
    root: str | Path,
    *,
    tensor_names: Sequence[str],
    architecture_hash: str,
) -> tuple[list[np.ndarray], dict[str, Any]] | None:
    global_root = Path(root) / "global"
    candidates: list[tuple[int, Path]] = []
    if not global_root.is_dir():
        return None
    for manifest_path in global_root.glob("global_round_*/manifest.json"):
        try:
            metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            if metadata.get("status") == "committed":
                candidates.append((int(metadata["round_id"]), manifest_path.parent))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not candidates:
        return None
    _, bundle = max(candidates, key=lambda item: item[0])
    return read_parameter_bundle(
        bundle,
        expected_tensor_names=tensor_names,
        expected_architecture_hash=architecture_hash,
    )


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--checkpoint-prefix", required=True)
    export = sub.add_parser("export")
    export.add_argument("--checkpoint-prefix", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--tensor-policy", required=True)
    export.add_argument("--metadata-json", required=True)
    export.add_argument("--checkpoint-kind", choices=("initial", "local"), default="local")
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--template-checkpoint-prefix", required=True)
    materialize.add_argument("--bundle-dir", required=True)
    materialize.add_argument("--tensor-policy", required=True)
    materialize.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_tensorflow_checkpoint(args.checkpoint_prefix), indent=2))
    elif args.command == "export":
        print(json.dumps(export_tensorflow_checkpoint(
            args.checkpoint_prefix, args.output_dir, args.tensor_policy,
            metadata=json.loads(Path(args.metadata_json).read_text(encoding="utf-8")),
            checkpoint_kind=args.checkpoint_kind), indent=2))
    else:
        print(materialize_tensorflow_checkpoint(
            args.template_checkpoint_prefix, args.bundle_dir, args.tensor_policy, args.output_prefix))


if __name__ == "__main__":  # pragma: no cover - command entry point
    _main()
