#!/usr/bin/env python3
"""Validate and package a completed DeepVariant FedProx local update."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    for name in ("update-npz", "round-start-npz", "schema-json", "trainer-metrics", "output-dir"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--experiment-id", required=True)
    ap.add_argument("--site-id", required=True)
    ap.add_argument("--round-id", required=True, type=int)
    ap.add_argument("--attempt-id", required=True)
    ap.add_argument("--round-start-checkpoint-id", required=True)
    ap.add_argument("--config-hash", required=True)
    ap.add_argument("--mu", required=True, type=float)
    ap.add_argument("--optimizer", required=True)
    ap.add_argument("--momentum", required=True, type=float)
    ap.add_argument("--use-ema", required=True, choices=("true", "false"))
    ap.add_argument("--ema-momentum", required=True, type=float)
    ap.add_argument("--freeze-through", required=True, choices=("none", "mixed8", "mixed10"))
    ap.add_argument("--learning-rate", required=True, type=float)
    ap.add_argument("--batch-size", required=True, type=int)
    ap.add_argument("--expected-epochs", required=True, type=int)
    args = ap.parse_args()
    if not math.isfinite(args.mu) or args.mu <= 0:
        raise SystemExit("a federated FedProx update requires mu > 0")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.batch_size <= 0:
        raise SystemExit("invalid training configuration")
    for value, name in ((args.config_hash, "config hash"),):
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise SystemExit(f"invalid {name}")

    schema = json.loads(args.schema_json.read_text(encoding="utf-8"))
    trainer = json.loads(args.trainer_metrics.read_text(encoding="utf-8"))
    variables = schema.get("variables", [])
    if not variables or schema.get("schema_hash") is None:
        raise SystemExit("validated checkpoint schema is missing")
    if not any(item.get("variable_class") == "trainable_weight" for item in variables):
        raise SystemExit("checkpoint schema contains no FedProx trainable weights")
    if trainer.get("fedprox_loss_active") is not True or float(trainer.get("fedprox_mu", -1)) != args.mu:
        raise SystemExit("trainer did not attest the configured proximal objective")
    if trainer.get("freeze_through") != args.freeze_through:
        raise SystemExit("trainer did not use the configured DeepVariant freeze policy")
    if (not isinstance(trainer.get("trainable_layer_count"), int)
            or trainer["trainable_layer_count"] < 1
            or not isinstance(trainer.get("trainable_variable_count"), int)
            or trainer["trainable_variable_count"] < 1
            or not isinstance(trainer.get("trainable_layer_names"), list)
            or not trainer["trainable_layer_names"]
            or not all(isinstance(name, str) and name for name in trainer["trainable_layer_names"])
            or len(trainer["trainable_layer_names"]) != trainer["trainable_layer_count"]
            or not isinstance(trainer.get("trainable_variable_names"), list)
            or not trainer["trainable_variable_names"]
            or not all(isinstance(name, str) and name for name in trainer["trainable_variable_names"])):
        raise SystemExit("trainer omitted the trainable-layer/variable freeze audit")
    active_trainable_names = trainer["trainable_variable_names"]
    if (len(set(active_trainable_names)) != len(active_trainable_names)
            or len(active_trainable_names) != trainer["trainable_variable_count"]):
        raise SystemExit("trainer trainable variable names/count do not agree")
    schema_trainable_names = {
        item.get("model_variable_name") for item in variables
        if item.get("variable_class") == "trainable_weight"
    }
    if not set(active_trainable_names).issubset(schema_trainable_names):
        raise SystemExit("trainer reports a trainable variable outside the checkpoint schema")
    active_trainable_names = set(active_trainable_names)
    if trainer.get("local_steps", 0) <= 0 or trainer.get("eligible_examples", 0) <= 0:
        raise SystemExit("trainer emitted no complete local update")
    if trainer.get("local_epochs", 0) < 1 or trainer.get("local_epochs", 0) > args.expected_epochs:
        raise SystemExit("configured local epoch count is invalid")
    local_epochs_completed = float(trainer.get("local_epochs_completed", float("nan")))
    if not math.isfinite(local_epochs_completed) or not 0 < local_epochs_completed <= args.expected_epochs:
        raise SystemExit("actual local epoch progress is invalid")
    train_loss = float(trainer["train_loss"])
    validation_loss = float(trainer["validation_loss"])
    proximal_penalty = float(trainer.get("proximal_penalty_last_step", float("nan")))
    if (not math.isfinite(train_loss) or not math.isfinite(validation_loss)
            or not math.isfinite(proximal_penalty) or proximal_penalty < 0):
        raise SystemExit("trainer metrics are missing or non-finite")

    local = np.load(args.update_npz, allow_pickle=False)
    start = np.load(args.round_start_npz, allow_pickle=False)
    keys = [f"tensor_{index:05d}" for index in range(len(variables))]
    if set(local.files) != set(keys) or set(start.files) != set(keys):
        raise SystemExit("local update tensor set differs from the approved schema")
    update_norm_squared = 0.0
    proximal_variables = 0
    update_arrays = {}
    tensor_hashes = {}
    for index, item in enumerate(variables):
        key = keys[index]
        current = np.asarray(local[key])
        initial = np.asarray(start[key])
        if (list(current.shape) != item.get("shape") or str(current.dtype) != item.get("dtype")
                or current.dtype.kind != "f" or not np.isfinite(current).all()):
            raise SystemExit(f"local update tensor is invalid: {item.get('name')}")
        if current.shape != initial.shape or current.dtype != initial.dtype or not np.isfinite(initial).all():
            raise SystemExit(f"round-start tensor is invalid: {item.get('name')}")
        if item.get("variable_class") == "trainable_weight":
            delta = current.astype(np.float64) - initial.astype(np.float64)
            if item.get("model_variable_name") in active_trainable_names:
                update_norm_squared += float(np.dot(delta.reshape(-1), delta.reshape(-1)))
                proximal_variables += 1
            elif not np.array_equal(current, initial):
                raise SystemExit(f"frozen model variable changed during local training: {item.get('name')}")
        elif item.get("variable_class") == "non_trainable_model_state" and not np.array_equal(current, initial):
            raise SystemExit(f"non-trainable model state changed during local training: {item.get('name')}")
        elif item.get("variable_class") == "ema_inference_weight":
            paired_name = item.get("paired_trainable_name", "").removeprefix("trainable/")
            if paired_name not in active_trainable_names and not np.array_equal(current, initial):
                raise SystemExit(f"EMA weight for a frozen layer changed during local training: {item.get('name')}")
        update_arrays[key] = current
        tensor_hashes[item["name"]] = hashlib.sha256(current.tobytes(order="C")).hexdigest()
    if proximal_variables == 0:
        raise SystemExit("no trainable weights were included in the FedProx update")
    update_norm = math.sqrt(update_norm_squared)
    if not math.isfinite(update_norm):
        raise SystemExit("update norm is not finite")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit("update bundle directory is not empty; attempts are immutable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = args.output_dir / "tensors.npz"
    np.savez(payload, **update_arrays)
    manifest = {
        "bundle_schema_version": schema.get("bundle_schema_version"),
        "bundle_type": "client_update",
        "status": "validated",
        "schema_hash": schema["schema_hash"],
        "config_hash": args.config_hash,
        "deepvariant_version": schema["deepvariant_version"],
        "container_image_digest": schema["container_image_digest"],
        "dv_config_sha256": schema["dv_config_sha256"],
        "reference_build": schema["reference_build"],
        "channel_list": schema["channel_list"],
        "example_info_sha256": schema["example_info_sha256"],
        "initial_checkpoint_files": schema["initial_checkpoint_files"],
        "variables": [{**item, "payload_key": f"tensor_{index:05d}"}
                      for index, item in enumerate(variables)],
        "excluded_variable_classes": schema.get("excluded_variable_classes", []),
        "payload_file": payload.name,
        "payload_sha256": digest(payload),
        "tensor_sha256": tensor_hashes,
        "experiment_id": args.experiment_id,
        "site_id": args.site_id,
        "round_id": args.round_id,
        "attempt_id": args.attempt_id,
        "checkpoint_id": f"{args.site_id}-round-{args.round_id}-{args.attempt_id}",
        "source_global_model_id": args.round_start_checkpoint_id,
        "mu": args.mu,
        "freeze_through": args.freeze_through,
        "eligible_examples": int(trainer["eligible_examples"]),
        "variable_names": [item["name"] for item in variables],
        "fedprox_loss_active": True,
        "optimizer_state_policy": schema["optimizer_state_policy"],
        "ema_inference_policy": schema["ema_inference_policy"],
        "compatibility_gate": schema.get("compatibility_gate", {}),
        "metrics": {
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "proximal_penalty_last_step": proximal_penalty,
            "local_epochs": int(trainer["local_epochs"]),
            "local_epochs_completed": local_epochs_completed,
            "local_steps": int(trainer["local_steps"]),
            "optimizer": args.optimizer,
            "momentum": args.momentum,
            "use_ema": args.use_ema == "true",
            "ema_momentum": args.ema_momentum,
            "freeze_through": args.freeze_through,
            "trainable_layer_count": int(trainer["trainable_layer_count"]),
            "trainable_layer_names": trainer["trainable_layer_names"],
            "trainable_variable_count": int(trainer["trainable_variable_count"]),
            "trainable_variable_names": trainer["trainable_variable_names"],
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "update_norm": update_norm,
        },
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
