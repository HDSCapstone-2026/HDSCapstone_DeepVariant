#!/usr/bin/env python3
"""Check the pinned DeepVariant patch and its FedProx loss/gradient in TensorFlow.

Run this inside the exact DeepVariant training image after applying the source
patch. The probe exercises the same objective helper imported by train.py.
It does not substitute for running a real DeepVariant local training job.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_schema_hash(schema: dict) -> str:
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    return hashlib.sha256(json.dumps(material, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patched-train-py", type=Path, required=True)
    parser.add_argument("--objective-module", type=Path, required=True)
    parser.add_argument("--patch-metadata", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--initial-bundle", type=Path, required=True)
    parser.add_argument("--training-image-sha256", required=True)
    parser.add_argument("--freeze-through", required=True, choices=("none", "mixed8", "mixed10"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not re.fullmatch(r"[a-f0-9]{64}", args.training_image_sha256):
        raise SystemExit("training image SHA-256 must be 64 lowercase hex characters")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    if schema.get("compatibility_gate", {}).get("status") != "passed":
        raise SystemExit("FedProx hook probe requires a validated checkpoint schema")
    schema_hash = canonical_schema_hash(schema)
    if schema.get("schema_hash") != schema_hash:
        raise SystemExit("checkpoint schema hash is not canonical")
    if schema.get("container_image_digest") != f"sha256:{args.training_image_sha256}":
        raise SystemExit("probe image digest differs from the checkpoint schema")

    bundle_dir = args.initial_bundle.expanduser().resolve(strict=True)
    bundle = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    payload = (bundle_dir / bundle.get("payload_file", "")).resolve(strict=True)
    if bundle_dir not in payload.parents:
        raise SystemExit("seed checkpoint tensor payload escapes its bundle")
    if (bundle.get("status") != "validated" or bundle.get("schema_hash") != schema_hash
            or hashlib.sha256(payload.read_bytes()).hexdigest() != bundle.get("payload_sha256")):
        raise SystemExit("FedProx hook probe requires the validated seed checkpoint bundle")

    source = args.patched_train_py.read_text(encoding="utf-8")
    metadata = json.loads(args.patch_metadata.read_text(encoding="utf-8"))
    expected_train_hash = sha256(args.patched_train_py)
    expected_objective_hash = sha256(args.objective_module)
    loader_start = source.find("def _fedprox_load_round_start(model):")
    loader_end = source.find("\ndef _fedprox_write_update", loader_start)
    loader_source = source[loader_start:loader_end] if loader_start >= 0 and loader_end > loader_start else ""
    numpy_import = loader_source.find("import numpy as np")
    first_numpy_use = loader_source.find("np.")
    proximal_call = "fedprox_objective.proximal_penalty("
    gradient_call = "gradients = tape.gradient(loss, model.trainable_variables)"
    freeze_source_markers = (
        "def _fedprox_frozen_inceptionv3(*args, **kwargs):",
        "layer.trainable = index > last",
        "def _fedprox_clone_keep_trainable(model, *args, **kwargs):",
        "clone_layer.trainable = source_layer.trainable",
        "keras_modeling.inceptionv3 = _fedprox_frozen_inceptionv3",
        "tf.keras.models.clone_model = _fedprox_clone_keep_trainable",
        "_FEDPROX_FREEZE_THROUGH = flags.DEFINE_string(",
    )
    if ("FEDPROX_HOOK_DEEPVARIANT_R1_10" not in source
            or "from deepvariant import fedprox_objective" not in source
            or "if _FEDPROX_OBJECTIVE_METHOD.value == 'fedprox':" not in source
            or proximal_call not in source
            or "loss += tf.nn.scale_regularization_loss(proximal_loss)" not in source
            or "tf.stop_gradient(tf.identity(variable))" not in source
            or gradient_call not in source
            or source.index("loss += tf.nn.scale_regularization_loss(proximal_loss)") > source.index(gradient_call)
            or numpy_import < 0 or first_numpy_use < 0 or numpy_import > first_numpy_use
            or any(marker not in source for marker in freeze_source_markers)
            or "n_steps_iter = num_train_steps - train_step" not in source
            or "if federated_resume_steps < num_train_steps:" not in source
            or metadata.get("freeze_policy") != "centralized_train_frozen_layer_flags_and_ema_clone_policy"
            or metadata.get("local_step_policy") != "execute_all_remaining_steps_in_final_iteration"
            or metadata.get("resume_input_replay_policy") != "replay_dataset_prefix_only_when_optimizer_steps_remain"
            or metadata.get("saved_model_export_policy") != "skip_when_federated_tensor_update_is_requested"
            or metadata.get("ema_finalization_policy") != "refresh_ema_model_from_final_raw_model_before_federated_update"
            or metadata.get("checkpoint_save_policy") != "preserve_verified_resume_checkpoint_until_first_completed_optimizer_step"
            or "if train_step > federated_resume_steps:" not in source
            or "if not _FEDPROX_UPDATE_NPZ.value:" not in source
            or "logging.info('Skipping SavedModel export for federated tensor update')" not in source
            or metadata.get("patched_train_py_sha256") != expected_train_hash
            or metadata.get("proximal_objective_py_sha256") != expected_objective_hash):
        raise SystemExit("patched DeepVariant source does not place its round-fixed proximal loss before gradients, or hashes differ")

    spec = importlib.util.spec_from_file_location("deepvariant_fedprox_objective", args.objective_module)
    if spec is None or spec.loader is None:
        raise SystemExit("cannot import the patched FedProx objective helper")
    objective_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(objective_module)

    current = tf.Variable([1.25, -0.5, 2.0], dtype=tf.float32)
    initial = tf.constant([0.25, 0.5, -1.0], dtype=tf.float32)
    task_target = tf.constant([-0.25, 0.0, 1.0], dtype=tf.float32)
    mu = 0.01
    with tf.GradientTape() as tape:
        task_loss = 0.5 * tf.reduce_sum(tf.square(current - task_target))
        proximal_loss = objective_module.proximal_penalty([current], [initial], mu)
        combined = task_loss + proximal_loss
    proximal_gradient = tape.gradient(combined, current)
    expected_gradient = (current - task_target) + mu * (current - initial)
    np.testing.assert_allclose(proximal_gradient.numpy(), expected_gradient.numpy(), rtol=1e-6, atol=1e-7)
    expected_penalty = (mu / 2.0) * float(tf.reduce_sum(tf.square(current - initial)).numpy())
    np.testing.assert_allclose(float(proximal_loss.numpy()), expected_penalty, rtol=1e-6, atol=1e-7)

    with tf.GradientTape() as tape:
        nonprox_task = 0.5 * tf.reduce_sum(tf.square(current - task_target))
        zero_mu_term = objective_module.proximal_penalty([current], [initial], 0.0)
        zero_mu_loss = nonprox_task + zero_mu_term
    zero_mu_gradient = tape.gradient(zero_mu_loss, current)
    base_gradient = current - task_target
    np.testing.assert_array_equal(zero_mu_loss.numpy(), nonprox_task.numpy())
    np.testing.assert_array_equal(zero_mu_gradient.numpy(), base_gradient.numpy())

    step_weight = tf.Variable([2.0, -1.0], dtype=tf.float32)
    fixed_round_start = tf.constant([0.0, 0.0], dtype=tf.float32)
    fixed_snapshot = fixed_round_start.numpy().copy()
    with tf.GradientTape() as tape:
        step_penalty = objective_module.proximal_penalty([step_weight], [fixed_round_start], mu)
    gradient = tape.gradient(step_penalty, step_weight)
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.1)
    distance_before = float(tf.norm(step_weight - fixed_round_start).numpy())
    optimizer.apply_gradients([(gradient, step_weight)])
    distance_after = float(tf.norm(step_weight - fixed_round_start).numpy())
    if not distance_after < distance_before or not np.array_equal(fixed_round_start.numpy(), fixed_snapshot):
        raise SystemExit("FedProx optimizer probe did not move toward its fixed round-start tensor")

    proof = {
        "status": "passed",
        "validated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "schema_hash": schema_hash,
        "checkpoint_id": bundle.get("model_id") or bundle.get("checkpoint_id"),
        "payload_sha256": bundle["payload_sha256"],
        "training_image_sha256": args.training_image_sha256,
        "freeze_through": args.freeze_through,
        "freeze_policy": "centralized_train_frozen_layer_flags_and_ema_clone_policy",
        "local_step_policy": "execute_all_remaining_steps_in_final_iteration",
        "resume_input_replay_policy": "replay_dataset_prefix_only_when_optimizer_steps_remain",
        "saved_model_export_policy": "skip_when_federated_tensor_update_is_requested",
        "ema_finalization_policy": "refresh_ema_model_from_final_raw_model_before_federated_update",
        "checkpoint_save_policy": "preserve_verified_resume_checkpoint_until_first_completed_optimizer_step",
        "patched_train_py_sha256": expected_train_hash,
        "proximal_objective_py_sha256": expected_objective_hash,
        "mu": mu,
        "optimizer_step": {"status": "passed", "round_start_fixed": True,
                            "distance_before": distance_before, "distance_after": distance_after},
        "positive_mu_gradient": {"status": "passed", "scaled_by_mu": True},
        "zero_mu_equivalence": {"status": "passed", "loss_equal_to_task_loss": True,
                                 "gradient_equal_to_task_gradient": True},
    }
    output = args.output.expanduser().resolve(strict=False)
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable FedProx probe evidence: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(proof, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
