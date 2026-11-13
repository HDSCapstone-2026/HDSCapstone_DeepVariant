"""Strict FedProx math primitives for schema-approved model variables.

These helpers do not make the existing DeepVariant CLI proximal-aware. A
DeepVariant integration may use the strategy name only after its training
loop calls :func:`tensorflow_proximal_penalty` on every optimizer step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..schemas import ContractError


def validate_mu(mu: float) -> float:
    if isinstance(mu, bool):
        raise ContractError("FedProx mu must be a finite number >= 0")
    try:
        value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ContractError("FedProx mu must be a finite number >= 0") from exc
    if not np.isfinite(value) or value < 0:
        raise ContractError("FedProx mu must be a finite number >= 0")
    return value


def freeze_round_start(parameters: Mapping[str, np.ndarray], *, variable_names: Sequence[str]) -> dict[str, np.ndarray]:
    """Copy the round-start model once and make its arrays read-only."""
    names = tuple(variable_names)
    if not names or len(names) != len(set(names)) or set(parameters) != set(names):
        raise ContractError("round-start tensors must exactly match the federated variable names")
    frozen = {}
    for name in names:
        value = np.asarray(parameters[name]).copy()
        if value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ContractError(f"round-start variable {name} must be finite floating point")
        value.setflags(write=False)
        frozen[name] = value
    return frozen


def tensorflow_proximal_penalty(
    current: Mapping[str, Any],
    round_start: Mapping[str, Any],
    *,
    mu: float,
    variable_names: Sequence[str],
):
    """Return ``mu/2 * sum((w - w_t)^2)`` as a TensorFlow scalar.

    ``round_start`` must be the immutable NumPy snapshot loaded from the
    round-start bundle. The caller must keep it fixed and add this scalar to
    the task loss before applying every optimizer step. The provided variable
    list must exactly match the checkpoint schema's federated variable list.
    """
    mu = validate_mu(mu)
    names = tuple(variable_names)
    if not names or len(names) != len(set(names)):
        raise ContractError("federated variable names must be non-empty and unique")
    if set(current) != set(names) or set(round_start) != set(names):
        raise ContractError("current and round-start tensors must exactly match federated variable names")
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("TensorFlow is required for the FedProx training loss") from exc

    penalty = None
    for name in names:
        local_value = tf.convert_to_tensor(current[name])
        global_array = np.asarray(round_start[name])
        if list(global_array.shape) != local_value.shape.as_list():
            raise ContractError(f"shape mismatch for federated variable {name}")
        if str(global_array.dtype) != local_value.dtype.name:
            raise ContractError(f"dtype mismatch for federated variable {name}")
        if not local_value.dtype.is_floating:
            raise ContractError(f"federated variable {name} must be floating point")
        global_value = tf.stop_gradient(tf.convert_to_tensor(np.array(global_array, copy=True)))
        term = tf.reduce_sum(tf.square(local_value - global_value))
        penalty = term if penalty is None else penalty + term
    return tf.cast(mu / 2.0, penalty.dtype) * penalty


def weighted_mean(
    updates: Sequence[tuple[str, Mapping[str, np.ndarray], int]],
    *,
    variable_names: Sequence[str],
    expected_schema: Mapping[str, Any],
    min_clients: int,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Validate and aggregate named model variables by eligible examples."""
    names = tuple(variable_names)
    if not names or len(names) != len(set(names)):
        raise ContractError("federated variable names must be non-empty and unique")
    if not isinstance(min_clients, int) or min_clients < 1:
        raise ContractError("min_clients must be a positive integer")
    if len(updates) < min_clients:
        raise ContractError(f"quorum not met: received {len(updates)}, require {min_clients}")

    total_examples = 0
    weighted: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    accepted = set()
    for client_id, payload, raw_count in updates:
        if not isinstance(client_id, str) or not client_id or client_id in accepted:
            raise ContractError("client update IDs must be non-empty and unique")
        accepted.add(client_id)
        if set(payload) != set(names):
            raise ContractError(f"client update {client_id} tensor names do not match checkpoint schema")
        if not isinstance(raw_count, (int, np.integer)) or int(raw_count) <= 0:
            raise ContractError(f"client update {client_id} has invalid eligible example count")
        count = int(raw_count)
        counts[client_id] = count
        total_examples += count
        for name in names:
            value = np.asarray(payload[name])
            expected = expected_schema.get(name)
            if expected is None:
                raise ContractError(f"missing schema entry for {name}")
            if list(value.shape) != list(expected.get("shape", [])):
                raise ContractError(f"shape mismatch for {name}")
            if str(value.dtype) != str(expected.get("dtype")):
                raise ContractError(f"dtype mismatch for {name}")
            if value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ContractError(f"federated variable {name} must contain finite floating-point values")
            if name not in weighted:
                weighted[name] = value.astype(np.float64) * count
            else:
                weighted[name] += value.astype(np.float64) * count

    result = {name: (value / total_examples).astype(np.dtype(expected_schema[name]["dtype"]))
              for name, value in weighted.items()}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ContractError("weighted aggregation produced a non-finite model tensor")
    return result, counts
