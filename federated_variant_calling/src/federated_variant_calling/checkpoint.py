"""Atomic, schema-aware checkpoint registry for the synthetic FedAvg path."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any, Iterable

import numpy as np

from .schemas import ContractError


def _array_schema(parameters: Iterable[np.ndarray], names: Iterable[str] | None = None) -> dict[str, Any]:
    arrays = list(parameters)
    if not arrays:
        raise ContractError("a model must contain at least one parameter array")
    names_list = list(names or (f"param_{i:04d}" for i in range(len(arrays))))
    if len(names_list) != len(arrays) or len(set(names_list)) != len(names_list):
        raise ContractError("parameter names must be unique and match parameter count")
    entries = []
    for name, array in zip(names_list, arrays):
        value = np.asarray(array)
        if not np.isfinite(value).all():
            raise ContractError(f"parameter {name} contains NaN or Inf")
        entries.append({"name": name, "shape": list(value.shape), "dtype": str(value.dtype)})
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return {"parameters": entries, "hash": hashlib.sha256(payload).hexdigest()}


def validate_parameters(
    parameters: Iterable[np.ndarray],
    expected_schema: dict[str, Any] | None = None,
    names: Iterable[str] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    arrays = [np.asarray(value).copy() for value in parameters]
    schema = _array_schema(arrays, names)
    if expected_schema is not None:
        if schema["hash"] != expected_schema.get("hash"):
            raise ContractError(
                f"incompatible parameter schema: expected {expected_schema.get('hash')}, got {schema['hash']}"
            )
        if schema["parameters"] != expected_schema.get("parameters"):
            raise ContractError("parameter shape or dtype mismatch")
    return arrays, schema


def parameter_delta_norm(before: Iterable[np.ndarray], after: Iterable[np.ndarray]) -> float:
    left, _ = validate_parameters(before)
    right, _ = validate_parameters(after)
    if len(left) != len(right):
        raise ContractError("cannot compare parameter lists with different lengths")
    return float(np.sqrt(sum(float(np.square(a - b).sum()) for a, b in zip(left, right))))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_write_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


@dataclass(frozen=True)
class LoadedCheckpoint:
    round_id: int
    parameters: list[np.ndarray]
    metadata: dict[str, Any]


class CheckpointStore:
    """A registry where only a payload with a committed metadata sidecar is loadable."""

    def __init__(self, root: str | Path, experiment_id: str):
        self.root = Path(root) / "checkpoints"
        self.experiment_id = experiment_id
        self.root.mkdir(parents=True, exist_ok=True)

    def commit(
        self,
        round_id: int,
        parameters: Iterable[np.ndarray],
        participant_ids: Iterable[str],
        example_counts: dict[str, int],
        *,
        run_id: str,
        started_at: str,
        committed_at: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arrays, schema = validate_parameters(parameters)
        if round_id < 0:
            raise ContractError("round_id must be non-negative")
        participants = list(participant_ids)
        if len(participants) != len(set(participants)):
            raise ContractError("duplicate checkpoint participants")
        if set(participants) != set(example_counts):
            raise ContractError("checkpoint participant IDs and example counts differ")
        if any(int(count) <= 0 for count in example_counts.values()):
            raise ContractError("checkpoint example counts must be positive")

        payload = {"round_id": round_id, "schema": schema, "parameters": arrays}
        filename = f"global_round_{round_id:03d}.pt"
        path = self.root / filename
        if path.exists() or path.with_suffix(".json").exists():
            raise ContractError(f"immutable checkpoint already exists for round {round_id}")
        _atomic_write_bytes(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        metadata = {
            "status": "committed",
            "experiment_id": self.experiment_id,
            "run_id": run_id,
            "round_id": round_id,
            "participant_ids": participants,
            "example_counts": {key: int(value) for key, value in example_counts.items()},
            "started_at": started_at,
            "committed_at": committed_at,
            "schema_hash": schema["hash"],
            "checkpoint_sha256": _sha256(path),
            "checkpoint_path": str(path),
        }
        if extra:
            metadata.update(extra)
        _atomic_write_json(path.with_suffix(".json"), metadata)
        _atomic_write_json(self.root / "latest.json", metadata)
        return metadata

    def load(self, round_id: int) -> LoadedCheckpoint:
        path = self.root / f"global_round_{round_id:03d}.pt"
        metadata_path = path.with_suffix(".json")
        if not path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(f"round {round_id} is not fully committed")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "committed" or metadata.get("round_id") != round_id:
            raise ContractError(f"invalid checkpoint metadata for round {round_id}")
        if metadata.get("checkpoint_sha256") != _sha256(path):
            raise ContractError(f"checkpoint hash mismatch for round {round_id}")
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        arrays, schema = validate_parameters(payload.get("parameters", []), payload.get("schema"))
        if schema["hash"] != metadata.get("schema_hash"):
            raise ContractError(f"checkpoint schema hash mismatch for round {round_id}")
        return LoadedCheckpoint(round_id=round_id, parameters=arrays, metadata=metadata)

    def load_latest(self) -> LoadedCheckpoint | None:
        candidates = []
        for metadata_path in self.root.glob("global_round_*.json"):
            try:
                metadata = json.loads(metadata_path.read_text())
                if metadata.get("status") == "committed":
                    candidates.append(int(metadata["round_id"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return self.load(max(candidates)) if candidates else None

