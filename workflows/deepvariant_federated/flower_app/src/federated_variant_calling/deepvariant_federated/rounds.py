"""Immutable site/round/attempt storage helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..monitoring.events import utc_now
from ..schemas import ContractError, SILO_IDS, path_is_within


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_exclusive_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def create_attempt(
    experiment_root: str | Path,
    site_id: str,
    round_id: int,
    attempt_id: str,
    *,
    site_allowlist_root: str | Path,
    request: dict[str, Any],
) -> Path:
    """Create a fresh attempt beneath both experiment and site allowlists."""
    if round_id < 1:
        raise ContractError("round_id must be >= 1")
    for label, value in (("site_id", site_id), ("attempt_id", attempt_id)):
        if not value or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for ch in value):
            raise ContractError(f"{label} is not a safe identifier")
    if site_id not in SILO_IDS:
        raise ContractError(f"site_id must be one of {list(SILO_IDS)}")
    root = Path(experiment_root).expanduser().resolve(strict=False)
    site_root = Path(site_allowlist_root).expanduser().resolve(strict=False)
    expected_site_root = (root / "sites" / site_id).resolve(strict=False)
    if site_root != expected_site_root:
        raise ContractError("site allowlist must be exactly this experiment's sites/<site_id> root")
    attempt = (expected_site_root / "rounds" / str(round_id) / "attempts" / attempt_id).resolve(strict=False)
    if not path_is_within(attempt, site_root):
        raise ContractError("resolved site attempt path escapes its site allowlist")
    attempt.mkdir(parents=True, exist_ok=False)
    for name in ("nextflow", "local_checkpoint", "update.bundle"):
        (attempt / name).mkdir()
    request_record = {
        **request,
        "site_id": site_id,
        "round_id": round_id,
        "attempt_id": attempt_id,
        "created_at": utc_now(),
    }
    request_record["request_sha256"] = canonical_hash(request_record)
    _write_exclusive_json(attempt / "request.json", request_record)
    _write_exclusive_json(attempt / "status.json", {
        "status": "created", "site_id": site_id, "round_id": round_id,
        "attempt_id": attempt_id, "experiment_id": request.get("experiment_id"),
        "config_hash": request.get("config_hash"),
        "round_start_checkpoint_id": request.get("round_start_checkpoint_id"),
        "created_at": request_record["created_at"], "updated_at": request_record["created_at"],
    })
    _write_exclusive_json(attempt / "metrics.json", {
        "metric_type": "client_training", "status": "pending", "site_id": site_id,
        "round_id": round_id, "attempt_id": attempt_id,
        "experiment_id": request.get("experiment_id"), "config_hash": request.get("config_hash"),
        "mu": request.get("mu"), "metrics": {},
    })
    return attempt


def write_terminal_status(attempt_root: str | Path, status: dict[str, Any]) -> None:
    """Write one terminal status record without replacing an earlier terminal record."""
    if status.get("status") not in {"completed", "failed", "cancelled", "timed_out"}:
        raise ContractError("terminal status must be completed, failed, cancelled, or timed_out")
    path = Path(attempt_root).resolve(strict=False) / "status.json"
    if not (Path(attempt_root).resolve(strict=False) / "request.json").is_file():
        raise ContractError("attempt request.json is missing")
    value = {**status, "updated_at": utc_now()}
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        prior = json.loads(path.read_text())
        if prior.get("status") in {"completed", "failed", "cancelled", "timed_out"}:
            raise ContractError("terminal status is immutable")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
