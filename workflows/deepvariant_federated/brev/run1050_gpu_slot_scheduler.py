#!/usr/bin/env python3
"""Grant S5 a GPU only after a same-round S1-S4 update is complete."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from datetime import datetime, timezone

GPU_BY_SITE = {"S1": 0, "S2": 1, "S3": 2, "S4": 3}


def read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def completed_update(run_root: Path, site_id: str, request: dict) -> tuple[Path, dict] | None:
    round_root = run_root / "clients" / site_id / "experiment" / "sites" / site_id / "rounds" / str(request["round_id"])
    if not round_root.is_dir():
        return None
    for metrics_path in sorted(round_root.glob("attempts/*/metrics.json"), reverse=True):
        metrics = read_json(metrics_path)
        if not metrics or metrics.get("status") != "completed":
            continue
        if (metrics.get("site_id") != site_id
                or int(metrics.get("round_id", -1)) != int(request["round_id"])
                or metrics.get("round_start_checkpoint_id") != request.get("round_start_checkpoint_id")
                or metrics.get("config_hash") != request.get("config_hash")):
            continue
        attempt_request = read_json(metrics_path.parent / "request.json") or {}
        resume_material = attempt_request.get("resume_material", {})
        assignment_id = (attempt_request.get("assignment_id") or resume_material.get("assignment_id"))
        if assignment_id != request.get("assignment_id"):
            continue
        return metrics_path, metrics
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--site-id", default="S5")
    parser.add_argument("--interval-seconds", type=float, default=2.0)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    run_root = args.run_root.expanduser().resolve(strict=True)
    gate_root = (run_root / "clients" / args.site_id / "experiment" / "sites" / args.site_id / "gpu_slot_gate")
    request_root = gate_root / "requests"
    grant_root = gate_root / "grants"
    request_root.mkdir(parents=True, exist_ok=True)
    grant_root.mkdir(parents=True, exist_ok=True)
    log_path = run_root / "logs" / "gpu_slot_scheduler.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(event: dict) -> None:
        record = {"at": datetime.now(timezone.utc).isoformat(), **event}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    log({"event": "started", "run_root": str(run_root), "gpu_by_site": GPU_BY_SITE})
    while True:
        if args.stop_file and args.stop_file.exists():
            log({"event": "stopped", "reason": "stop file"})
            return 0
        if args.server_pid:
            try:
                os.kill(args.server_pid, 0)
            except OSError:
                log({"event": "stopped", "reason": "server process exited"})
                return 0
        for request_path in sorted(request_root.glob("round_*.json")):
            request = read_json(request_path)
            if not request or request.get("status") != "waiting":
                continue
            round_id = request.get("round_id")
            if not isinstance(round_id, int) or request.get("site_id") != "S5":
                log({"event": "invalid_request", "path": str(request_path)})
                continue
            grant_path = grant_root / request_path.name
            existing = read_json(grant_path)
            if existing:
                # Existing grants are resumable only for the same exact request.
                expected_keys = ("assignment_id", "round_id", "round_start_checkpoint_id", "config_hash")
                if any(existing.get(key) != request.get(key) for key in expected_keys):
                    log({"event": "grant_conflict", "round_id": round_id, "path": str(grant_path)})
                    continue
                continue
            for site_id, gpu_id in GPU_BY_SITE.items():
                completion = completed_update(run_root, site_id, request)
                if completion is None:
                    continue
                metrics_path, metrics = completion
                grant = {
                    "schema_version": 1, "status": "granted", "site_id": "S5",
                    "round_id": round_id, "source_round_id": round_id,
                    "assignment_id": request.get("assignment_id"),
                    "round_start_checkpoint_id": request.get("round_start_checkpoint_id"),
                    "round_start_bundle": request.get("round_start_bundle"),
                    "config_hash": request.get("config_hash"),
                    "released_by_site": site_id, "gpu_id": gpu_id,
                    "source_attempt_id": metrics.get("attempt_id"),
                    "source_metrics_sha256": sha256(metrics_path),
                    "granted_at": datetime.now(timezone.utc).isoformat(),
                }
                temporary = grant_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(grant, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                try:
                    os.link(temporary, grant_path)
                except FileExistsError:
                    pass
                finally:
                    temporary.unlink(missing_ok=True)
                log({"event": "granted", **grant})
                break
        time.sleep(max(0.25, args.interval_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
