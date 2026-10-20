"""Persistent, silo-scoped Nextflow work-cache selection."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re

from .schemas import ContractError


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def persistent_nextflow_work_dir(
    output_root: str | Path,
    silo_id: str,
    cache_version: str = "v1",
) -> Path:
    """Return a stable per-silo work directory and adopt a prior run's cache.

    Nextflow stores both its resume database and task work directories under
    the launch/work directory used by this project. On the first call, adopt
    the newest existing attempt work directory with a Nextflow cache so that
    completed tasks from earlier attempts can be resumed. Future calls use
    the recorded directory. A cache version change creates a fresh namespace.
    """
    if not _SAFE_COMPONENT.fullmatch(silo_id):
        raise ContractError(f"unsafe silo id for Nextflow cache: {silo_id!r}")
    if not _SAFE_COMPONENT.fullmatch(cache_version):
        raise ContractError(f"unsafe Nextflow cache version: {cache_version!r}")

    site_root = (Path(output_root).expanduser().resolve() / "sites" / silo_id).resolve()
    site_root.mkdir(parents=True, exist_ok=True)
    cache_root = site_root / "nextflow_cache" / cache_version
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_root / "cache.json"

    # Serialize first-time adoption and pointer creation across client
    # controllers sharing the experiment filesystem.
    with (cache_root / "resolve.lock").open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        work_dir: Path | None = None
        if manifest_path.is_file():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                if payload.get("schema_version") != 1:
                    raise ContractError("unsupported Nextflow cache manifest schema")
                if payload.get("silo_id") != silo_id or payload.get("cache_version") != cache_version:
                    raise ContractError("Nextflow cache manifest identity mismatch")
                candidate = Path(payload["work_dir"]).expanduser().resolve()
                candidate.relative_to(site_root)
                if candidate.is_dir():
                    work_dir = candidate
            except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
                raise ContractError(f"invalid Nextflow cache manifest {manifest_path}: {exc}") from exc

        adopted_existing = False
        if work_dir is None and cache_version == "v1":
            candidates = []
            for candidate in (site_root / "rounds").glob("*/attempt_*/nextflow_work"):
                cache_db = candidate / ".nextflow" / "cache"
                if cache_db.is_dir() and any(cache_db.iterdir()):
                    try:
                        candidate.resolve().relative_to(site_root)
                    except ValueError:
                        continue
                    candidates.append(candidate)
            if candidates:
                work_dir = max(
                    candidates,
                    key=lambda path: (path / ".nextflow" / "cache").stat().st_mtime_ns,
                ).resolve()
                adopted_existing = True

        if work_dir is None:
            work_dir = (cache_root / "nextflow_work").resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

        # The manifest is atomically replaced so an interrupted controller
        # cannot leave a partially written cache pointer.
        payload = {
            "schema_version": 1,
            "silo_id": silo_id,
            "cache_version": cache_version,
            "work_dir": str(work_dir),
            "adopted_existing_attempt_cache": adopted_existing,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "resume_policy": "Nextflow task hashes decide which outputs are reusable",
        }
        temporary = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, manifest_path)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    return work_dir
