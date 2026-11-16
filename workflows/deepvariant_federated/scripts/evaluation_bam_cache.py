#!/usr/bin/env python3
"""Small, provenance-checked cache for server-only evaluation BAMs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re


SCHEMA_VERSION = 1


def sample_component(sample_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample_id):
        raise ValueError(f"unsafe sample ID for BAM cache: {sample_id!r}")
    return sample_id


def file_identity(path: str | Path) -> dict[str, int | str]:
    resolved = Path(path).expanduser().resolve(strict=True)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "device": int(stat.st_dev),
        "inode": int(stat.st_ino),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _payload_identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {
        "device": int(stat.st_dev),
        "inode": int(stat.st_ino),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def cache_paths(cache_root: str | Path, sample_id: str) -> tuple[Path, Path, Path]:
    root = Path(cache_root).expanduser().resolve(strict=False)
    sample_root = root / sample_component(sample_id)
    if sample_root.is_symlink():
        raise ValueError(f"evaluation BAM cache sample directory must not be a symlink: {sample_root}")
    return sample_root / "reads.bam", sample_root / "reads.bam.bai", sample_root / "cache.json"


def load_cached_bam(
    cache_root: str | Path,
    sample_id: str,
    *,
    source_cram: str | Path,
    source_crai: str | Path,
    reference: str | Path,
) -> tuple[Path, Path] | None:
    bam, bai, metadata_path = cache_paths(cache_root, sample_id)
    if not (bam.is_file() and bai.is_file() and metadata_path.is_file()):
        return None
    try:
        root = Path(cache_root).expanduser().resolve(strict=False)
        sample_root = bam.parent.resolve(strict=True)
        if sample_root.parent != root or metadata_path.is_symlink():
            return None
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_inputs = {
            "source_cram": file_identity(source_cram),
            "source_crai": file_identity(source_crai),
            "reference": file_identity(reference),
        }
        if (metadata.get("schema_version") != SCHEMA_VERSION
                or metadata.get("sample_id") != sample_id
                or metadata.get("inputs") != expected_inputs
                or metadata.get("bam") != _payload_identity(bam)
                or metadata.get("bai") != _payload_identity(bai)):
            return None
        if bam.resolve(strict=True).parent != sample_root:
            return None
        if bai.resolve(strict=True).parent != sample_root:
            return None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return bam, bai


def publish_cached_bam(
    cache_root: str | Path,
    sample_id: str,
    *,
    source_cram: str | Path,
    source_crai: str | Path,
    reference: str | Path,
    bam_source: str | Path,
    bai_source: str | Path,
) -> tuple[Path, Path]:
    """Hard-link a completed BAM/index and atomically publish its provenance."""
    bam_destination, bai_destination, metadata_path = cache_paths(cache_root, sample_id)
    bam_destination.parent.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in (bam_destination, bai_destination, metadata_path)):
        existing = load_cached_bam(
            cache_root, sample_id, source_cram=source_cram,
            source_crai=source_crai, reference=reference,
        )
        if existing is not None:
            return existing
        raise RuntimeError(f"existing evaluation BAM cache entry is incomplete or mismatched: {bam_destination.parent}")

    bam_source = Path(bam_source).expanduser().resolve(strict=True)
    bai_source = Path(bai_source).expanduser().resolve(strict=True)
    if bam_source.stat().st_size < 1 or bai_source.stat().st_size < 1:
        raise RuntimeError("refusing to cache an empty BAM or BAI")
    temporary_bam = bam_destination.with_name(f"reads.bam.tmp.{os.getpid()}")
    temporary_bai = bai_destination.with_name(f"reads.bam.bai.tmp.{os.getpid()}")
    temporary_metadata = metadata_path.with_name(f"cache.json.tmp.{os.getpid()}")
    created: list[Path] = []
    try:
        os.link(bam_source, temporary_bam)
        created.append(temporary_bam)
        os.link(bai_source, temporary_bai)
        created.append(temporary_bai)
        os.replace(temporary_bam, bam_destination)
        os.replace(temporary_bai, bai_destination)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "sample_id": sample_id,
            "inputs": {
                "source_cram": file_identity(source_cram),
                "source_crai": file_identity(source_crai),
                "reference": file_identity(reference),
            },
            "bam": _payload_identity(bam_destination),
            "bai": _payload_identity(bai_destination),
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "storage": "hardlink",
        }
        temporary_metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_metadata, metadata_path)
    except Exception:
        for path in (temporary_bam, temporary_bai, temporary_metadata, bam_destination, bai_destination):
            path.unlink(missing_ok=True)
        raise
    return bam_destination, bai_destination
