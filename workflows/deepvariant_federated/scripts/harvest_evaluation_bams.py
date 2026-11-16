#!/usr/bin/env python3
"""Retain validated server-evaluation BAMs while an evaluation is running.

The current inference controller deletes each per-sample BAM after calling.
This host-side watcher hard-links completed BAM/index pairs into the server-only
artifact cache before cleanup. It can also seed exact-input BAMs left by the
centralized Nextflow run when their CRAM and reference identities match.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from evaluation_bam_cache import (
    cache_paths,
    file_identity,
    load_cached_bam,
    publish_cached_bam,
    sample_component,
)


def read_sample_inputs(path: Path, split: str) -> dict[str, dict[str, Path]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    grouped: dict[str, dict[str, Path]] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, delimiter=delimiter):
            if row.get("split", "").strip() != split:
                continue
            sample = row.get("sample_id", "").strip()
            sample_component(sample)
            values = {
                "source_cram": Path(row["cram_path"]).expanduser().resolve(strict=True),
                "source_crai": Path(row["cram_index_path"]).expanduser().resolve(strict=True),
            }
            previous = grouped.setdefault(sample, values)
            if previous != values:
                raise ValueError(f"input CRAM paths change across rows for {sample}")
    if not grouped:
        raise ValueError(f"evaluation manifest contains no rows for split {split}")
    return grouped


def same_storage_file(left: str | Path, right: str | Path) -> bool:
    a, b = file_identity(left), file_identity(right)
    fields = ("device", "inode", "size", "mtime_ns")
    return all(a[field] == b[field] for field in fields)


def run_samtools(samtools: str, args: list[str], log_path: Path) -> None:
    result = subprocess.run([samtools, *args], capture_output=True, text=True, check=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"$ {samtools} {' '.join(args)}\n{result.stdout}{result.stderr}", encoding="utf-8"
    )
    if result.returncode:
        raise RuntimeError(f"samtools command failed ({result.returncode}); see {log_path}")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_central_cache(
    central_root: Path,
    cache_root: Path,
    samples: dict[str, dict[str, Path]],
    reference: Path,
    samtools: str,
    log_root: Path,
) -> list[str]:
    seeded: list[str] = []
    staging = cache_root / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    for bam_source in sorted(central_root.rglob("reads.bam")):
        task_root = bam_source.parent
        cram_candidates = list(task_root.glob("*.target.cram"))
        if len(cram_candidates) != 1:
            continue
        sample_id = cram_candidates[0].name.removesuffix(".target.cram")
        if sample_id not in samples:
            continue
        input_pair = samples[sample_id]
        if not same_storage_file(cram_candidates[0], input_pair["source_cram"]):
            continue
        central_reference = task_root / "GRCh38_full.fa"
        if not central_reference.is_file() or not same_storage_file(central_reference, reference):
            continue
        if load_cached_bam(
            cache_root, sample_id, source_cram=input_pair["source_cram"],
            source_crai=input_pair["source_crai"], reference=reference,
        ) is not None:
            continue

        cached_bam, cached_bai, metadata_path = cache_paths(cache_root, sample_id)
        if any(path.exists() for path in (cached_bam, cached_bai, metadata_path)):
            raise RuntimeError(f"incomplete or conflicting cache entry for {sample_id}: {cached_bam.parent}")
        temporary_bam = staging / f"{sample_id}.reads.bam"
        temporary_bai = Path(str(temporary_bam) + ".bai")
        temporary_bam.unlink(missing_ok=True)
        temporary_bai.unlink(missing_ok=True)
        os.link(bam_source, temporary_bam)
        central_bai = Path(str(bam_source) + ".bai")
        if central_bai.is_file() and central_bai.stat().st_size:
            os.link(central_bai, temporary_bai)
        try:
            run_samtools(samtools, ["quickcheck", "-v", str(temporary_bam)],
                         log_root / f"{sample_id}.central.quickcheck.log")
            if not temporary_bai.is_file():
                run_samtools(samtools, ["index", str(temporary_bam)],
                             log_root / f"{sample_id}.central.index.log")
            run_samtools(samtools, ["idxstats", str(temporary_bam)],
                         log_root / f"{sample_id}.central.idxstats.log")
            publish_cached_bam(
                cache_root, sample_id,
                source_cram=input_pair["source_cram"], source_crai=input_pair["source_crai"],
                reference=reference, bam_source=temporary_bam, bai_source=temporary_bai,
            )
            seeded.append(sample_id)
        finally:
            temporary_bam.unlink(missing_ok=True)
            temporary_bai.unlink(missing_ok=True)
    return seeded


def pid_alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2]
    except OSError:
        return False
    return state != "Z"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-config", required=True, type=Path)
    parser.add_argument("--calls-root", required=True, type=Path)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--status-path", required=True, type=Path)
    parser.add_argument("--log-root", required=True, type=Path)
    parser.add_argument("--central-work-root", type=Path)
    parser.add_argument("--evaluator-pid", type=int)
    parser.add_argument("--split", default="server_eval_test")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    args = parser.parse_args()
    cfg = json.loads(args.runtime_config.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    manifest = Path(cfg["benchmark_manifest"]).expanduser().resolve(strict=True)
    reference = Path(cfg["reference"]).expanduser().resolve(strict=True)
    samtools = str(Path(cfg["samtools"]).expanduser().resolve(strict=True))
    cache_root = args.cache_root.expanduser().resolve(strict=False)
    calls_root = args.calls_root.expanduser().resolve(strict=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    args.log_root.mkdir(parents=True, exist_ok=True)
    samples = read_sample_inputs(manifest, args.split)

    seeded: list[str] = []
    if args.central_work_root:
        seeded = seed_central_cache(
            args.central_work_root.expanduser().resolve(strict=True), cache_root,
            samples, reference, samtools, args.log_root,
        )

    stable: dict[str, tuple[tuple[int, int, int, int], int]] = {}
    errors: dict[str, str] = {}
    while True:
        cached_samples: set[str] = set()
        for sample_id, input_pair in samples.items():
            if load_cached_bam(
                cache_root, sample_id, source_cram=input_pair["source_cram"],
                source_crai=input_pair["source_crai"], reference=reference,
            ) is not None:
                cached_samples.add(sample_id)
                continue
            bam = calls_root / sample_id / "EXOME" / "reads.bam"
            bai = Path(str(bam) + ".bai")
            if not (bam.is_file() and bai.is_file() and bam.stat().st_size and bai.stat().st_size):
                continue
            bam_stat, bai_stat = bam.stat(), bai.stat()
            signature = (bam_stat.st_size, bam_stat.st_mtime_ns, bai_stat.st_size, bai_stat.st_mtime_ns)
            previous_signature, unchanged_polls = stable.get(sample_id, (signature, 0))
            unchanged_polls = unchanged_polls + 1 if previous_signature == signature else 0
            stable[sample_id] = (signature, unchanged_polls)
            if unchanged_polls < 2:
                continue
            try:
                run_samtools(samtools, ["quickcheck", "-v", str(bam)],
                             args.log_root / f"{sample_id}.quickcheck.log")
                run_samtools(samtools, ["idxstats", str(bam)],
                             args.log_root / f"{sample_id}.idxstats.log")
                publish_cached_bam(
                    cache_root, sample_id,
                    source_cram=input_pair["source_cram"], source_crai=input_pair["source_crai"],
                    reference=reference, bam_source=bam, bai_source=bai,
                )
                cached_samples.add(sample_id)
                errors.pop(sample_id, None)
                print(f"cached {sample_id}: {bam.stat().st_size} bytes", flush=True)
            except Exception as exc:
                errors[sample_id] = str(exc)
                print(f"cache attempt failed for {sample_id}: {exc}", flush=True)

        status = {
            "status": "running", "expected_samples": len(samples),
            "cached_samples": sorted(cached_samples), "cached_count": len(cached_samples),
            "seeded_from_central_work": sorted(seeded), "errors": errors,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        if len(cached_samples) == len(samples):
            status["status"] = "complete"
            atomic_json(args.status_path, status)
            print(json.dumps(status, sort_keys=True), flush=True)
            return 0
        if args.evaluator_pid and not pid_alive(args.evaluator_pid):
            status["status"] = "partial_evaluator_exited"
            status["missing_samples"] = sorted(set(samples) - cached_samples)
            atomic_json(args.status_path, status)
            print(json.dumps(status, sort_keys=True), flush=True)
            return 0
        atomic_json(args.status_path, status)
        time.sleep(max(0.5, args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
