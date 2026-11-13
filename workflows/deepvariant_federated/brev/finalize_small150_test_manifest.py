#!/usr/bin/env python3
"""Build the locked small-150 test manifest from cached, staged files only.

Uses the same shared Agilent capture BED and 1KGP WES truth intervals as the
centralized WES workflow. It does not download reads or generate examples.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path


CONTIGS = tuple(f"chr{i}" for i in range(1, 23))
FIELDS = [
    "sample_id", "individual_id", "family_id", "site_id", "region", "split",
    "data_source_id", "reference_build", "capture_kit", "target_bed",
    "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
    "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
    "truth_vcf_index_sha256", "confident_bed_sha256",
]


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_bed(path: Path) -> dict[str, list[tuple[int, int]]]:
    result: dict[str, list[tuple[int, int]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            chrom, start_text, end_text = fields[:3]
            if chrom not in CONTIGS:
                continue
            start, end = int(start_text), int(end_text)
            if start >= 0 and end > start:
                result.setdefault(chrom, []).append((start, end))
    return result


def merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def intersect(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> list[tuple[int, int]]:
    a, b = merge(left), merge(right)
    i = j = 0
    output = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            output.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return merge(output)


def bed_bytes(chrom: str, intervals: list[tuple[int, int]]) -> bytes:
    return "".join(f"{chrom}\t{start}\t{end}\n" for start, end in merge(intervals)).encode()


def write_shared_bed(root: Path, content: bytes) -> tuple[Path, str]:
    checksum = digest(content)
    path = root / "derived_beds" / f"{checksum}.bed"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and sha256(path) != checksum:
        raise SystemExit(f"existing derived BED has wrong contents: {path}")
    if not path.exists():
        path.write_bytes(content)
    return path, checksum


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve(strict=True)
    private = args.private_root.expanduser().resolve(strict=True)
    dv = repo / "workflows/deepvariant_centralized"
    server = private / "inputs/SERVER_EVAL"
    assets = server / "assets"
    split_path = dv / "src/wes/split_small_150.csv"
    giab_path = dv / "src/wes/manifest_small_test_giab.csv"
    split_rows = list(csv.DictReader(split_path.open(newline="", encoding="utf-8-sig")))
    test_1kgp = {row["sample"] for row in split_rows if row["split"] == "test"}
    all_giab = {f"HG{i:03d}" for i in range(1, 8)}
    listed_samples = {row["sample"] for row in csv.DictReader(giab_path.open(newline="", encoding="utf-8-sig"))}
    giab_samples = listed_samples & all_giab
    if giab_samples != all_giab or len(test_1kgp) != 50 or listed_samples != test_1kgp | all_giab:
        raise SystemExit("small-150 source manifests must contain the frozen 50 + 7 test roster")
    samples = sorted(test_1kgp | all_giab)

    server.mkdir(parents=True, exist_ok=True)
    reference_dir = server / "reference/centralized_wes_targets"
    reference_dir.mkdir(parents=True, exist_ok=True)
    target_source = dv / "training_config/agilent.targets.grch38.bed"
    kg_truth_source = dv / "training_config/1kg_exome_targets.grch38.bed"
    if not target_source.is_file() or not kg_truth_source.is_file():
        raise SystemExit("centralized Agilent or 1KGP exome target BED is missing")
    # Keep immutable source files inside the server input allowlist.
    target_copy = reference_dir / target_source.name
    kg_truth_copy = reference_dir / kg_truth_source.name
    for source, destination in ((target_source, target_copy), (kg_truth_source, kg_truth_copy)):
        if not destination.exists():
            destination.write_bytes(source.read_bytes())
        if sha256(destination) != sha256(source):
            raise SystemExit(f"centralized target source copy checksum mismatch: {destination}")

    targets = read_bed(target_copy)
    kg_truth = read_bed(kg_truth_copy)
    fai = server / "reference/GRCh38_full.fa.fai"
    lengths = {line.split("\t")[0]: int(line.split("\t")[1]) for line in fai.read_text().splitlines()}
    if set(CONTIGS) - set(lengths):
        raise SystemExit("reference FAI does not contain all autosomes 1-22")

    target_beds: dict[str, tuple[Path, str]] = {}
    for contig in CONTIGS:
        content = bed_bytes(contig, targets.get(contig, []))
        if not content:
            raise SystemExit(f"centralized Agilent BED has no intervals on {contig}")
        target_beds[contig] = write_shared_bed(server, content)

    read_hash_cache_path = private / "locked_test_read_checksums.json"
    if not read_hash_cache_path.is_file():
        raise SystemExit("cached test CRAM checksums are missing; refusing to rehash silently")
    read_hashes = json.loads(read_hash_cache_path.read_text(encoding="utf-8"))

    # Hash the staged truth VCFs/indexes concurrently. Reads are already
    # checksummed by the cache-only finalizer above.
    truth_paths = []
    for sample in samples:
        directory = assets / sample
        for name in ("truth.vcf.gz", "truth.vcf.gz.tbi"):
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise SystemExit(f"staged truth file is missing: {path}")
            truth_paths.append(path.resolve(strict=True))
    truth_hashes: dict[Path, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(sha256, path): path for path in truth_paths}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            truth_hashes[futures[future]] = future.result()
            if i % 10 == 0 or i == len(futures):
                print(f"checksummed staged test truth files: {i}/{len(futures)}", flush=True)

    rows = []
    for sample in samples:
        sample_dir = assets / sample
        giab = sample in all_giab
        confidence = read_bed(sample_dir / "source_confident.bed") if giab else kg_truth
        cram = (sample_dir / "reads.cram").resolve(strict=True)
        crai = (sample_dir / "reads.cram.crai").resolve(strict=True)
        if str(cram) not in read_hashes or str(crai) not in read_hashes:
            raise SystemExit(f"cached CRAM checksum is missing for {sample}")
        truth, truth_index = (sample_dir / "truth.vcf.gz").resolve(strict=True), (sample_dir / "truth.vcf.gz.tbi").resolve(strict=True)
        sample_rows = 0
        for contig in CONTIGS:
            target_path, target_hash = target_beds[contig]
            confident_content = bed_bytes(contig, intersect(targets.get(contig, []), confidence.get(contig, [])))
            if not confident_content:
                continue
            confident_path, confident_hash = write_shared_bed(server, confident_content)
            rows.append({
                "sample_id": sample, "individual_id": sample, "family_id": "", "site_id": "SERVER_EVAL",
                "region": f"{contig}:1-{lengths[contig]}", "split": "server_eval_test",
                "data_source_id": "GIAB_NIST_v4.2.1" if giab else "1KGP_phase3_WGS_truth",
                "reference_build": "GRCh38", "capture_kit": "centralized_agilent_wes_default_unverified",
                "target_bed": str(target_path), "cram_path": str(cram), "cram_index_path": str(crai),
                "truth_vcf": str(truth), "truth_vcf_index": str(truth_index), "confident_bed": str(confident_path),
                "target_bed_sha256": target_hash, "cram_sha256": read_hashes[str(cram)],
                "cram_index_sha256": read_hashes[str(crai)], "truth_vcf_sha256": truth_hashes[truth],
                "truth_vcf_index_sha256": truth_hashes[truth_index], "confident_bed_sha256": confident_hash,
            })
            sample_rows += 1
        if not sample_rows:
            raise SystemExit(f"no target/confident intervals for locked test sample {sample}")

    output = server / "manifests/server_eval_test.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "ready", "source": "centralized_wes_profile_targets_and_labels",
        "downloads_performed": False, "examples_generated": False,
        "test_sample_count": len(samples), "one_kgp_count": len(test_1kgp), "giab_count": len(all_giab),
        "test_manifest_rows": len(rows), "test_manifest": str(output),
        "centralized_capture_bed_sha256": sha256(target_copy),
        "centralized_1kgp_truth_bed_sha256": sha256(kg_truth_copy),
    }
    summary = private / "small150_test_manifest_summary.json"
    summary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
