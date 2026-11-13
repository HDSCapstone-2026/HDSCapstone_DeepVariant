#!/usr/bin/env python3
"""Finish a partially staged small-150 run without fetching/generating data.

This resumes only after the cache-only helper has linked existing train/tune
TFRecords and staged test assets. It builds the locked-test manifest, writes
reused-tune provenance, and finalizes private configs and audit records.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

import yaml


CONTIGS = tuple(f"chr{i}" for i in range(1, 23))
SITES = ("AFR", "AMR")
OWNERS = (*SITES, "EAS", "EUR", "SAS", "SERVER_EVAL")
MANIFEST_FIELDS = [
    "sample_id", "individual_id", "family_id", "site_id", "region", "split",
    "data_source_id", "reference_build", "capture_kit", "target_bed",
    "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
    "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
    "truth_vcf_index_sha256", "confident_bed_sha256",
]
ASSIGNMENT_FIELDS = [
    "sample_id", "individual_id", "family_id", "silo_id", "site_id",
    "effective_split", "cohort_role", "cohort_partition", "family_leakage_check",
]


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(stream, delimiter=delimiter)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_table(path: Path, fields: list[str], rows: list[dict[str, str]], delimiter: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_fai(path: Path) -> dict[str, int]:
    return {line.split("\t")[0]: int(line.split("\t")[1]) for line in path.read_text().splitlines()}


def read_bed_by_contig(path: Path) -> dict[str, list[tuple[int, int]]]:
    intervals: dict[str, list[tuple[int, int]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3:
                start, end = int(fields[1]), int(fields[2])
                if start >= 0 and end > start:
                    intervals.setdefault(fields[0], []).append((start, end))
    return intervals


def bed_for_contig(intervals: dict[str, list[tuple[int, int]]], contig: str) -> bytes:
    return "".join(f"{contig}\t{start}\t{end}\n" for start, end in intervals.get(contig, [])).encode()


def intersect_beds(target: dict[str, list[tuple[int, int]]],
                   confident: dict[str, list[tuple[int, int]]], contig: str) -> bytes:
    left = sorted(target.get(contig, []))
    right = sorted(confident.get(contig, []))
    i = j = 0
    clipped = []
    while i < len(left) and j < len(right):
        start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
        if end > start:
            clipped.append(f"{contig}\t{start}\t{end}\n")
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return "".join(clipped).encode()


def save_bed(root: Path, content: bytes) -> Path:
    if not content:
        raise SystemExit("a staged test BED has no intervals on a supported autosome")
    digest = hashlib.sha256(content).hexdigest()
    output = root / "derived_beds" / f"{digest}.bed"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_bytes(content)
    return output


def inspect_tfrecord(path: Path) -> tuple[str, int, int, str]:
    digest = sha256(path)
    count = 0
    with gzip.open(path, "rb") as stream:
        while True:
            length = stream.read(8)
            if not length:
                break
            if len(length) != 8 or len(stream.read(4)) != 4:
                raise SystemExit(f"truncated cached TFRecord: {path}")
            remain = struct.unpack("<Q", length)[0]
            while remain:
                block = stream.read(min(remain, 1024 * 1024))
                if not block:
                    raise SystemExit(f"truncated cached TFRecord payload: {path}")
                remain -= len(block)
            if len(stream.read(4)) != 4:
                raise SystemExit(f"truncated cached TFRecord footer: {path}")
            count += 1
    if count < 1:
        raise SystemExit(f"empty cached TFRecord: {path}")
    return path.name, path.stat().st_size, count, digest


def link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        if os.path.samefile(source, destination):
            return
        raise SystemExit(f"refusing to replace an existing different file: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--private-root", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    repo = args.repo.expanduser().resolve(strict=True)
    private = args.private_root.expanduser().resolve(strict=True)
    dv = repo / "workflows/deepvariant_centralized"
    fed = repo / "workflows/deepvariant_federated"
    inputs = {owner: private / "inputs" / owner for owner in OWNERS}
    for root in inputs.values():
        if not root.is_dir():
            raise SystemExit(f"staged input root is missing: {root}")

    split_rows = read_table(dv / "src/wes/split_small_150.csv")
    split_by_sample = {row["sample"]: row for row in split_rows}
    test_rows = read_table(dv / "src/wes/manifest_small_test_giab.csv")
    test_samples = [row["sample"] for row in test_rows]
    giab = {f"HG{i:03d}" for i in range(1, 8)}
    split_test = {row["sample"] for row in split_rows if row["split"] == "test"}
    if len(test_samples) != 57 or set(test_samples) != split_test | giab:
        raise SystemExit("locked test roster does not match 50 split test IDs plus HG001-HG007")

    # Hash the read data concurrently. Everything is already staged; this
    # performs no network access and creates no examples.
    test_assets = {sample: inputs["SERVER_EVAL"] / "assets" / sample for sample in test_samples}
    hash_paths = []
    for sample, directory in test_assets.items():
        for name in ("reads.cram", "reads.cram.crai"):
            path = directory / name
            if not path.is_file() or path.stat().st_size == 0:
                raise SystemExit(f"staged test read file is missing: {path}")
            hash_paths.append(path)
    read_hash_cache_path = private / "locked_test_read_checksums.json"
    if read_hash_cache_path.is_file():
        hashes = {Path(key): value for key, value in json.loads(read_hash_cache_path.read_text()).items()}
    else:
        hashes: dict[Path, str] = {}
    pending_hash_paths = [path for path in hash_paths if path not in hashes]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(sha256, path): path for path in pending_hash_paths}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            path = futures[future]
            hashes[path] = future.result()
            if i % 10 == 0 or i == len(futures):
                print(f"checksummed locked-test read files: {i}/{len(futures)}", flush=True)
                read_hash_cache_path.write_text(
                    json.dumps({str(key): value for key, value in hashes.items()}, sort_keys=True) + "\n",
                    encoding="utf-8")
    if pending_hash_paths:
        read_hash_cache_path.write_text(
            json.dumps({str(key): value for key, value in hashes.items()}, sort_keys=True) + "\n",
            encoding="utf-8")

    server = inputs["SERVER_EVAL"]
    fai = read_fai(server / "reference/GRCh38_full.fa.fai")
    rows = []
    checksum_cache: dict[Path, str] = {}

    def file_hash(path: Path) -> str:
        path = path.resolve(strict=True)
        if path not in checksum_cache:
            checksum_cache[path] = hashes.get(path) or sha256(path)
        return checksum_cache[path]

    for sample in test_samples:
        source = test_assets[sample]
        truth = source / "truth.vcf.gz"
        truth_index = source / "truth.vcf.gz.tbi"
        targets = source / "source_targets.bed"
        confidence = source / "source_confident.bed"
        for path in (truth, truth_index, targets, confidence):
            if not path.is_file() or path.stat().st_size == 0:
                raise SystemExit(f"staged test truth/interval file is missing: {path}")
        target_by_contig = read_bed_by_contig(targets)
        confidence_by_contig = read_bed_by_contig(confidence)
        sample_row_count = 0
        for contig in CONTIGS:
            end = fai.get(contig)
            if end is None:
                raise SystemExit(f"reference FAI does not include {contig}")
            target_bytes = bed_for_contig(target_by_contig, contig)
            # Some sample capture files contain no targets on particular
            # autosomes. Do not invent intervals there; retain every contig
            # with actual target and confident bases.
            if not target_bytes:
                continue
            target = save_bed(server, target_bytes)
            confident_bytes = intersect_beds(target_by_contig, confidence_by_contig, contig)
            if not confident_bytes:
                continue
            confident = save_bed(server, confident_bytes)
            cram, crai = source / "reads.cram", source / "reads.cram.crai"
            rows.append({
                "sample_id": sample, "individual_id": sample, "family_id": "", "site_id": "SERVER_EVAL",
                "region": f"{contig}:1-{end}", "split": "server_eval_test",
                "data_source_id": "GIAB_NIST_v4.2.1" if sample in giab else "1KGP_phase3_WGS_truth",
                "reference_build": "GRCh38", "capture_kit": "centralized_agilent_WES_default_unverified",
                "target_bed": str(target), "cram_path": str(cram), "cram_index_path": str(crai),
                "truth_vcf": str(truth), "truth_vcf_index": str(truth_index), "confident_bed": str(confident),
                "target_bed_sha256": file_hash(target), "cram_sha256": file_hash(cram),
                "cram_index_sha256": file_hash(crai), "truth_vcf_sha256": file_hash(truth),
                "truth_vcf_index_sha256": file_hash(truth_index), "confident_bed_sha256": file_hash(confident),
            })
            sample_row_count += 1
        if not sample_row_count:
            raise SystemExit(f"no target and confident intervals on autosomes for test sample {sample}")
    test_manifest = server / "manifests/server_eval_test.csv"
    write_table(test_manifest, MANIFEST_FIELDS, rows)
    print(f"wrote locked-test manifest: {len(rows)} rows, {len(test_samples)} samples", flush=True)

    # Validate and describe the existing tune shards, in parallel. The client
    # workflow later rechecks these hashes and record counts before training.
    refs = dv / "refs"
    ckpt = dv / "checkpoints/wes_pretrained"
    example_info_hash = sha256(ckpt / "model.example_info.json")
    for site in SITES:
        root = inputs[site]
        valdir = root / "prepared_validation_examples"
        shards = sorted(valdir.glob("tune*.tfrecord-*-of-*.gz"))
        expected = 25 * 4
        if len(shards) != expected:
            raise SystemExit(f"{site}: expected {expected} cached validation shards, found {len(shards)}")
        inspected = []
        counts_by_name: dict[str, int] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(inspect_tfrecord, shard) for shard in shards]
            for future in concurrent.futures.as_completed(futures):
                name, size, count, digest = future.result()
                inspected.append({"name": name, "size_bytes": size, "sha256": digest})
                counts_by_name[name] = count
                if len(inspected) % 20 == 0 or len(inspected) == len(shards):
                    print(f"{site}: verified cached validation shards {len(inspected)}/{len(shards)}", flush=True)
        inspected.sort(key=lambda item: item["name"])
        num_examples = sum(counts_by_name.values())
        shutil.copy2(ckpt / "model.example_info.json", valdir / "example_info.json")
        (valdir / "tune.dataset_config.pbtxt").write_text(
            f'name: "{site}_tune"\n'
            f'tfrecord_path: "{valdir}/tune*.tfrecord-*-of-*.gz"\n'
            f"num_examples: {num_examples}\n", encoding="utf-8")
        validation_manifest = root / "manifests" / f"{site}_validation.csv"
        provenance = {
            "schema_version": "1", "site_id": site, "reference_build": "GRCh38",
            "validation_manifest_sha256": sha256(validation_manifest),
            "reference_sha256": sha256(refs / "GRCh38_full.fa"),
            "parabricks_reference_sha256": sha256(refs / "GRCh38_pb.fa"),
            "example_info_sha256": example_info_hash, "num_examples": num_examples,
            "shards": inspected, "source": "existing_centralized_small150_tune_examples",
            "examples_generated": False,
        }
        (valdir / "validation_examples_manifest.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Build global and site-redacted audit ledgers from the frozen roster.
    assignments = []
    for row in split_rows:
        sample, superpop, split = row["sample"], row["superpop"], row["split"]
        if split == "test":
            continue
        site = "AFR" if superpop == "AFR" else "AMR"
        assignments.append({
            "sample_id": sample, "individual_id": sample, "family_id": "", "silo_id": f"silo_{site}",
            "site_id": site, "effective_split": "validation" if split == "tune" else split,
            "cohort_role": "validation" if split == "tune" else split,
            "cohort_partition": superpop, "family_leakage_check": "NOT_AUDITED",
        })
    for sample in sorted(giab):
        assignments.append({"sample_id": sample, "individual_id": sample, "family_id": "",
                            "silo_id": "SERVER_EVAL", "site_id": "SERVER_EVAL",
                            "effective_split": "test", "cohort_role": "server_eval_test",
                            "cohort_partition": "GIAB", "family_leakage_check": "NOT_AUDITED"})
    for sample in sorted(split_test):
        assignments.append({"sample_id": sample, "individual_id": sample, "family_id": "",
                            "silo_id": "SERVER_EVAL", "site_id": "SERVER_EVAL",
                            "effective_split": "test", "cohort_role": "server_eval_test",
                            "cohort_partition": split_by_sample[sample]["superpop"],
                            "family_leakage_check": "NOT_AUDITED"})
    if len(assignments) != 257 or len({row["sample_id"] for row in assignments}) != 257:
        raise SystemExit(f"expected exactly 257 unique assignment records, found {len(assignments)}")
    diagnostics = {"status": "NOT_AUDITED", "relatedness_violation_count": None,
                   "family_audit_policy": "waived_unverified"}
    global_audit = server / "audits/small150"
    write_table(global_audit / "cohort_assignments.tsv", ASSIGNMENT_FIELDS, assignments, "\t")
    write_table(global_audit / "relatedness_audit.tsv", ["status", "sample_id_1", "sample_id_2"], [], "\t")
    (global_audit / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    for site in SITES:
        local_audit = inputs[site] / "audits/small150"
        local = [row for row in assignments if row["site_id"] == site]
        write_table(local_audit / "cohort_assignments.site_local.tsv", ASSIGNMENT_FIELDS, local, "\t")
        write_table(local_audit / "relatedness_audit.site_local.tsv", ["status", "sample_id_1", "sample_id_2"], [], "\t")
        (local_audit / "cohort_diagnostics.site_local.json").write_text(json.dumps(diagnostics, indent=2) + "\n")

    experiment = private / "experiments/wes_deepvariant_fedprox_small150_v1"
    template = yaml.safe_load((fed / "config/federation.small150.yaml").read_text(encoding="utf-8"))
    config_path = server / "config/federation.small150.yaml"
    template["evaluation"]["validation_manifest"] = str(inputs["AFR"] / "manifests/AFR_validation.csv")
    template["evaluation"]["test_manifest"] = str(test_manifest)
    template["storage"]["experiment_root"] = str(experiment)
    template["storage"]["scratch_root"] = str(private / "scratch")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    config_path.chmod(0o600)

    roots_path = private / "runtime/storage_input_roots.json"
    runtime = private / "runtime"
    site_config_dir = private / "site-configs"
    for site in SITES:
        root = inputs[site]
        site_ckpt = root / "checkpoints/wes_pretrained"
        cfg = {
            "site_id": site, "federation_config": str(config_path),
            "workflow_entrypoint": str(fed / "dv_federated_pipeline.nf"),
            "nextflow_profile": "local", "nextflow_threads": 2,
            "allow_unisolated_brev_e2e": True,
            "input_allowlist_root": str(root), "runtime_allowlist_root": str(Path.home()),
            "storage_input_roots_file": str(roots_path), "experiment_root": str(experiment),
            "output_allowlist_root": str(experiment / "sites" / site),
            "shared_checkpoint_root": str(private / "shared-global-models" / site),
            "train_manifest": str(root / "manifests" / f"{site}_train.csv"),
            "validation_manifest": str(root / "manifests" / f"{site}_validation.csv"),
            "skip_tfrecord_shuffle": True,
            "reuse_train_examples_dir": str(root / "prepared_train_examples"),
            "reuse_validation_examples_dir": str(root / "prepared_validation_examples"),
            "reference": str(root / "reference/GRCh38_full.fa"),
            "parabricks_reference": str(root / "reference/GRCh38_pb.fa"),
            "reference_fai": str(root / "reference/GRCh38_full.fa.fai"),
            "example_info": str(site_ckpt / "model.example_info.json"),
            "dv_config": str(site_ckpt / "dv_config.py"),
            "base_checkpoint_index": str(site_ckpt / "deepvariant.wes.ckpt.index"),
            "base_checkpoint_data": str(site_ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
            "checkpoint_schema": str(site_ckpt / "federated_schema.json"),
            "silo_assignments": str(root / "audits/small150/cohort_assignments.site_local.tsv"),
            "relatedness_audit": str(root / "audits/small150/relatedness_audit.site_local.tsv"),
            "silo_diagnostics": str(root / "audits/small150/cohort_diagnostics.site_local.json"),
            "runtime": {
                "make_examples_image": str(dv / "containers/pb_train_4.3.2-1.sif"),
                "training_image": str(dv / "containers/deepvariant_latest-gpu.sif"),
                "samtools_executable": str(runtime / "bin/samtools-wrapper"),
                "singularity_executable": str(runtime / "bin/apptainer-wrapper"),
                "shuffle_python": str(runtime / "bin/shuffle-disabled-python"),
                "shuffle_script": str(runtime / "deepvariant/r1.10/shuffle_tfrecords_beam.py"),
            },
        }
        site_config_dir.mkdir(parents=True, exist_ok=True)
        site_path = site_config_dir / f"{site}.yaml"
        site_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        site_path.chmod(0o600)

    summary = {
        "status": "reused_cached_inputs", "data_downloaded": False, "examples_generated": False,
        "cohort_counts": {"train": 150, "validation": 50, "test_1kgp": 50, "test_giab": 7},
        "site_counts": {"AFR_train": 74, "AFR_validation": 25, "AMR_train": 76, "AMR_validation": 25},
        "train_example_shards_reused": 600, "validation_example_shards_reused": 200,
        "manifests": {"AFR_train": str(inputs["AFR"] / "manifests/AFR_train.csv"),
                      "AFR_validation": str(inputs["AFR"] / "manifests/AFR_validation.csv"),
                      "AMR_train": str(inputs["AMR"] / "manifests/AMR_train.csv"),
                      "AMR_validation": str(inputs["AMR"] / "manifests/AMR_validation.csv"),
                      "SERVER_EVAL_test": str(test_manifest)},
        "private_root": str(private), "federation_config": str(config_path),
        "site_config_dir": str(site_config_dir), "runtime_root": str(Path.home()),
    }
    summary_path = private / "small150_reuse_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
