#!/usr/bin/env python3
"""Rebuild stage-35 inventories from already staged Brev inputs.

This recovery path is for a staging run that completed file staging but failed
while writing inventory metadata. It does not download, filter, or alter sample
inputs. It re-derives the expected 5 Mb windows, verifies every staged BED,
checks CRAM/VCF sample IDs with the pinned runtime tools, and writes fresh
owner-specific inventory tables plus a recovery audit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def digest(path: Path, cache: dict[Path, str]) -> str:
    path = path.resolve(strict=True)
    if path not in cache:
        value = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(block)
        cache[path] = value.hexdigest()
    return cache[path]


def table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"TSV has no header: {path}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def bed_text(contig: str, intervals: list[tuple[int, int]]) -> str:
    return "".join(f"{contig}\t{start}\t{end}\n" for start, end in intervals)


def run_capture(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE).stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--capture-metadata", type=Path, required=True)
    parser.add_argument("--storage-input-roots", type=Path, required=True)
    parser.add_argument("--reference-fai", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--singularity", type=Path, required=True)
    parser.add_argument("--samtools-image", type=Path, required=True)
    parser.add_argument("--bcftools-image", type=Path, required=True)
    parser.add_argument("--container-bind", action="append", default=[])
    parser.add_argument("--window-size", type=int, default=5_000_000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    fed_scripts = repo_root / "workflows/deepvariant_federated/scripts"
    sys.path.insert(0, str(fed_scripts))
    import stage_stage35_wes_inputs as stage

    # Use the repository's canonical interval and config parsers so the
    # recovered inventory follows exactly the original staging rules.
    sys.path.insert(0, str(repo_root / "workflows/deepvariant_federated/flower_app/src"))
    from federated_variant_calling.deepvariant_federated.config import load_federated_config

    config_path = args.config.expanduser().resolve(strict=True)
    config = load_federated_config(config_path)
    if config["cohort"]["roster_size"] != 35 or config["cohort"]["role_counts"] != {
        "train": 25, "validation": 5, "server_eval_test": 5
    }:
        raise ValueError("recovery requires the stage-35 25/5/5 cohort config")

    assignments_path = args.assignments.expanduser().resolve(strict=True)
    metadata_path = args.capture_metadata.expanduser().resolve(strict=True)
    roots_path = args.storage_input_roots.expanduser().resolve(strict=True)
    fai_path = args.reference_fai.expanduser().resolve(strict=True)
    assignments = table(assignments_path)
    metadata_rows = table(metadata_path)
    by_sample = {row["sample_id"]: row for row in assignments}
    metadata = {row["sample_id"]: row for row in metadata_rows}
    if len(by_sample) != 35 or len(assignments) != 35 or set(metadata) != set(by_sample):
        raise ValueError("assignments and capture metadata must contain the same 35 unique samples")
    role_counts = {role: sum(row["cohort_role"] == role for row in assignments)
                   for role in ("train", "validation", "server_eval_test")}
    if role_counts != config["cohort"]["role_counts"]:
        raise ValueError(f"assignment role counts do not match config: {role_counts}")
    for site in stage.SITES:
        counts = {role: sum(row["site_id"] == site and row["cohort_role"] == role for row in assignments)
                  for role in ("train", "validation")}
        if counts != {"train": 5, "validation": 1}:
            raise ValueError(f"{site} must have five train and one validation sample, got {counts}")
    if any(row["family_leakage_check"] != "NOT_AUDITED" for row in assignments):
        raise ValueError("recovery expects the explicitly unaudited Brev assignment set")

    roots = stage.parse_roots(roots_path)
    supported = set(config["cohort"]["supported_contigs"])
    lengths = stage.read_fai(fai_path)
    missing = supported - set(lengths)
    if missing:
        raise ValueError(f"reference FAI is missing supported contigs: {sorted(missing)}")

    bind_args: list[str] = []
    for bind in args.container_bind:
        bind_args.extend(["--bind", bind])
    prefix = [str(args.singularity.expanduser().resolve(strict=True)), "exec", *bind_args]
    samtools_image = str(args.samtools_image.expanduser().resolve(strict=True))
    bcftools_image = str(args.bcftools_image.expanduser().resolve(strict=True))
    output_dir = args.output_dir.expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"choose a new inventory output directory: {output_dir}")
    output_dir.mkdir(parents=True, mode=0o700)
    site_dir = output_dir / "site_inventory_dir"
    site_dir.mkdir(mode=0o700)

    owners_for_sample: dict[str, list[str]] = {}
    expected_by_owner = {owner: set() for owner in roots}
    for sample, assignment in by_sample.items():
        if assignment["cohort_role"] in {"train", "validation"}:
            owners = [assignment["site_id"]]
        elif assignment["cohort_role"] == "server_eval_test":
            owners = ["SERVER_EVAL"]
        else:
            raise ValueError(f"unsupported cohort role for {sample}: {assignment['cohort_role']}")
        owners_for_sample[sample] = owners
        for owner in owners:
            expected_by_owner[owner].add(sample)

    cache: dict[Path, str] = {}
    rows_by_owner = {owner: [] for owner in roots}
    sample_audit = []
    commands_checked = 0
    for sample in sorted(by_sample):
        assignment = by_sample[sample]
        meta = metadata[sample]
        if meta.get("reference_build") != config["data"]["reference_build"]:
            raise ValueError(f"{sample}: reference build differs from configured build")
        target_source = Path(meta["target_bed"]).expanduser().resolve(strict=True)
        callable_source = Path(meta["callable_bed"]).expanduser().resolve(strict=True)
        target = stage.read_bed(target_source, supported, lengths)
        callable_regions = stage.read_bed(callable_source, supported, lengths)
        eligible = stage.intersect_beds(target, callable_regions)
        windows = stage.window_rows(target, eligible, lengths, args.window_size)
        if not windows:
            raise ValueError(f"{sample}: no target/callable execution windows")
        owners = owners_for_sample[sample]
        sample_window_count = len(windows)
        sample_hashes = {}

        for owner in owners:
            root = roots[owner]
            target_copy = root / "targets" / f"{sample}.capture.bed"
            cram = root / "reads" / f"{sample}.target.cram"
            cram_index = Path(f"{cram}.crai")
            truth = root / "labels" / f"{sample}.1kgp_phase3.vcf.gz"
            truth_index = Path(f"{truth}.tbi")
            for file_path, label in ((target_copy, "capture target"), (cram, "filtered CRAM"),
                                     (cram_index, "CRAM index"), (truth, "sample label VCF"),
                                     (truth_index, "label VCF index")):
                if not file_path.is_file() or file_path.stat().st_size == 0:
                    raise ValueError(f"{owner}/{sample}: missing or empty {label}: {file_path}")
            if digest(target_copy, cache) != digest(target_source, cache):
                raise ValueError(f"{owner}/{sample}: staged capture target differs from metadata source")

            intervals_dir = root / "targets/intervals" / sample
            confident_dir = root / "targets/confident" / sample
            expected_target_names, expected_confident_names = set(), set()
            for region, start, end, target_parts, confidence_parts in windows:
                contig = region.split(":", 1)[0]
                token = f"{contig}_{start:09d}_{end:09d}"
                target_bed = intervals_dir / f"{token}.target.bed"
                confident_bed = confident_dir / f"{token}.bed"
                expected_target_names.add(target_bed.name)
                expected_confident_names.add(confident_bed.name)
                if not target_bed.is_file() or not confident_bed.is_file():
                    raise ValueError(f"{owner}/{sample}: a staged interval file is missing for {region}")
                if target_bed.read_text(encoding="utf-8") != bed_text(contig, target_parts):
                    raise ValueError(f"{owner}/{sample}: target interval content mismatch for {region}")
                if confident_bed.read_text(encoding="utf-8") != bed_text(contig, confidence_parts):
                    raise ValueError(f"{owner}/{sample}: confident interval content mismatch for {region}")
                row = {
                    "sample_id": sample,
                    "region": region,
                    "data_source_id": meta["data_source_id"],
                    "reference_build": meta["reference_build"],
                    "capture_kit": meta["capture_kit"],
                    "target_bed": str(target_bed.resolve(strict=True)),
                    "cram_path": str(cram.resolve(strict=True)),
                    "cram_index_path": str(cram_index.resolve(strict=True)),
                    "truth_vcf": str(truth.resolve(strict=True)),
                    "truth_vcf_index": str(truth_index.resolve(strict=True)),
                    "confident_bed": str(confident_bed.resolve(strict=True)),
                    "target_bed_sha256": digest(target_bed, cache),
                    "cram_sha256": digest(cram, cache),
                    "cram_index_sha256": digest(cram_index, cache),
                    "truth_vcf_sha256": digest(truth, cache),
                    "truth_vcf_index_sha256": digest(truth_index, cache),
                    "confident_bed_sha256": digest(confident_bed, cache),
                }
                rows_by_owner[owner].append(row)
            observed_targets = {path.name for path in intervals_dir.glob("*.target.bed")}
            observed_confident = {path.name for path in confident_dir.glob("*.bed")}
            if observed_targets != expected_target_names or observed_confident != expected_confident_names:
                raise ValueError(f"{owner}/{sample}: staged interval file set differs from expected windows")

            # Recheck sample IDs in the already-staged artifacts instead of
            # assuming the failed run's validation output survived.
            header = run_capture(prefix + [samtools_image, "samtools", "view", "-H", str(cram)])
            read_group_samples = set(re.findall(r"(?:^|\t)SM:([^\t\n]+)", header, flags=re.MULTILINE))
            if sample not in read_group_samples:
                raise ValueError(f"{owner}/{sample}: CRAM read groups identify {sorted(read_group_samples)}")
            run_capture(prefix + [samtools_image, "samtools", "quickcheck", str(cram)])
            label_samples = set(run_capture(prefix + [bcftools_image, "bcftools", "query", "-l", str(truth)]).splitlines())
            if label_samples != {sample}:
                raise ValueError(f"{owner}/{sample}: staged label VCF sample IDs are {sorted(label_samples)}")
            variant_count = run_capture(prefix + [bcftools_image, "bcftools", "index", "-n", str(truth)]).strip()
            if not variant_count.isdigit() or int(variant_count) < 1:
                raise ValueError(f"{owner}/{sample}: staged label VCF contains no indexed variants")
            commands_checked += 4
            sample_hashes = {
                "staged_cram_sha256": digest(cram, cache),
                "staged_truth_vcf_sha256": digest(truth, cache),
            }

        sample_audit.append({
            "sample_id": sample,
            "role": assignment["cohort_role"],
            "site_id": assignment["site_id"],
            "owners": owners,
            "window_count": sample_window_count,
            "capture_kit": meta["capture_kit"],
            "metadata_basis": meta["metadata_basis"],
            "data_source_id": meta["data_source_id"],
            **sample_hashes,
        })

    paths = {"SERVER_EVAL": output_dir / "test_inventory.tsv",
             **{site: site_dir / f"{site}.tsv" for site in stage.SITES}}
    for owner, destination in paths.items():
        if {row["sample_id"] for row in rows_by_owner[owner]} != expected_by_owner[owner]:
            raise ValueError(f"{owner}: recovered sample roster differs from assignment roster")
        with destination.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=stage.INVENTORY_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(sorted(rows_by_owner[owner], key=lambda row: (row["sample_id"], row["region"])))
        destination.chmod(0o600)

    test_samples = expected_by_owner["SERVER_EVAL"]
    client_samples = set().union(*(expected_by_owner[site] for site in stage.SITES))
    if client_samples & test_samples:
        raise ValueError(f"locked-test samples overlap client samples: {sorted(client_samples & test_samples)}")
    audit = {
        "protocol": "stage35_wes_inventory_recovery_v1",
        "recovery_source": "existing staged files from a run that failed in inventory CSV serialization",
        "original_failure": "inventory checksum column names did not match the manifest builder schema",
        "staging_repeated": False,
        "config_sha256": digest(config_path, cache),
        "assignments_sha256": digest(assignments_path, cache),
        "capture_metadata_sha256": digest(metadata_path, cache),
        "storage_roots_map_sha256": digest(roots_path, cache),
        "reference_fai_sha256": digest(fai_path, cache),
        "window_size_bp": args.window_size,
        "role_counts": role_counts,
        "supported_contigs": sorted(supported, key=lambda item: int(item.removeprefix("chr"))),
        "sample_staging": sample_audit,
        "metadata_basis": sorted({row["metadata_basis"] for row in metadata_rows}),
        "sample_identity_status": "CRAM read-group and WGS label VCF sample IDs rechecked on staged files; biological identity not independently verified",
        "owner_sample_ids": {owner: sorted(samples) for owner, samples in expected_by_owner.items()},
        "locked_test_absent_from_all_client_inventories": True,
        "staged_bed_windows_verified": sum(len(rows) for rows in rows_by_owner.values()),
        "staged_container_checks": commands_checked,
        "training_or_evaluation_executed": False,
        "filesystem_acl_verified": False,
    }
    audit_path = output_dir / "staging_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    audit_path.chmod(0o600)
    print(json.dumps({"status": "inventory_rebuilt", "output_dir": str(output_dir),
                      "sample_count": len(sample_audit),
                      "client_samples": len(client_samples), "test_samples": len(test_samples),
                      "inventory_rows": sum(len(rows) for rows in rows_by_owner.values()),
                      "staged_bed_windows_verified": audit["staged_bed_windows_verified"],
                      "staged_container_checks": commands_checked,
                      "locked_test_absent_from_clients": True}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
