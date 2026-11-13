#!/usr/bin/env python3
"""Validate staged small-150 files and write separate two-client datasets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--private-root", type=Path, required=True)
    args = ap.parse_args()
    plan = read_tsv(args.plan)
    root = args.private_root.expanduser().resolve(strict=True)
    input_root = root / "inputs"
    example_root = root / "examples"
    audit = input_root / "preparation_audit"

    counts: Counter[tuple[str, str]] = Counter()
    sample_counts: dict[tuple[str, str], dict[str, int]] = {}
    for path in sorted(audit.glob("*.count.tsv")):
        for row in read_tsv(path):
            key = row["client_id"], row["role"]
            counts[key] += int(row["examples"])
            sample_counts[key] = sample_counts.get(key, {})
            sample_counts[key][row["sample"]] = int(row["examples"])

    expected_counts = {
        ("client_AFR", "train"): 74, ("client_AFR", "tune"): 25,
        ("client_MIXED", "train"): 76, ("client_MIXED", "tune"): 25,
    }
    missing = []
    for row in plan:
        client, sample, role, kind = row["client_id"], row["sample"], row["role"], row["source_kind"]
        cram = input_root / client / "crams" / f"{sample}.target.cram"
        crai = input_root / client / "crams" / f"{sample}.target.cram.crai"
        if not cram.is_file() or cram.stat().st_size == 0 or not crai.is_file() or crai.stat().st_size == 0:
            missing.append(f"{sample}: target CRAM/index")
        if kind == "1kg_cram":
            truth = input_root / client / "truth" / f"{sample}.truth.vcf.gz"
            truth_index = input_root / client / "truth" / f"{sample}.truth.vcf.gz.tbi"
            if not truth.is_file() or truth.stat().st_size == 0 or not truth_index.is_file() or truth_index.stat().st_size == 0:
                missing.append(f"{sample}: truth VCF/index")
        elif kind == "giab_bam":
            truth_dir = root / "bootstrap" / "giab_truth" / sample
            stem = f"{sample}_GRCh38_1_22_v4.2.1_benchmark"
            if not (truth_dir / f"{stem}.vcf.gz").is_file() or not (truth_dir / f"{stem}.vcf.gz.tbi").is_file():
                missing.append(f"{sample}: GIAB truth VCF/index")
            if not (truth_dir / f"{stem}.bed").is_file() and not (truth_dir / f"{stem}_noinconsistent.bed").is_file():
                missing.append(f"{sample}: GIAB confident BED")
        if role in {"train", "tune"}:
            shard_dir = example_root / client / role / sample
            shards = list(shard_dir.glob(f"{sample}_{role}.tfrecord-*.gz"))
            if not shards or any(p.stat().st_size == 0 for p in shards):
                missing.append(f"{sample}: {role} TFRecord shards")
            if sample not in sample_counts.get((client, role), {}):
                missing.append(f"{sample}: counted examples record")
    if missing:
        raise SystemExit("preparation is incomplete:\n- " + "\n- ".join(missing[:100]))

    for key, expected_samples in expected_counts.items():
        if len(sample_counts.get(key, {})) != expected_samples:
            raise SystemExit(f"{key[0]} {key[1]} has {len(sample_counts.get(key, {}))} prepared samples; expected {expected_samples}")
        role = "train" if key[1] == "train" else "tune"
        client = key[0]
        dataset_path = root / "clients" / client / f"{role}.dataset_config.pbtxt"
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        tfrecord_glob = example_root / client / role / "*" / f"*_{role}.tfrecord-*.gz"
        dataset_path.write_text(
            f'name: "{client}_{role}"\n'
            f'tfrecord_path: "{tfrecord_glob}"\n'
            f'num_examples: {counts[key]}\n', encoding="utf-8"
        )

    manifest_path = input_root / "small150_preparation_inventory.tsv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample", "role", "superpop", "client_id", "source_kind", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "examples_dir"]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in plan:
            sample, role, client, kind = row["sample"], row["role"], row["client_id"], row["source_kind"]
            truth_dir = (root / "bootstrap" / "giab_truth" / sample) if kind == "giab_bam" else input_root / client / "truth"
            truth_stem = f"{sample}_GRCh38_1_22_v4.2.1_benchmark" if kind == "giab_bam" else f"{sample}.truth"
            writer.writerow({
                "sample": sample, "role": role, "superpop": row["superpop"], "client_id": client,
                "source_kind": kind,
                "cram_path": input_root / client / "crams" / f"{sample}.target.cram",
                "cram_index_path": input_root / client / "crams" / f"{sample}.target.cram.crai",
                "truth_vcf": truth_dir / f"{truth_stem}.vcf.gz",
                "truth_vcf_index": truth_dir / f"{truth_stem}.vcf.gz.tbi",
                "examples_dir": example_root / client / role / sample if role in {"train", "tune"} else "",
            })

    summary = {
        "status": "prepared",
        "source_commit": (root / "SOURCE_COMMIT.txt").read_text().strip() if (root / "SOURCE_COMMIT.txt").exists() else "unknown",
        "allocation": {
            "client_AFR": {"train_samples": 74, "tune_samples": 25, "train_examples": counts[("client_AFR", "train")], "tune_examples": counts[("client_AFR", "tune")]},
            "client_MIXED": {"train_samples": 76, "tune_samples": 25, "train_examples": counts[("client_MIXED", "train")], "tune_examples": counts[("client_MIXED", "tune")]},
            "server_eval": {"test_samples": 57, "onekg_test_samples": 50, "giab_test_samples": 7},
        },
        "parallelism": {"cram_download_tasks": 10, "truth_tasks": 8, "example_gpu_tasks": 4},
        "inventory": str(manifest_path),
    }
    out = root / "preparation_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
