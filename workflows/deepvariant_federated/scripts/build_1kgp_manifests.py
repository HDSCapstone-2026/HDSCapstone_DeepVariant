#!/usr/bin/env python3
"""Materialize role-specific manifests from audited assignments and staged files.

The input inventory has one row per sample/region after target, callable, and
chr1-19 intersections have been prepared. This script never receives a model
test manifest as a training input; it writes each role to a separate file.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re


INVENTORY_COLUMNS = {
    "sample_id", "region", "data_source_id", "reference_build", "capture_kit",
    "target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
}
OUTPUT_FIELDS = [
    "sample_id", "individual_id", "family_id", "site_id", "region", "split", "data_source_id",
    "reference_build", "capture_kit", "target_bed", "cram_path", "cram_index_path",
    "truth_vcf", "truth_vcf_index", "confident_bed",
]
REGION = re.compile(r"^(?:chr)?(\d+):(\d+)-(\d+)$")


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"table has no header: {path}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path,
                        help="staged sample-region file inventory; WES target/callable intersections")
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    assignments = read_table(args.assignments)
    required_assignments = {"sample_id", "individual_id", "family_id", "site_id", "cohort_partition",
                            "cohort_role", "effective_split", "family_leakage_check"}
    if not assignments or required_assignments - set(assignments[0]):
        raise ValueError(f"assignment table requires columns: {sorted(required_assignments)}")
    by_sample = {row["sample_id"]: row for row in assignments}
    if len(by_sample) != len(assignments):
        raise ValueError("assignment table contains duplicate sample IDs")

    inventory = read_table(args.inventory)
    if not inventory or INVENTORY_COLUMNS - set(inventory[0]):
        raise ValueError(f"file inventory requires columns: {sorted(INVENTORY_COLUMNS)}")
    seen_regions = set()
    samples_with_files = set()
    outputs: dict[str, list[dict[str, str]]] = {
        # Hybrid arm's central pretraining subset (60% of development).
        "central_train.csv": [], "central_validation.csv": [],
        # Centralized comparator uses the full 80% development pool.
        "centralized_train.csv": [], "centralized_validation.csv": [],
        # Locked 20% is a separate top-level partition.
        "server_eval_test.csv": [],
    }
    for site in ("AFR", "AMR", "EAS", "EUR", "SAS"):
        outputs[f"{site}_train.csv"] = []
        outputs[f"{site}_validation.csv"] = []

    for line_no, row in enumerate(inventory, 2):
        sample = row["sample_id"]
        assignment = by_sample.get(sample)
        if assignment is None:
            raise ValueError(f"inventory line {line_no}: sample is absent from the audited assignment table")
        region_match = REGION.fullmatch(row["region"])
        if not region_match or region_match.group(1) not in {str(value) for value in range(1, 20)}:
            raise ValueError(f"inventory line {line_no}: region must be within chr1-chr19: {row['region']!r}")
        start, end = int(region_match.group(2)), int(region_match.group(3))
        if start < 1 or end < start:
            raise ValueError(f"inventory line {line_no}: invalid region coordinates")
        if assignment["family_leakage_check"] != "PASS":
            raise ValueError(f"inventory line {line_no}: family leakage audit is not PASS")
        key = (sample, row["region"])
        if key in seen_regions:
            raise ValueError(f"inventory line {line_no}: duplicate sample-region row {key}")
        seen_regions.add(key)
        samples_with_files.add(sample)
        partition, role, site = assignment["cohort_partition"], assignment["cohort_role"], assignment["site_id"]

        if partition == "central":
            if site != "CENTRAL":
                raise ValueError(f"inventory line {line_no}: central partition is not assigned to CENTRAL")
            if role == "train":
                if assignment["effective_split"] != "train":
                    raise ValueError(f"inventory line {line_no}: central train assignment mismatch")
                destination, split = "central_train.csv", "train"
                pooled_destination = "centralized_train.csv"
            elif role == "validation":
                if assignment["effective_split"] != "validation":
                    raise ValueError(f"inventory line {line_no}: central validation assignment mismatch")
                destination, split = "central_validation.csv", "validation"
                pooled_destination = "centralized_validation.csv"
            else:
                raise ValueError(f"inventory line {line_no}: unknown central role {role!r}")
        elif partition == "federated":
            if site not in {"AFR", "AMR", "EAS", "EUR", "SAS"}:
                raise ValueError(f"inventory line {line_no}: invalid federated site {site!r}")
            if role not in {"train", "validation"}:
                raise ValueError(f"inventory line {line_no}: federated members may only have train/validation roles")
            if assignment["effective_split"] != role:
                raise ValueError(f"inventory line {line_no}: client assignment role mismatch")
            destination, split = f"{site}_{role}.csv", role
            pooled_destination = f"centralized_{role}.csv"
        elif partition == "test":
            if site != "CENTRAL" or role != "locked_test" or assignment["effective_split"] != "test":
                raise ValueError(f"inventory line {line_no}: test members must have the locked top-level test assignment")
            destination, split = "server_eval_test.csv", "server_eval_test"
            pooled_destination = None
        else:
            raise ValueError(f"inventory line {line_no}: unknown cohort partition {partition!r}")

        for column in INVENTORY_COLUMNS:
            if not row.get(column):
                raise ValueError(f"inventory line {line_no}: {column} is required")
        record = {column: row[column] for column in OUTPUT_FIELDS if column in row}
        record.update({
            "individual_id": assignment["individual_id"],
            "family_id": assignment["family_id"],
            "site_id": "" if split == "server_eval_test" else site,
            "split": split,
        })
        outputs[destination].append(record)
        if pooled_destination:
            pooled = dict(record)
            # This manifest is consumed at the central location, although
            # assignment provenance still binds each member to its partition.
            pooled["site_id"] = "CENTRAL"
            outputs[pooled_destination].append(pooled)

    missing_samples = sorted(set(by_sample) - samples_with_files)
    if missing_samples:
        raise ValueError(f"assigned samples have no staged WES file inventory rows: {missing_samples[:10]}")
    for filename, rows in outputs.items():
        if not rows:
            raise ValueError(f"required manifest would be empty: {filename}")

    out = args.output_dir.resolve(strict=False)
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in outputs.items():
        rows.sort(key=lambda row: (row["sample_id"], row["region"]))
        write_csv(out / filename, rows)
    print(f"wrote {len(outputs)} role-specific manifests for {len(samples_with_files)} samples to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
