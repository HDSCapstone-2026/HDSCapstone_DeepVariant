#!/usr/bin/env python3
"""Expand family-safe silo assignments into the Nextflow training CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_tsv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True,
                        help="one region per line, e.g. chr20:1000000-2000000")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    assignments = read_tsv(args.assignments)
    regions = [line.strip() for line in args.regions.read_text().splitlines()
               if line.strip() and not line.lstrip().startswith("#")]
    if not assignments or not regions:
        raise SystemExit("assignments and regions must both be nonempty")
    required = {"sample_id", "silo_id", "effective_split", "family_leakage_check"}
    missing = required - set(assignments[0])
    if missing:
        raise SystemExit("assignment file is missing columns: " + ", ".join(sorted(missing)))
    if len(regions) != len(set(regions)):
        raise SystemExit("regions file contains duplicates")

    seen = set()
    output_rows = []
    for row in assignments:
        sample, silo, split = row["sample_id"], row["silo_id"], row["effective_split"]
        if not sample or not silo or sample in seen:
            raise SystemExit(f"invalid or duplicate assignment row for sample {sample!r}")
        seen.add(sample)
        if row["family_leakage_check"] != "PASS":
            raise SystemExit(f"family leakage check did not pass for {sample}")
        # Test samples remain assigned for later evaluation, but never enter the
        # training-mode example-generation/shuffle/train graph.
        if split not in {"train", "validation"}:
            continue
        for region in regions:
            output_rows.append({"sample_id": sample, "silo_id": silo,
                                "split": split, "region": region})

    present = {(row["silo_id"], row["split"]) for row in output_rows}
    silos = sorted({row["silo_id"] for row in assignments})
    missing_cells = [(silo, split) for silo in silos for split in ("train", "validation")
                     if (silo, split) not in present]
    if missing_cells:
        details = ", ".join(f"{silo}/{split}" for silo, split in missing_cells)
        raise SystemExit("cannot train: missing silo train/validation partition(s): " + details)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "silo_id", "split", "region"])
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"rows={len(output_rows)} samples={len(seen)} silos={len(silos)} output={args.output}")


if __name__ == "__main__":
    main()
