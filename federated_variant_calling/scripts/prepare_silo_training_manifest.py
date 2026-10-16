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
    parser.add_argument("--silo-id",
                        help="emit only this silo; omit to emit all silos in one combined CSV")
    parser.add_argument("--test-output", type=Path,
                        help="optional separate CSV for test-role rows; never included in --output")
    parser.add_argument("--max-groups-per-silo-split", type=int,
                        help="optional deterministic smoke cap; keeps whole assignment groups together")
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
    if args.max_groups_per_silo_split is not None and args.max_groups_per_silo_split < 1:
        raise SystemExit("--max-groups-per-silo-split must be at least 1")

    output_path = args.output.resolve()
    test_path = args.test_output.resolve() if args.test_output else None
    if test_path == output_path:
        raise SystemExit("--test-output must differ from --output")

    assignment_silos = {row.get("silo_id", "") for row in assignments}
    if args.silo_id and args.silo_id not in assignment_silos:
        raise SystemExit(f"requested silo is absent from assignments: {args.silo_id}")

    selected_groups = None
    if args.max_groups_per_silo_split is not None:
        if "assignment_group_id" not in assignments[0]:
            raise SystemExit("smoke group cap requires assignment_group_id in the assignment file")
        groups_by_cell = {}
        for row in assignments:
            silo, split = row.get("silo_id", ""), row.get("effective_split", "")
            if (args.silo_id and silo != args.silo_id) or split not in {"train", "validation"}:
                continue
            groups_by_cell.setdefault((silo, split), set()).add(row["assignment_group_id"])
        selected_groups = {
            cell: set(sorted(groups)[:args.max_groups_per_silo_split])
            for cell, groups in groups_by_cell.items()
        }

    seen = set()
    output_rows = []
    test_rows = []
    for row in assignments:
        sample, silo, split = row["sample_id"], row["silo_id"], row["effective_split"]
        if args.silo_id and silo != args.silo_id:
            continue
        if not sample or not silo or sample in seen:
            raise SystemExit(f"invalid or duplicate assignment row for sample {sample!r}")
        seen.add(sample)
        if row["family_leakage_check"] != "PASS":
            raise SystemExit(f"family leakage check did not pass for {sample}")
        if (selected_groups is not None and split in {"train", "validation"}
                and row["assignment_group_id"] not in selected_groups.get((silo, split), set())):
            continue
        # Test samples remain assigned for later evaluation, but never enter the
        # training-mode example-generation/shuffle/train graph.
        if split not in {"train", "validation"}:
            if split == "test" and args.test_output:
                for region in regions:
                    test_rows.append({"sample_id": sample, "silo_id": silo,
                                      "split": "test", "region": region})
            continue
        for region in regions:
            output_rows.append({"sample_id": sample, "silo_id": silo,
                                "split": split, "region": region})

    present = {(row["silo_id"], row["split"]) for row in output_rows}
    silos = [args.silo_id] if args.silo_id else sorted(assignment_silos)
    missing_cells = [(silo, split) for silo in silos for split in ("train", "validation")
                     if (silo, split) not in present]
    if missing_cells:
        details = ", ".join(f"{silo}/{split}" for silo, split in missing_cells)
        raise SystemExit("cannot train: missing silo train/validation partition(s): " + details)

    fieldnames = ["sample_id", "silo_id", "split", "region"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    if args.test_output:
        args.test_output.parent.mkdir(parents=True, exist_ok=True)
        with args.test_output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(test_rows)
    train_samples = len({row["sample_id"] for row in output_rows})
    print(f"rows={len(output_rows)} samples={train_samples} silos={len(silos)} output={args.output}")
    if args.test_output:
        print(f"test_rows={len(test_rows)} output={args.test_output}")


if __name__ == "__main__":
    main()
