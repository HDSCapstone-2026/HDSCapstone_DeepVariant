#!/usr/bin/env python3
"""Create stage-35 metadata using the centralized WES profile's shared BEDs.

The centralized profile uses one Agilent target BED and one 1KGP exome BED for
all samples. This helper reproduces those defaults and labels them as
unverified assumptions; it does not establish each sample's actual capture kit,
WGS callable regions, or WES/WGS identity.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

FIELDS = (
    "sample_id", "capture_kit", "target_bed", "callable_bed", "data_source_id",
    "reference_build", "target_bed_coordinate_system", "callable_bed_coordinate_system",
    "metadata_basis",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-bed", required=True, type=Path,
                        help="centralized wes_cohort capture_bed (Agilent BED)")
    parser.add_argument("--callable-bed", required=True, type=Path,
                        help="centralized wes_cohort kg_exome_bed (used as the same interval proxy)")
    args = parser.parse_args()
    with args.assignments.expanduser().resolve(strict=True).open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if not rows or "sample_id" not in rows[0] or len({row["sample_id"] for row in rows}) != 35:
        raise ValueError("stage-35 assignment must contain exactly 35 unique sample IDs")
    target_bed = args.target_bed.expanduser().resolve(strict=True)
    callable_bed = args.callable_bed.expanduser().resolve(strict=True)
    if not target_bed.is_file() or target_bed.stat().st_size == 0:
        raise ValueError(f"centralized target BED is missing or empty: {target_bed}")
    if not callable_bed.is_file() or callable_bed.stat().st_size == 0:
        raise ValueError(f"centralized exome/callable-proxy BED is missing or empty: {callable_bed}")
    output = args.output.expanduser().resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=lambda value: value["sample_id"]):
            writer.writerow({
                "sample_id": row["sample_id"],
                "capture_kit": "ASSUMED_AGILENT_CENTRAL_PROFILE",
                "target_bed": str(target_bed),
                "callable_bed": str(callable_bed),
                "data_source_id": (
                    "centralized_wes_cohort_defaults; target=Agilent capture BED; "
                    "callable_proxy=1kg_exome_targets BED; sample identity=sample-ID match only"
                ),
                "reference_build": "GRCh38",
                "target_bed_coordinate_system": "BED0_HALF_OPEN",
                "callable_bed_coordinate_system": "BED0_HALF_OPEN",
                "metadata_basis": "CENTRALIZED_WES_PROFILE_DEFAULT_UNVERIFIED",
            })
    output.chmod(0o600)
    print(f"wrote centralized-profile assumption metadata for 35 samples: {output}")
    print("The BED choices match wes_cohort defaults; sample-specific kit, callability, and identity remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
