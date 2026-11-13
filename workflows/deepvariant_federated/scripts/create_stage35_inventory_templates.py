#!/usr/bin/env python3
"""Create empty path-inventory templates partitioned by stage35 storage owner."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import load_federated_config

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")
FIELDS = [
    "sample_id", "region", "data_source_id", "reference_build", "capture_kit", "target_bed",
    "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
    "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
    "truth_vcf_index_sha256", "confident_bed_sha256",
]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{key: (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(stream, delimiter="\t")]


def write_template(path: Path, assignments: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for assignment in sorted(assignments, key=lambda row: row["sample_id"]):
            writer.writerow({
                "sample_id": assignment["sample_id"],
                "reference_build": "GRCh38",
            })


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assignments", type=Path, required=True,
                    help="cohort_assignments.tsv emitted by audit_stage35_assignments.py")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="new directory for blank inventory templates; it must not already exist")
    ap.add_argument("--include-central-baseline", action="store_true",
                    help="also emit a pooled central inventory template for a separate comparator run")
    args = ap.parse_args()

    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    if config["cohort"]["roster_size"] != 35:
        raise SystemExit("inventory template generation requires federation.stage35.yaml")
    assignments = read_tsv(args.assignments.expanduser().resolve(strict=True))
    required = {"sample_id", "site_id", "cohort_role", "family_leakage_check"}
    if not assignments or required - set(assignments[0]):
        raise SystemExit(f"audited assignments require columns {sorted(required)}")
    expected_counts = config["cohort"]["role_counts"]
    counts = {role: sum(row["cohort_role"] == role for row in assignments)
              for role in ("train", "validation", "server_eval_test")}
    if len(assignments) != 35 or counts != expected_counts:
        raise SystemExit(f"assignment roster/counts do not match stage35 config: {len(assignments)} rows, {counts}")
    expected_family_status = ("NOT_AUDITED" if config["cohort"]["family_audit_policy"] == "waived_unverified"
                              else "PASS")
    if any(row["family_leakage_check"] != expected_family_status for row in assignments):
        raise SystemExit(f"assignments must record family status {expected_family_status}")
    output = args.output_dir.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / "site_inventory_dir").mkdir()
    development = [row for row in assignments if row["cohort_role"] in {"train", "validation"}]
    if args.include_central_baseline:
        write_template(output / "central_inventory.template.tsv", development)
    write_template(output / "test_inventory.template.tsv",
                   [row for row in assignments if row["cohort_role"] == "server_eval_test"])
    for site in SITES:
        rows = [row for row in development if row["site_id"] == site]
        if len([row for row in rows if row["cohort_role"] == "train"]) != 5 or len(
                [row for row in rows if row["cohort_role"] == "validation"]) != 1:
            raise SystemExit(f"{site} assignments do not contain exactly 5 train + 1 validation samples")
        write_template(output / "site_inventory_dir" / f"{site}.template.tsv", rows)
    (output / "README.txt").write_text(
        "These are blank staging inventories, not runnable manifests. For each sample, expand to one row per validated target/callable interval; fill source ID, capture kit, absolute paths under the corresponding allocation root, and SHA-256 for every file path. The federated-only E2E uses each site inventory plus the server-evaluation inventory; no central-baseline copy is required. If --include-central-baseline was selected for a separate comparator, keep that pooled inventory under its own root. Rename AFR.template.tsv etc. to AFR.tsv after completing them before invoking build_1kgp_manifests.py. Do not put the locked-test inventory in a client root.\n"
        + ("WARNING: family/relatedness screening was explicitly waived for this stage35 pilot. The resulting allocation is not certified family-safe.\n"
           if expected_family_status == "NOT_AUDITED" else ""),
        encoding="utf-8",
    )
    print(f"wrote stage35 site/server inventory templates under {output}"
          + (" (including optional central baseline)" if args.include_central_baseline else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
