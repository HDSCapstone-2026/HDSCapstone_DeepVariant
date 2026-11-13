#!/usr/bin/env python3
"""Create redacted, site-local assignment and relatedness audit files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

SITES = {"AFR", "AMR", "EAS", "EUR", "SAS"}


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"TSV has no header: {path}")
        return list(reader.fieldnames), [{key: (value or "").strip() for key, value in row.items()}
                                         for row in reader]


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-id", required=True, choices=sorted(SITES))
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--relatedness-audit", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--config", type=Path,
                        help="required when the stage35 family audit was explicitly waived")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    assignment_fields, assignments = read_tsv(args.assignments)
    required = {"sample_id", "site_id", "cohort_role", "effective_split", "family_leakage_check"}
    if not assignments or required - set(assignment_fields):
        raise ValueError(f"assignment TSV requires columns: {sorted(required)}")
    site_rows = [row for row in assignments if row["site_id"] == args.site_id]
    if not site_rows:
        raise ValueError(f"no assignment rows found for site {args.site_id}")
    global_diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8"))
    waived = global_diagnostics.get("status") == "NOT_AUDITED"
    expected_family_status = "NOT_AUDITED" if waived else "PASS"
    if waived:
        if not args.config:
            raise ValueError("--config is required to authorize a NOT_AUDITED stage35 record")
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
        from federated_variant_calling.deepvariant_federated.config import load_federated_config
        config = load_federated_config(args.config.expanduser().resolve(strict=True))
        if config["cohort"].get("family_audit_policy") != "waived_unverified":
            raise ValueError("selected config does not authorize the family-audit waiver")
        if (global_diagnostics.get("family_audit_policy") != "waived_unverified"
                or global_diagnostics.get("relatedness_violation_count") is not None):
            raise ValueError("global diagnostics do not contain the expected explicit waiver record")
    if any(row.get("cohort_role") not in {"train", "validation"}
           or row["effective_split"] not in {"train", "validation"}
           or row["family_leakage_check"] != expected_family_status for row in site_rows):
        raise ValueError("site assignments contain a test or inconsistent family-audit status")
    sample_ids = {row["sample_id"] for row in site_rows}
    if {row["effective_split"] for row in site_rows} != {"train", "validation"}:
        raise ValueError(f"site {args.site_id} must have nonempty train and validation family components")
    for row in site_rows:
        for parent_key in ("father_id", "mother_id"):
            if parent_key in row and row[parent_key] not in sample_ids:
                row[parent_key] = ""

    relatedness_fields, relatedness_rows = read_tsv(args.relatedness_audit)
    left_col = "sample_id_1" if "sample_id_1" in relatedness_fields else "sample1"
    right_col = "sample_id_2" if "sample_id_2" in relatedness_fields else "sample2"
    if left_col not in relatedness_fields or right_col not in relatedness_fields or "status" not in relatedness_fields:
        raise ValueError("relatedness audit must contain pairwise sample IDs and status")
    local_edges = [row for row in relatedness_rows
                   if row.get(left_col) in sample_ids and row.get(right_col) in sample_ids]
    violation_count = sum(row.get("status") == "VIOLATION" for row in relatedness_rows)
    if global_diagnostics.get("status") != expected_family_status or violation_count:
        raise ValueError("global cohort diagnostics are not a passing family audit")
    if waived and relatedness_rows:
        raise ValueError("waived family audit must not contain fabricated pair classifications")

    output = args.output_dir.resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    write_tsv(output / "cohort_assignments.site_local.tsv", assignment_fields, site_rows)
    write_tsv(output / "relatedness_audit.site_local.tsv", relatedness_fields, local_edges)
    (output / "cohort_diagnostics.site_local.json").write_text(
        json.dumps(
            ({"status": "NOT_AUDITED", "relatedness_violation_count": None,
              "family_audit_policy": "waived_unverified"}
             if waived else {"status": "PASS", "relatedness_violation_count": 0}),
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(site_rows)} site-local assignments and {len(local_edges)} relatedness rows for {args.site_id}; family status {expected_family_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
