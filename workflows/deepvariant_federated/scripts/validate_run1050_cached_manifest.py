#!/usr/bin/env python3
"""Validate one site-local RUN1050 manifest backed by frozen cached shards.

This validator deliberately does not inspect CRAMs, labels, target files, the
shared shard cache, or any locked-test metadata. It verifies the client manifest
against the redacted site-local assignment audit generated from the frozen
ledger.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import yaml


SITES = tuple(f"S{i}" for i in range(1, 6))
POPS = ("AFR", "AMR", "EAS", "EUR", "SAS")
RAW_PATH_COLUMNS = {"cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index",
                    "confident_bed", "target_bed"}
TEST_COLUMNS = {"test_manifest", "test_path", "test_hash", "test_sha256",
                "test_strata", "test_strata_hash"}


def rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        return fields, [{key: (value or "").strip() for key, value in row.items()}
                        for row in reader]


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
        return True
    except (OSError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fai", type=Path, required=True,
                        help="read-only GRCh38 FAI retained in the shared input allowlist")
    parser.add_argument("--purpose", choices=("client",), required=True)
    parser.add_argument("--reference-build", required=True)
    parser.add_argument("--silo-assignments", type=Path, required=True)
    parser.add_argument("--relatedness-audit", type=Path, required=True)
    parser.add_argument("--silo-diagnostics", type=Path, required=True)
    parser.add_argument("--input-allowlist-root", type=Path, required=True)
    parser.add_argument("--expected-site-id", choices=SITES, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--allow-cached-examples-without-reads", action="store_true")
    args = parser.parse_args()

    root = args.input_allowlist_root.expanduser().resolve(strict=True)
    paths = [args.manifest, args.fai, args.silo_assignments,
             args.relatedness_audit, args.silo_diagnostics]
    for path in paths:
        resolved = path.expanduser().resolve(strict=True)
        if not resolved.is_file() or not within(resolved, root):
            raise ValueError(f"client-visible metadata path is missing or outside its input view: {path}")
    config_path = args.config.expanduser().resolve(strict=True)
    if not config_path.is_file():
        raise ValueError(f"federation configuration is missing: {config_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("federation configuration must be a YAML mapping")
    if (config["cohort"]["roster_size"] != 1100
            or config["cohort"]["role_counts"] != {"train": 1000, "validation": 50,
                                                    "server_eval_test": 50}
            or config["cohort"]["family_audit_policy"] != "waived_unverified"):
        raise ValueError("cached-manifest validator requires the RUN1050 waived-family client config")
    if config["data"]["reference_build"] != args.reference_build:
        raise ValueError("cached-manifest reference build differs from the federation run lock")
    federation = config["federation"]
    if (federation["assignment_id"] not in {"balanced_mixed", "imbalanced_mixed"}
            or federation["client_objective_method"] not in {"fedavg", "fedprox"}):
        raise ValueError("federation config does not select one valid RUN1050 matrix cell")

    fields, manifest = rows(args.manifest.expanduser().resolve(strict=True))
    required = {"sample_id", "individual_id", "superpop", "split", "site_id",
                "assignment_id", "seed", "reference_build", "family_audit_status"}
    if required - set(fields):
        raise ValueError(f"client manifest is missing required fields: {sorted(required - set(fields))}")
    if RAW_PATH_COLUMNS.intersection(fields):
        raise ValueError("cached-shards-only client manifest may not contain raw read/label path columns")
    if TEST_COLUMNS.intersection(fields):
        raise ValueError("test data paths or hashes are forbidden in client manifests")
    if not manifest:
        raise ValueError("client manifest is empty")
    site = args.expected_site_id
    split_values = {row["split"] for row in manifest}
    if len(split_values) != 1 or next(iter(split_values)) not in {"train", "validation"}:
        raise ValueError("one client manifest must contain exactly one development split")
    split = next(iter(split_values))
    assignment_id = federation["assignment_id"]
    seed = str(config["experiment"]["seed"])
    sample_ids = [row["sample_id"] for row in manifest]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("client manifest contains duplicate people")
    for row in manifest:
        if (row["site_id"] != site or row["assignment_id"] != assignment_id
                or row["seed"] != seed or row["reference_build"] != args.reference_build
                or row["family_audit_status"] != "NOT_AUDITED"
                or row["individual_id"] != row["sample_id"]
                or row["superpop"] not in POPS):
            raise ValueError("client manifest row does not match the site/config run lock")

    audit_fields, assignment_rows = rows(args.silo_assignments.expanduser().resolve(strict=True))
    audit_required = {"sample_id", "superpop", "silo_id", "effective_split", "family_id",
                      "family_leakage_check", "cohort_partition", "cohort_role", "site_id",
                      "assignment_id", "seed"}
    if audit_required - set(audit_fields):
        raise ValueError("site-local silo assignment audit has an invalid schema")
    if not assignment_rows or any(row["site_id"] != site or row["silo_id"] != site
                                  for row in assignment_rows):
        raise ValueError("site-local assignment audit contains foreign or no assignments")
    if any(row["cohort_role"] == "server_eval_test" or row["effective_split"] == "test"
           for row in assignment_rows):
        raise ValueError("locked-test assignments are forbidden in client assignment audits")
    expected_all = {row["sample_id"]: row for row in assignment_rows}
    if len(expected_all) != len(assignment_rows):
        raise ValueError("site-local assignment audit contains duplicate samples")
    for row in assignment_rows:
        if (row["assignment_id"] != assignment_id or row["seed"] != seed
                or row["cohort_partition"] != "development"
                or row["family_leakage_check"] != "NOT_AUDITED"):
            raise ValueError("site-local assignment audit does not match the frozen run cell")
    site_weight = dict(zip(SITES, (1, 1, 2, 3, 3)))
    expected_audit_counts = {
        ("train", pop): (40 if assignment_id == "balanced_mixed" else 20 * site_weight[site])
        for pop in POPS
    }
    expected_audit_counts.update({
        ("validation", pop): (2 if assignment_id == "balanced_mixed" else site_weight[site])
        for pop in POPS
    })
    observed_audit_counts = {
        (role, pop): sum(row["cohort_role"] == role and row["superpop"] == pop
                         for row in assignment_rows)
        for role in ("train", "validation") for pop in POPS
    }
    if observed_audit_counts != expected_audit_counts:
        raise ValueError("site-local assignment audit violates the configured mixed-design quotas")
    expected_split = "train" if split == "train" else "validation"
    expected_ids = {sample for sample, row in expected_all.items()
                    if row["cohort_role"] == expected_split}
    if set(sample_ids) != expected_ids:
        raise ValueError("client manifest membership differs from this site's frozen assignment audit")
    for row in manifest:
        audited = expected_all[row["sample_id"]]
        if (audited["superpop"] != row["superpop"]
                or audited["effective_split"] != expected_split
                or audited["family_leakage_check"] != "NOT_AUDITED"):
            raise ValueError("client manifest differs from the site-local assignment audit")

    if assignment_id == "balanced_mixed":
        expected_by_pop = {pop: (40 if split == "train" else 2) for pop in POPS}
    else:
        weights = dict(zip(SITES, (1, 1, 2, 3, 3)))
        expected_by_pop = {pop: (20 * weights[site] if split == "train" else weights[site])
                           for pop in POPS}
    counts = {pop: sum(row["superpop"] == pop for row in manifest) for pop in POPS}
    if counts != expected_by_pop:
        raise ValueError(f"client manifest violates mixed-design quotas: {counts} != {expected_by_pop}")

    related_fields, related_rows = rows(args.relatedness_audit.expanduser().resolve(strict=True))
    if related_fields != ["status"] or related_rows:
        raise ValueError("waived family/relatedness audit must be an empty, status-only file")
    diagnostics = json.loads(args.silo_diagnostics.expanduser().resolve(strict=True).read_text())
    if diagnostics != {"status": "NOT_AUDITED", "relatedness_violation_count": None,
                       "family_audit_policy": "waived_unverified"}:
        raise ValueError("site family diagnostics do not explicitly preserve unaudited status")
    print(json.dumps({"site_id": site, "split": split, "people": len(manifest),
                      "superpopulation_counts": counts, "family_status": "NOT_AUDITED",
                      "test_inputs": "absent"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"cached manifest validation failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
