#!/usr/bin/env python3
"""Build client-safe RUN1050 manifests and site-local assignment audits.

The source is the frozen 1,050-person development roster, not the raw WES
manifest. Generated client manifests contain only assigned metadata needed to
identify cached examples. They never contain raw read/label paths or test rows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

SITES = tuple(f"S{i}" for i in range(1, 6))
POPS = {"AFR", "AMR", "EAS", "EUR", "SAS"}
SPLIT_ALIASES = {"tune": "validation", "validation": "validation",
                 "train": "train", "test": "test"}


def read_rows(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"{path}: missing header")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def read_roster(path: Path) -> dict[str, tuple[str, str]]:
    rows = read_rows(path)
    if not rows:
        raise ValueError("development roster is empty")
    result: dict[str, tuple[str, str]] = {}
    for line, row in enumerate(rows, 2):
        sample = row.get("sample_id") or row.get("sample") or ""
        pop = row.get("superpop") or ""
        split = SPLIT_ALIASES.get(row.get("split", ""), "")
        if not sample or sample in result:
            raise ValueError(f"{path}:{line}: empty or duplicate sample ID")
        if pop not in POPS or split not in {"train", "validation", "test"}:
            raise ValueError(f"{path}:{line}: unsupported population or cohort split")
        result[sample] = (pop, split)
    counts = {(split, pop): sum(role == split and population == pop
                               for population, role in result.values())
              for split in ("train", "validation", "test") for pop in POPS}
    if (len(result) != 1100
            or any(counts[("train", pop)] != 200 for pop in POPS)
            or any(counts[("validation", pop)] != 10 for pop in POPS)
            or any(counts[("test", pop)] != 10 for pop in POPS)):
        raise ValueError("roster must contain exactly 1,000 train, 50 tune, and 50 test people")
    return result


def write_frozen(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    import io
    rendered = io.StringIO(newline="")
    writer = csv.DictWriter(rendered, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = rendered.getvalue().encode()
    if path.exists() and path.read_bytes() != payload:
        raise ValueError(f"existing frozen artifact differs from generated content: {path}")
    if not path.exists():
        path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-roster", type=Path, required=True,
                        help="headered development roster with sample, superpop, split")
    parser.add_argument("--assignment-ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-build", default="GRCh38")
    args = parser.parse_args()
    source = args.source_roster.expanduser().resolve(strict=True)
    ledger_path = args.assignment_ledger.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve(strict=False)
    roster = read_roster(source)
    development = {sample: value for sample, value in roster.items() if value[1] != "test"}
    ledger = read_rows(ledger_path)
    required = {"sample_id", "superpop", "split", "assignment_id", "seed", "site_id"}
    if not ledger or required - set(ledger[0]):
        raise ValueError(f"assignment ledger requires columns {sorted(required)}")
    if len(ledger) != len(development):
        raise ValueError("assignment ledger does not contain exactly the development roster")
    assignment_ids = {row["assignment_id"] for row in ledger}
    seeds = {row["seed"] for row in ledger}
    if len(assignment_ids) != 1 or len(seeds) != 1:
        raise ValueError("one assignment condition and seed are required")
    assignment_id, seed = next(iter(assignment_ids)), next(iter(seeds))
    if assignment_id not in {"balanced_mixed", "imbalanced_mixed"}:
        raise ValueError(f"unsupported mixed-design assignment: {assignment_id}")
    expected = {}
    for line, row in enumerate(ledger, 2):
        sample = row["sample_id"].strip()
        split = SPLIT_ALIASES.get(row["split"].strip(), "")
        site = row["site_id"].strip()
        pop = row["superpop"].strip()
        if sample in expected or sample not in development or site not in SITES:
            raise ValueError(f"{ledger_path}:{line}: duplicate, unknown, or invalid assignment")
        if development[sample] != (pop, split):
            raise ValueError(f"{ledger_path}:{line}: assignment population/split differs from frozen roster")
        expected[sample] = (pop, split, site)
    if set(expected) != set(development):
        raise ValueError("assignment ledger membership differs from the frozen development roster")

    manifest_fields = ("sample_id", "individual_id", "superpop", "split", "site_id",
                       "assignment_id", "seed", "reference_build", "family_audit_status")
    audit_fields = ("sample_id", "superpop", "silo_id", "effective_split", "family_id",
                    "family_leakage_check", "cohort_partition", "cohort_role", "site_id",
                    "assignment_id", "seed")
    audit = {"schema_version": 1, "assignment_id": assignment_id, "seed": int(seed),
             "source_roster_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
             "assignment_ledger_sha256": hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
             "family_audit_policy": "waived_unverified_sample_level_random_assignment",
             "client_mount_content": "assigned manifests and cached shards only; no raw data paths",
             "sites": {}}

    for site in SITES:
        site_root = output / site
        selected = []
        site_audit = []
        for sample, (pop, split, assigned_site) in sorted(expected.items()):
            if assigned_site != site:
                continue
            selected.append({"sample_id": sample, "individual_id": sample, "superpop": pop,
                             "split": split, "site_id": site, "assignment_id": assignment_id,
                             "seed": seed, "reference_build": args.reference_build,
                             "family_audit_status": "NOT_AUDITED"})
            site_audit.append({"sample_id": sample, "superpop": pop, "silo_id": site,
                               "effective_split": "train" if split == "train" else "validation",
                               "family_id": "", "family_leakage_check": "NOT_AUDITED",
                               "cohort_partition": "development", "cohort_role": split,
                               "site_id": site, "assignment_id": assignment_id, "seed": seed})
        split_hashes = {}
        for split, name in (("train", f"{site}_train.csv"),
                            ("validation", f"{site}_validation.csv")):
            subset = [row for row in selected if row["split"] == split]
            if not subset:
                raise ValueError(f"{site} has no {split} people")
            split_hashes[name] = write_frozen(site_root / name, manifest_fields, subset)
        split_hashes[f"{site}_development.csv"] = write_frozen(
            site_root / f"{site}_development.csv", manifest_fields, selected)
        split_hashes["silo_assignments.csv"] = write_frozen(
            site_root / "silo_assignments.csv", audit_fields, site_audit)
        write_frozen(site_root / "relatedness_audit.tsv", ("status",), [])
        diagnostics = {"status": "NOT_AUDITED", "relatedness_violation_count": None,
                       "family_audit_policy": "waived_unverified"}
        diagnostics_payload = (json.dumps(diagnostics, sort_keys=True, indent=2) + "\n").encode()
        diagnostics_path = site_root / "silo_diagnostics.json"
        if diagnostics_path.exists() and diagnostics_path.read_bytes() != diagnostics_payload:
            raise ValueError(f"existing frozen diagnostics differ: {diagnostics_path}")
        if not diagnostics_path.exists():
            diagnostics_path.write_bytes(diagnostics_payload)
        split_hashes["silo_diagnostics.json"] = hashlib.sha256(diagnostics_payload).hexdigest()
        counts = {split: sum(row["split"] == split for row in selected)
                  for split in ("train", "validation")}
        audit["sites"][site] = {"counts": counts, "artifacts_sha256": split_hashes}

    audit_path = output / "site_manifest_audit.json"
    audit_payload = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode()
    if audit_path.exists() and audit_path.read_bytes() != audit_payload:
        raise ValueError("existing site-manifest audit differs from regenerated content")
    if not audit_path.exists():
        audit_path.write_bytes(audit_payload)
    print(json.dumps({"assignment_id": assignment_id, "seed": int(seed),
                      "site_count": len(SITES), "development_people": len(development),
                      "output": str(output),
                      "audit_sha256": hashlib.sha256(audit_payload).hexdigest()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
