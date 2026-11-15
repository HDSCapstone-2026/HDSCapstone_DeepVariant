#!/usr/bin/env python3
"""Reconcile VM-resident RUN600 source rosters into one private RUN1050 roster.

Reads existing source manifests only. It never downloads, copies, or rewrites
anything in the centralized workflow; generated files belong in the private
federated run root and must not be committed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_headerless(path: Path) -> dict[str, tuple[str, str]]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for line_number, fields in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(fields) != 3:
                raise ValueError(f"{path}:{line_number}: expected sample, superpop, split")
            sample, population, split = (value.strip() for value in fields)
            if split == "tune":
                split = "validation"
            if not sample or sample in result:
                raise ValueError(f"{path}:{line_number}: empty or duplicate sample ID")
            if population not in {"AFR", "AMR", "EAS", "EUR", "SAS"}:
                raise ValueError(f"{path}:{line_number}: unsupported superpopulation")
            if split not in {"train", "validation"}:
                raise ValueError(f"{path}:{line_number}: expected train or validation")
            result[sample] = (population, split)
    return result


def read_headered(path: Path) -> dict[str, tuple[str, str]]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
        if not reader.fieldnames or not {"sample", "superpop", "split"}.issubset(reader.fieldnames):
            raise ValueError(f"{path}: expected sample, superpop, split columns")
        for line_number, row in enumerate(reader, 2):
            sample = (row.get("sample") or "").strip()
            population = (row.get("superpop") or "").strip()
            split = (row.get("split") or "").strip()
            if split == "tune":
                split = "validation"
            if not sample or sample in result:
                raise ValueError(f"{path}:{line_number}: empty or duplicate sample ID")
            if population not in {"AFR", "AMR", "EAS", "EUR", "SAS"}:
                raise ValueError(f"{path}:{line_number}: unsupported superpopulation")
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"{path}:{line_number}: unsupported split")
            result[sample] = (population, split)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True, help="run600_old.tsv, headerless")
    parser.add_argument("--new", type=Path, required=True, help="run600_new.tsv, headerless")
    parser.add_argument("--trainval", type=Path, required=True, help="run600_trainval.tsv, headerless")
    parser.add_argument("--split", type=Path, required=True, help="split_run600_1000.csv, headered")
    parser.add_argument("--output", type=Path, required=True, help="private RUN1050 roster CSV")
    args = parser.parse_args()
    old = read_headerless(args.old.expanduser().resolve(strict=True))
    new = read_headerless(args.new.expanduser().resolve(strict=True))
    trainval = read_headerless(args.trainval.expanduser().resolve(strict=True))
    source_split = read_headered(args.split.expanduser().resolve(strict=True))
    if set(old) & set(new):
        raise ValueError("run600_old.tsv and run600_new.tsv overlap")
    development = {**old, **new}
    if development != trainval:
        raise ValueError("old/new union differs from run600_trainval.tsv")
    if {sample: value for sample, value in source_split.items() if value[1] != "test"} != trainval:
        raise ValueError("split_run600_1000.csv development rows differ from run600_trainval.tsv")
    test_count = sum(split == "test" for _, split in source_split.values())
    if len(development) != 1050 or test_count != 50 or len(source_split) != 1100:
        raise ValueError("expected 1,050 development and 50 disjoint test records")
    role_counts = {role: sum(split == role for _, split in source_split.values())
                   for role in ("train", "validation", "test")}
    if role_counts != {"train": 1000, "validation": 50, "test": 50}:
        raise ValueError(f"unexpected cohort roles: {role_counts}")
    population_role_counts = {
        f"{population}:{role}": sum(pop == population and split == role
                                     for pop, split in source_split.values())
        for population in ("AFR", "AMR", "EAS", "EUR", "SAS")
        for role in ("train", "validation", "test")
    }
    if any(population_role_counts[f"{population}:{role}"] != expected
           for population in ("AFR", "AMR", "EAS", "EUR", "SAS")
           for role, expected in (("train", 200), ("validation", 10), ("test", 10))):
        raise ValueError(f"unexpected per-population cohort roles: {population_role_counts}")

    output = args.output.expanduser().resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = [{"sample": sample, "superpop": population, "split": split}
               for sample, (population, split) in sorted(source_split.items())]
    import io
    rendered = io.StringIO(newline="")
    writer = csv.DictWriter(rendered, fieldnames=("sample", "superpop", "split"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    payload = rendered.getvalue().encode()
    if output.exists():
        if output.read_bytes() != payload:
            raise ValueError("existing RUN1050 roster differs; refusing to overwrite frozen inputs")
    else:
        output.write_bytes(payload)
    audit = {
        "schema_version": 1, "output_roster_sha256": hashlib.sha256(payload).hexdigest(),
        "source_sha256": {name: sha256(getattr(args, name).expanduser().resolve(strict=True))
                          for name in ("old", "new", "trainval", "split")},
        "counts": {"total": len(records), **role_counts},
        "population_role_counts": population_role_counts,
        "old_new_disjoint": True, "old_new_matches_trainval": True,
        "split_test_disjoint_from_development": True,
    }
    audit_path = output.with_suffix(output.suffix + ".audit.json")
    audit_payload = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode()
    if audit_path.exists() and audit_path.read_bytes() != audit_payload:
        raise ValueError("existing roster audit differs; refusing to overwrite frozen inputs")
    if not audit_path.exists():
        audit_path.write_bytes(audit_payload)
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
