#!/usr/bin/env python3
"""Create seeded mixed-design RUN1050 assignments from the frozen roster.

Samples are pseudorandomly assigned within each population-by-split stratum,
with the balanced or imbalanced mixed-design quotas held exact. Family
boundaries are not enforced; the available pedigree source is incomplete and
the user requested sample-level random assignment. The locked test is excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SITES = ("S1", "S2", "S3", "S4", "S5")
WEIGHTS = {
    "balanced_mixed": (1, 1, 1, 1, 1),
    "imbalanced_mixed": (1, 1, 2, 3, 3),
}


def read_roster(path: Path) -> dict[str, tuple[str, str]]:
    rows: dict[str, tuple[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"sample", "superpop", "split"}.issubset(reader.fieldnames):
            raise ValueError("source roster must have sample, superpop, split columns")
        for line, row in enumerate(reader, 2):
            sample = (row.get("sample") or "").strip()
            population = (row.get("superpop") or "").strip()
            split = (row.get("split") or "").strip()
            if not sample or population not in {"AFR", "AMR", "EAS", "EUR", "SAS"}:
                raise ValueError(f"{path}:{line}: missing sample or unsupported superpopulation")
            if split not in {"train", "validation", "test"}:
                raise ValueError(f"{path}:{line}: unsupported split {split!r}")
            if sample in rows:
                raise ValueError(f"duplicate sample ID: {sample}")
            rows[sample] = (population, split)
    counts = {role: sum(split == role for _, split in rows.values())
              for role in ("train", "validation", "test")}
    if counts != {"train": 1000, "validation": 50, "test": 50}:
        raise ValueError(f"expected exact 1000/50/50 role counts, observed {counts}")
    population_role_counts = {
        (population, role): sum(pop == population and split == role
                                for pop, split in rows.values())
        for population in ("AFR", "AMR", "EAS", "EUR", "SAS")
        for role in ("train", "validation", "test")
    }
    expected_population_role_counts = {
        (population, role): expected
        for population in ("AFR", "AMR", "EAS", "EUR", "SAS")
        for role, expected in (("train", 200), ("validation", 10), ("test", 10))
    }
    if population_role_counts != expected_population_role_counts:
        raise ValueError(f"unexpected per-population cohort roles: {population_role_counts}")
    return rows


def quotas(total: int, weights: tuple[int, ...]) -> list[int]:
    denominator = sum(weights)
    base = [total * weight // denominator for weight in weights]
    remainder = total - sum(base)
    ranking = sorted(range(len(weights)), key=lambda index: (-(total * weights[index] % denominator), index))
    for index in ranking[:remainder]:
        base[index] += 1
    return base


def assign_development(roster, assignment: str, seed: int) -> list[dict[str, str | int]]:
    weights = WEIGHTS[assignment]
    result: list[dict[str, str | int]] = []
    for split in ("train", "validation"):
        for population in ("AFR", "AMR", "EAS", "EUR", "SAS"):
            samples = [sample for sample, (pop, role) in roster.items()
                       if pop == population and role == split]
            ranked = sorted(samples, key=lambda sample: (
                hashlib.sha256(
                    f"run1050-random-v1|{seed}|{split}|{population}|{sample}".encode()
                ).hexdigest(),
                sample,
            ))
            population_quotas = quotas(len(samples), weights)
            cursor = 0
            for site, quota in zip(SITES, population_quotas):
                for sample in ranked[cursor:cursor + quota]:
                    result.append({
                        "sample_id": sample,
                        "superpop": population,
                        "split": split,
                        "assignment_id": assignment,
                        "seed": seed,
                        "site_id": site,
                        "randomization_rule": "sha256_rank_within_split_superpopulation_shared_v1",
                        "family_audit_status": "not_audited",
                    })
                cursor += quota
            if cursor != len(ranked):
                raise ValueError(f"{population}/{split} quota failed to cover every sample")
    result.sort(key=lambda row: (row["split"], row["site_id"], row["superpop"], row["sample_id"]))
    for split in ("train", "validation"):
        population_total = 200 if split == "train" else 10
        for population in ("AFR", "AMR", "EAS", "EUR", "SAS"):
            expected = dict(zip(SITES, quotas(population_total, weights)))
            observed = {
                site: sum(row["split"] == split and row["superpop"] == population
                          and row["site_id"] == site for row in result)
                for site in SITES
            }
            if observed != expected:
                raise ValueError(
                    f"{assignment} {split}/{population} random allocation differs from frozen quotas: "
                    f"expected {expected}, observed {observed}"
                )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, required=True, help="CSV with sample,superpop,split")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 42, 73, 101])
    args = parser.parse_args()
    roster = read_roster(args.roster.expanduser().resolve(strict=True))
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        raise ValueError("seeds must be unique nonnegative integers")
    output = args.output_dir.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=True)
    audit_entries = []
    for assignment in WEIGHTS:
        for seed in args.seeds:
            rows = assign_development(roster, assignment, seed)
            input_samples = {sample for sample, (_, split) in roster.items() if split in {"train", "validation"}}
            assigned_samples = {str(row["sample_id"]) for row in rows}
            if assigned_samples != input_samples or len(rows) != len(assigned_samples):
                raise ValueError(f"{assignment} seed {seed} does not partition the exact development roster")
            path = output / f"{assignment}_seed{seed}_development.csv"
            rendered = io.StringIO(newline="")
            writer = csv.DictWriter(rendered, fieldnames=("sample_id", "superpop", "split", "assignment_id",
                                                          "seed", "site_id", "randomization_rule",
                                                          "family_audit_status"),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            payload = rendered.getvalue().encode()
            if path.exists():
                if path.read_bytes() != payload:
                    raise ValueError(f"existing frozen ledger differs from regenerated assignment: {path}")
            else:
                path.write_bytes(payload)
            population_counts = {}
            for site in SITES:
                for split in ("train", "validation"):
                    population_counts[f"{site}:{split}"] = {
                        population: sum(row["site_id"] == site and row["split"] == split
                                        and row["superpop"] == population for row in rows)
                        for population in ("AFR", "AMR", "EAS", "EUR", "SAS")
                    }
            ledger_hash = hashlib.sha256(payload).hexdigest()
            audit_entries.append({
                "assignment_id": assignment, "seed": seed, "path": path.name,
                "sha256": ledger_hash, "row_count": len(rows),
                "family_integrity": "not_audited", "partition_integrity": "passed",
                "randomization_rule": "sha256_rank_within_split_superpopulation_shared_v1",
                "population_counts_by_site_and_split": population_counts,
            })
            print(f"{path}: {len(rows)} development records; sha256={ledger_hash}")
    audit_path = output / "assignment_generation_audit.json"
    audit = {
        "schema_version": 1,
        "roster_sha256": hashlib.sha256(args.roster.expanduser().resolve(strict=True).read_bytes()).hexdigest(),
        "family_audit_policy": "not_audited_sample_level_random_assignment",
        "family_boundary_check": "not_performed",
        "randomization_rule": "sha256_rank_within_split_superpopulation_shared_v1",
        "assignment_order_shared_across_conditions_for_each_seed": True,
        "ledgers": audit_entries,
    }
    audit_payload = (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode()
    if audit_path.exists() and audit_path.read_bytes() != audit_payload:
        raise ValueError("existing assignment audit differs from regenerated ledgers")
    if not audit_path.exists():
        audit_path.write_bytes(audit_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
