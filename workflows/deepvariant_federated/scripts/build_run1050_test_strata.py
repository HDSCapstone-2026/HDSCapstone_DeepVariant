#!/usr/bin/env python3
"""Build evaluator-only descriptive test-to-silo strata by a frozen hash rule."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

SITES = ("S1", "S2", "S3", "S4", "S5")
WEIGHTS = {"balanced_mixed": (1, 1, 1, 1, 1), "imbalanced_mixed": (1, 1, 2, 3, 3)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--roster", type=Path, required=True, help="CSV with sample,superpop,split")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with args.roster.expanduser().resolve(strict=True).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"sample", "superpop", "split"}.issubset(reader.fieldnames):
            raise ValueError("source roster must have sample, superpop, split columns")
        for row in reader:
            if row["split"] == "test":
                rows.append((row["sample"].strip(), row["superpop"].strip()))
    if len(rows) != 50 or len({sample for sample, _ in rows}) != 50:
        raise ValueError("expected 50 unique locked test records")
    output = args.output_dir.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=True)
    populations = ("AFR", "AMR", "EAS", "EUR", "SAS")
    if {population for _, population in rows} != set(populations) or any(
            sum(population == target for _, population in rows) != 10 for target in populations):
        raise ValueError("locked test roster must contain exactly ten samples from each superpopulation")
    for assignment, weights in WEIGHTS.items():
        per_population_quotas = {
            population: [10 * weight // sum(weights) for weight in weights]
            for population in populations
        }
        for population in populations:
            remainder = 10 - sum(per_population_quotas[population])
            for index in range(remainder):
                per_population_quotas[population][index] += 1
        result = []
        for population in populations:
            ranked = sorted((row for row in rows if row[1] == population), key=lambda row: (
                hashlib.sha256(
                    f"run1050-test-strata-v1|{assignment}|{population}|{row[0]}".encode()).hexdigest(),
                row[0],
            ))
            cursor = 0
            for site, quota in zip(SITES, per_population_quotas[population]):
                for sample, _ in ranked[cursor:cursor + quota]:
                    result.append({"sample_id": sample, "superpop": population, "assignment_id": assignment,
                                   "site_id": site, "strata_rule": "sha256_rank_within_superpop_weighted_v1"})
                cursor += quota
        path = output / f"{assignment}_test_strata.csv"
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("sample_id", "superpop", "assignment_id", "site_id", "strata_rule"))
            writer.writeheader()
            writer.writerows(result)
        print(f"{path}: {len(result)} evaluator-only records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
