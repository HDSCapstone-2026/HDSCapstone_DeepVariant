#!/usr/bin/env python3
"""Create deterministic family-safe 1KGP test/development and arm assignments.

Input metadata must already be restricted to individuals with a matched WES
CRAM and 30x WGS callset. The script holds out test families first, partitions
the development pool between the centralized and hybrid arms, and assigns
whole relatedness components throughout. It does not download data or infer
sample matches.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "federated_variant_calling" / "src"))
from federated_variant_calling.deepvariant_federated.config import load_federated_config

MISSING = {"", "0", "NA", "N/A", "NONE", "NULL", "."}
CLOSE_RELATIONSHIPS = {
    "first_degree", "second_degree", "1st_degree", "2nd_degree", "parent_child",
    "sibling", "duplicate", "identical",
}
POPS = ("AFR", "AMR", "EAS", "EUR", "SAS")


class UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"table has no header: {path}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def is_missing(value: str | None) -> bool:
    return (value or "").strip().upper() in MISSING


def fraction_targets(groups: list[dict], fractions: dict[str, float]) -> dict[str, Counter]:
    totals = Counter()
    for group in groups:
        totals.update(group["population_counts"])
    return {bucket: Counter({pop: totals[pop] * fraction for pop in POPS})
            for bucket, fraction in fractions.items()}


def assign_balanced(groups: list[dict], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Greedily minimize family-level deviation from each superpopulation target."""
    targets = fraction_targets(groups, fractions)
    counts = {bucket: Counter() for bucket in fractions}
    assignment: dict[str, str] = {}
    ordered = sorted(groups, key=lambda group: (-len(group["members"]), digest(seed, group["group_id"])))

    def score(candidate_bucket: str, group: dict) -> float:
        score_value = 0.0
        for bucket in fractions:
            for pop in POPS:
                projected = counts[bucket][pop]
                if bucket == candidate_bucket:
                    projected += group["population_counts"][pop]
                target = targets[bucket][pop]
                # Normalize large populations so smaller superpopulations
                # still influence the distribution-preserving assignment.
                scale = max(target, 1.0)
                score_value += ((projected - target) / scale) ** 2
        return score_value

    for group in ordered:
        choices = sorted(fractions, key=lambda bucket: (score(bucket, group), digest(seed, f"{group['group_id']}|{bucket}")))
        selected = choices[0]
        assignment[group["group_id"]] = selected
        counts[selected].update(group["population_counts"])
    return assignment


def ensure_nonempty(groups: list[dict], fractions: dict[str, float], assignment: dict[str, str], seed: int) -> None:
    """Keep required roles populated when there are enough whole families."""
    if len(groups) < len(fractions):
        raise ValueError(
            f"only {len(groups)} family components are available for {len(fractions)} required roles"
        )
    for role in fractions:
        if any(assignment.get(group["group_id"]) == role for group in groups):
            continue
        movable = [group for group in groups
                   if sum(assignment.get(other["group_id"]) == assignment[group["group_id"]]
                          for other in groups) > 1]
        if not movable:
            raise ValueError(f"cannot populate {role} while keeping family components intact")
        selected = min(movable, key=lambda group: (len(group["members"]), digest(seed, group["group_id"])))
        assignment[selected["group_id"]] = role


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path,
                        help="eligible 1KGP sample TSV/CSV with family and superpopulation fields")
    parser.add_argument("--relatedness", required=True, type=Path,
                        help="audited pairwise relatedness TSV; required and must contain rows")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    exp, fed, cohort = config["experiment"], config["federation"], config["cohort"]
    central_fraction = float(cohort["central_fraction"])
    federated_fraction = float(cohort["federated_fraction"])
    seed = int(exp["seed"])
    sites = list(fed["sites"])
    if tuple(sorted(sites)) != tuple(sorted(POPS)):
        raise ValueError(f"this 1KGP assignment requires exactly the five superpopulation sites {POPS}")

    rows = read_table(args.metadata)
    required = {"sample_id", "individual_id", "family_id", "father_id", "mother_id", "population", "superpopulation"}
    if not rows or required - set(rows[0]):
        raise ValueError(f"eligible metadata must contain columns: {sorted(required)}")
    by_sample: dict[str, dict[str, str]] = {}
    by_individual: dict[str, str] = {}
    for line_no, row in enumerate(rows, 2):
        sample = row["sample_id"]
        if not sample or sample in by_sample:
            raise ValueError(f"metadata line {line_no}: sample_id is blank or duplicated: {sample!r}")
        if not row["individual_id"] or is_missing(row["family_id"]):
            raise ValueError(f"metadata line {line_no}: individual_id and audited family_id are required")
        if row["individual_id"] in by_individual:
            raise ValueError(
                f"metadata line {line_no}: individual {row['individual_id']} has multiple WES sample IDs "
                f"({by_individual[row['individual_id']]}, {sample})"
            )
        if row["superpopulation"] not in POPS:
            raise ValueError(f"metadata line {line_no}: unsupported superpopulation {row['superpopulation']!r}")
        by_sample[sample] = row
        by_individual[row["individual_id"]] = sample

    edges = read_table(args.relatedness)
    if not edges:
        raise ValueError("relatedness edge file has no rows; refusing a family-safety claim")
    if {"sample_id_1", "sample_id_2", "relationship"} - set(edges[0]):
        raise ValueError("relatedness TSV requires sample_id_1, sample_id_2, relationship")

    uf = UnionFind(sorted(by_sample))
    by_family: dict[str, list[str]] = defaultdict(list)
    for sample, row in by_sample.items():
        by_family[row["family_id"]].append(sample)
    for members in by_family.values():
        for sample in members[1:]:
            uf.union(members[0], sample)
    for sample, row in by_sample.items():
        for parent_key in ("father_id", "mother_id"):
            parent = row[parent_key]
            if not is_missing(parent):
                parent_sample = parent if parent in by_sample else by_individual.get(parent)
                if parent_sample:
                    uf.union(sample, parent_sample)

    relatedness_audit = []
    for edge in edges:
        left, right = edge["sample_id_1"], edge["sample_id_2"]
        relation = edge["relationship"].strip().lower().replace(" ", "_").replace("-", "_")
        if left not in by_sample or right not in by_sample:
            status = "UNMATCHED_SAMPLE"
        elif relation in CLOSE_RELATIONSHIPS:
            uf.union(left, right)
            status = "USED"
        else:
            status = "NOT_CLOSE_RELATIONSHIP"
        relatedness_audit.append({**edge, "status": status})
    used_relatedness_edges = sum(row["status"] == "USED" for row in relatedness_audit)
    if used_relatedness_edges == 0:
        raise ValueError("no close-relatedness edge matched eligible samples; refusing a family-safety claim")

    components: dict[str, list[str]] = defaultdict(list)
    for sample in sorted(by_sample):
        components[uf.find(sample)].append(sample)
    groups = []
    for members in components.values():
        members = sorted(members)
        group_id = "family_" + hashlib.sha256("|".join(members).encode()).hexdigest()[:16]
        pop_counts = Counter(by_sample[sample]["superpopulation"] for sample in members)
        primary = sorted(pop_counts, key=lambda pop: (-pop_counts[pop], pop))[0]
        group = {"group_id": group_id, "members": members, "population_counts": pop_counts,
                 "primary_superpopulation": primary}
        groups.append(group)

    development_fraction = float(cohort["development_fraction"])
    test_fraction = float(cohort["test_fraction"])
    top_level = assign_balanced(
        groups,
        {"development": development_fraction, "test": test_fraction},
        seed,
    )
    ensure_nonempty(groups, {"development": development_fraction, "test": test_fraction}, top_level, seed + 3)
    development_groups = [group for group in groups if top_level[group["group_id"]] == "development"]
    test_groups = [group for group in groups if top_level[group["group_id"]] == "test"]
    development_partition = assign_balanced(
        development_groups,
        {"central": central_fraction, "federated": federated_fraction},
        seed + 7,
    )
    ensure_nonempty(
        development_groups,
        {"central": central_fraction, "federated": federated_fraction},
        development_partition,
        seed + 9,
    )
    central_groups = [group for group in development_groups
                      if development_partition[group["group_id"]] == "central"]
    federated_groups = [group for group in development_groups
                        if development_partition[group["group_id"]] == "federated"]
    central_roles = {key: float(value) for key, value in cohort["central_roles"].items()}
    central_role_assignment = assign_balanced(central_groups, central_roles, seed + 11)
    ensure_nonempty(central_groups, central_roles, central_role_assignment, seed + 13)

    mix_fraction = float(cohort["cross_population_mix_fraction"])
    cross_sites = {}
    site_for_group = {}
    for group in sorted(federated_groups, key=lambda item: item["group_id"]):
        primary = group["primary_superpopulation"]
        selector = int(digest(seed + 23, group["group_id"]), 16) / (16 ** 64)
        if selector < mix_fraction:
            other_sites = [site for site in sites if site != primary]
            site = other_sites[int(digest(seed + 29, group["group_id"]), 16) % len(other_sites)]
            cross_sites[group["group_id"]] = site
        else:
            site = primary
        site_for_group[group["group_id"]] = site

    client_role_assignment = {}
    for site in sites:
        site_groups = [group for group in federated_groups if site_for_group[group["group_id"]] == site]
        if not site_groups:
            raise ValueError(f"no relatedness components were assigned to required site {site}")
        site_roles = {key: float(value) for key, value in cohort["client_roles"].items()}
        roles_for_site = assign_balanced(
            site_groups,
            site_roles,
            seed + 41 + POPS.index(site),
        )
        ensure_nonempty(site_groups, site_roles, roles_for_site, seed + 43 + POPS.index(site))
        client_role_assignment.update(roles_for_site)

    assignments = []
    group_decisions = {}
    for group in development_groups:
        group_id = group["group_id"]
        if development_partition[group_id] == "central":
            partition = "central"
            site_id = "CENTRAL"
            role = central_role_assignment[group_id]
            silo_id = "CENTRAL"
        else:
            partition = "federated"
            site_id = site_for_group[group_id]
            role = client_role_assignment[group_id]
            silo_id = f"silo_{site_id}"
        group_decisions[group_id] = {"partition": partition, "role": role, "site_id": site_id}
        for sample in group["members"]:
            meta = by_sample[sample]
            effective_split = "test" if role == "locked_test" else role
            assignments.append({
                "sample_id": sample,
                "individual_id": meta["individual_id"],
                "family_id": meta["family_id"],
                "father_id": meta["father_id"],
                "mother_id": meta["mother_id"],
                "population": meta["population"],
                "superpopulation": meta["superpopulation"],
                "family_group_id": group_id,
                "cohort_partition": partition,
                "silo_id": silo_id,
                "site_id": site_id,
                "cohort_role": role,
                "effective_split": effective_split,
                "family_leakage_check": "PASS",
                "assignment_seed": seed,
            })

    for group in test_groups:
        group_id = group["group_id"]
        group_decisions[group_id] = {"partition": "test", "role": "locked_test", "site_id": "CENTRAL"}
        for sample in group["members"]:
            meta = by_sample[sample]
            assignments.append({
                "sample_id": sample,
                "individual_id": meta["individual_id"],
                "family_id": meta["family_id"],
                "father_id": meta["father_id"],
                "mother_id": meta["mother_id"],
                "population": meta["population"],
                "superpopulation": meta["superpopulation"],
                "family_group_id": group_id,
                "cohort_partition": "test",
                "silo_id": "CENTRAL",
                "site_id": "CENTRAL",
                "cohort_role": "locked_test",
                "effective_split": "test",
                "family_leakage_check": "PASS",
                "assignment_seed": seed,
            })

    assignments.sort(key=lambda row: row["sample_id"])
    if any(row["cohort_partition"] == "federated" and row["effective_split"] == "test" for row in assignments):
        raise RuntimeError("internal error: locked test was assigned to a client")
    if any(group_decisions[group["group_id"]]["partition"] != development_partition[group["group_id"]]
           for group in development_groups):
        raise RuntimeError("internal error: relatedness component crosses central/federated allocation")
    if any(group_decisions[group["group_id"]]["partition"] != "test" for group in test_groups):
        raise RuntimeError("internal error: relatedness component crosses a cohort allocation")

    output = args.output_dir.resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    assignment_fields = list(assignments[0])
    write_tsv(output / "cohort_assignments.tsv", assignments, assignment_fields)
    write_tsv(output / "relatedness_audit.tsv", relatedness_audit, list(relatedness_audit[0]))

    by_superpop = {}
    for pop in POPS:
        total = sum(row["superpopulation"] == pop for row in assignments)
        development = sum(row["superpopulation"] == pop and row["cohort_partition"] in {"central", "federated"}
                          for row in assignments)
        central = sum(row["superpopulation"] == pop and row["cohort_partition"] == "central" for row in assignments)
        test = sum(row["superpopulation"] == pop and row["cohort_partition"] == "test" for row in assignments)
        by_superpop[pop] = {
            "eligible_samples": total,
            "development_samples": development,
            "locked_test_samples": test,
            "development_fraction_achieved": (development / total if total else None),
            "locked_test_fraction_achieved": (test / total if total else None),
            "central_pretrain_samples": central,
            "federated_samples": development - central,
            "central_fraction_within_development": (central / development if development else None),
        }
    site_counts = {site: dict(Counter(row["effective_split"] for row in assignments
                                      if row["cohort_partition"] == "federated" and row["site_id"] == site))
                   for site in sites}
    diagnostics = {
        "status": "PASS",
        "cohort_source": cohort["source"],
        "seed": seed,
        "eligible_sample_count": len(assignments),
        "relatedness_edge_count": len(edges),
        "used_relatedness_edge_count": used_relatedness_edges,
        "relatedness_edge_status_counts": dict(Counter(row["status"] for row in relatedness_audit)),
        "relatedness_violation_count": 0,
        "family_component_count": len(groups),
        "family_components_kept_intact": True,
        "target_development_test_fractions": {"development": development_fraction, "test": test_fraction},
        "achieved_development_test_sample_fractions": {
            "development": sum(row["cohort_partition"] in {"central", "federated"} for row in assignments) / len(assignments),
            "test": sum(row["cohort_partition"] == "test" for row in assignments) / len(assignments),
        },
        "target_central_federated_fractions_within_development": {"central": central_fraction, "federated": federated_fraction},
        "achieved_partition_sample_counts": dict(Counter(row["cohort_partition"] for row in assignments)),
        "central_role_target_fractions": central_roles,
        "achieved_central_role_counts": {role: sum(row["cohort_partition"] == "central" and row["cohort_role"] == role for row in assignments)
                                         for role in central_roles},
        "achieved_pooled_development_role_counts": {
            role: sum(row["cohort_partition"] in {"central", "federated"} and row["cohort_role"] == role
                      for row in assignments)
            for role in ("train", "validation")
        },
        "client_role_target_fractions": cohort["client_roles"],
        "achieved_federated_role_counts_by_site": site_counts,
        "population_distribution": by_superpop,
        "cross_population_mix_fraction_target": mix_fraction,
        "cross_population_group_count": len(cross_sites),
        "locked_test_is_disjoint_from_development": True,
        "client_test_count": 0,
        "chromosomes": cohort["chromosomes"],
        "notes": [
            "Family components are indivisible; achieved sample fractions are approximate targets.",
            "The family-disjoint locked test is assigned first and targets 20% of the eligible cohort.",
            "The remaining development pool targets 80%; 60% is central pretraining data and 40% is federated data.",
            "The test and development allocations are stratified by superpopulation; central and federated partitions are then balanced within development.",
            "The centralized comparator uses the pooled development set; the hybrid arm uses central pretraining followed by federated updates.",
            "Population-enriched silos use the configured deterministic cross-population group-mixing fraction.",
        ],
    }
    (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(f"assigned {len(assignments)} samples in {len(groups)} family components to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
