#!/usr/bin/env python3
"""Assign a frozen 70-person roster to family-safe 30/20/20 roles and silos.

The input roster must already contain audited, data-eligible WES/WGS matches.
This script never samples replacements, downloads data, or infers identity.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import load_federated_config

MISSING = {"", "0", "NA", "N/A", "NONE", "NULL", "."}
CLOSE_RELATIONSHIPS = {
    "first_degree", "second_degree", "1st_degree", "2nd_degree", "parent_child",
    "sibling", "duplicate", "identical",
}
POPS = ("AFR", "AMR", "EAS", "EUR", "SAS")
ROLES = ("train", "validation", "server_eval_test")


class UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_missing(value: str | None) -> bool:
    return (value or "").strip().upper() in MISSING


def tie(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()


def exact_subset(groups: list[dict], target: int, seed: int) -> list[dict] | None:
    """Find a deterministic whole-component subset with exactly target people."""
    ordered = sorted(groups, key=lambda group: tie(seed, group["group_id"]))
    paths: dict[int, tuple[str, ...]] = {0: ()}
    for group in ordered:
        size = len(group["members"])
        for subtotal, selected in list(paths.items())[::-1]:
            new_total = subtotal + size
            if new_total <= target and new_total not in paths:
                paths[new_total] = selected + (group["group_id"],)
        if target in paths:
            # Continue processing for deterministic population-agnostic tie order;
            # the first exact solution is sufficient for feasibility.
            break
    if target not in paths:
        return None
    selected_ids = set(paths[target])
    by_id = {group["group_id"]: group for group in groups}
    return [by_id[group_id] for group_id in paths[target]]


def assign_sites(groups: list[dict], sites: list[str], seed: int) -> tuple[dict[str, str], list[str]]:
    """Prefer each component's majority superpopulation and repair empty sites."""
    assigned: dict[str, str] = {}
    cross_population: list[str] = []
    for group in sorted(groups, key=lambda item: (-len(item["members"]), tie(seed, item["group_id"]))):
        preferred = group["primary_superpopulation"]
        if preferred not in sites:
            raise ValueError(f"unsupported primary superpopulation for {group['group_id']}: {preferred}")
        assigned[group["group_id"]] = preferred

    for empty_site in sites:
        if empty_site in assigned.values():
            continue
        donors = [group for group in groups
                  if sum(owner == assigned[group["group_id"]] for owner in assigned.values()) > 1]
        if not donors:
            raise ValueError(f"cannot populate site {empty_site} without splitting a family component")
        moved = min(donors, key=lambda group: (
            -group["population_counts"].get(empty_site, 0), len(group["members"]),
            tie(seed, group["group_id"]),
        ))
        assigned[moved["group_id"]] = empty_site
        if moved["primary_superpopulation"] != empty_site:
            cross_population.append(moved["group_id"])
    return assigned, cross_population


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path,
                        help="frozen 70-person eligible roster with family and superpopulation fields")
    parser.add_argument("--relatedness", required=True, type=Path,
                        help="audited pairwise relatedness TSV with sample_id_1, sample_id_2, relationship")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    output = args.output_dir.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    metadata_path = args.metadata.expanduser().resolve(strict=True)
    relatedness_path = args.relatedness.expanduser().resolve(strict=True)
    diagnostics: dict = {"status": "FAILED", "excluded_ids": [], "assignment_sha256": None}
    try:
        config = load_federated_config(args.config.expanduser().resolve(strict=True))
        exp, fed, cohort = config["experiment"], config["federation"], config["cohort"]
        sites = list(fed["sites"])
        if tuple(sorted(sites)) != tuple(sorted(POPS)):
            raise ValueError(f"this 1KGP protocol requires exactly the five sites {POPS}")

        metadata = read_table(metadata_path)
        required = {"sample_id", "individual_id", "family_id", "father_id", "mother_id", "population", "superpopulation"}
        if not metadata or required - set(metadata[0]):
            raise ValueError(f"eligible metadata must contain columns: {sorted(required)}")
        expected_roster = int(cohort["roster_size"])
        if len(metadata) != expected_roster:
            raise ValueError(f"frozen eligible roster must contain exactly {expected_roster} people; found {len(metadata)}")

        by_sample: dict[str, dict[str, str]] = {}
        by_identifier: dict[str, str] = {}
        for line_no, row in enumerate(metadata, 2):
            sample, individual = row["sample_id"], row["individual_id"]
            if not sample or sample in by_sample or not individual:
                raise ValueError(f"metadata line {line_no}: sample or individual ID is blank/duplicated")
            if individual in by_identifier:
                raise ValueError(f"metadata line {line_no}: individual {individual} has more than one WES sample")
            if is_missing(row["family_id"]):
                raise ValueError(f"metadata line {line_no}: audited family_id is required")
            if row["superpopulation"] not in POPS:
                raise ValueError(f"metadata line {line_no}: unsupported superpopulation {row['superpopulation']!r}")
            by_sample[sample] = row
            by_identifier[individual] = sample
        alias_to_sample = {**by_sample, **by_identifier}

        edges = read_table(relatedness_path)
        if not edges or {"sample_id_1", "sample_id_2", "relationship"} - set(edges[0]):
            raise ValueError("relatedness edge file must be nonempty and include sample_id_1, sample_id_2, relationship")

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
                parent_sample = alias_to_sample.get(parent) if not is_missing(parent) else None
                if parent_sample:
                    uf.union(sample, parent_sample)

        relatedness_audit = []
        used_edges = 0
        for edge in edges:
            left = alias_to_sample.get(edge["sample_id_1"])
            right = alias_to_sample.get(edge["sample_id_2"])
            relation = edge["relationship"].lower().replace(" ", "_").replace("-", "_")
            if left is None or right is None:
                status = "UNMATCHED_SAMPLE"
            elif relation not in CLOSE_RELATIONSHIPS:
                status = "NOT_CLOSE_RELATIONSHIP"
            else:
                uf.union(left, right)
                used_edges += 1
                status = "USED"
            relatedness_audit.append({**edge, "status": status})
        if not used_edges:
            raise ValueError("no close-relatedness edge matched the frozen roster; refusing family-safety claim")

        components: dict[str, list[str]] = defaultdict(list)
        for sample in sorted(by_sample):
            components[uf.find(sample)].append(sample)
        groups = []
        for members in components.values():
            members = sorted(members)
            group_id = "family_" + hashlib.sha256("|".join(members).encode()).hexdigest()[:16]
            counts = Counter(by_sample[sample]["superpopulation"] for sample in members)
            primary = min(counts, key=lambda pop: (-counts[pop], pop))
            special = any(
                value.strip().upper() in {"HG001", "NA12878"}
                for sample in members for value in (sample, by_sample[sample]["individual_id"])
            )
            groups.append({"group_id": group_id, "members": members,
                           "population_counts": counts, "primary_superpopulation": primary,
                           "contains_hg001": special})

        targets = cohort["role_counts"]
        test_groups = [group for group in groups if group["contains_hg001"]]
        forced_test_n = sum(len(group["members"]) for group in test_groups)
        if forced_test_n > targets["server_eval_test"]:
            raise ValueError(
                f"HG001/NA12878 relatedness component(s) contain {forced_test_n} people, exceeding the "
                f"{targets['server_eval_test']}-person test role; exclude the entire component and select "
                "documented replacements before freezing a new 70-person roster"
            )
        remaining_groups = [group for group in groups if not group["contains_hg001"]]
        need_test = targets["server_eval_test"] - forced_test_n
        selected_test = exact_subset(remaining_groups, need_test, int(exp["seed"]) + 1)
        if selected_test is None:
            raise ValueError(
                f"cannot fill server_eval_test to exactly {targets['server_eval_test']} people with whole "
                "relatedness components; exclude an infeasible component and select documented replacements "
                "before freezing a new 70-person roster"
            )
        test_ids = {group["group_id"] for group in test_groups + selected_test}
        development = [group for group in groups if group["group_id"] not in test_ids]
        validation_groups = exact_subset(development, targets["validation"], int(exp["seed"]) + 2)
        if validation_groups is None:
            raise ValueError("cannot assign exactly 20 validation people without splitting a relatedness component")
        validation_ids = {group["group_id"] for group in validation_groups}
        train_groups = [group for group in development if group["group_id"] not in validation_ids]
        role_groups = {
            "train": train_groups,
            "validation": validation_groups,
            "server_eval_test": [group for group in groups if group["group_id"] in test_ids],
        }
        achieved = {role: sum(len(group["members"]) for group in role_groups[role]) for role in ROLES}
        if achieved != targets:
            raise ValueError(f"family-safe role allocation did not meet exact counts: {achieved}; expected {targets}")

        site_for_group: dict[str, str] = {}
        cross_population_groups: list[str] = []
        for role in ("train", "validation"):
            assigned, cross = assign_sites(role_groups[role], sites, int(exp["seed"]) + ROLES.index(role) + 10)
            site_for_group.update(assigned)
            cross_population_groups.extend(cross)

        assignments = []
        for role in ROLES:
            for group in role_groups[role]:
                site = "CENTRAL" if role == "server_eval_test" else site_for_group[group["group_id"]]
                for sample in group["members"]:
                    row = by_sample[sample]
                    assignments.append({
                        "sample_id": sample, "individual_id": row["individual_id"],
                        "family_id": row["family_id"], "father_id": row["father_id"],
                        "mother_id": row["mother_id"], "population": row["population"],
                        "superpopulation": row["superpopulation"], "family_group_id": group["group_id"],
                        "cohort_partition": role, "cohort_role": role,
                        "effective_split": "test" if role == "server_eval_test" else role,
                        "site_id": site, "silo_id": "CENTRAL" if role == "server_eval_test" else f"silo_{site}",
                        "family_leakage_check": "PASS", "assignment_seed": exp["seed"],
                    })
        assignments.sort(key=lambda item: item["sample_id"])
        if len({row["sample_id"] for row in assignments}) != expected_roster:
            raise RuntimeError("internal error: assignment lost or duplicated roster samples")
        client_ids = {row["sample_id"] for row in assignments if row["cohort_role"] in {"train", "validation"}}
        test_sample_ids = {row["sample_id"] for row in assignments if row["cohort_role"] == "server_eval_test"}
        if client_ids & test_sample_ids:
            raise RuntimeError("internal error: test sample leaked into client role")

        assignment_path = output / "cohort_assignments.tsv"
        write_tsv(assignment_path, assignments, list(assignments[0]))
        write_tsv(output / "relatedness_audit.tsv", relatedness_audit, list(relatedness_audit[0]))
        role_by_pop = {
            role: {pop: sum(row["cohort_role"] == role and row["superpopulation"] == pop for row in assignments)
                   for pop in POPS}
            for role in ROLES
        }
        site_role_counts = {
            site: {role: sum(row["site_id"] == site and row["cohort_role"] == role for row in assignments)
                   for role in ("train", "validation")}
            for site in sites
        }
        diagnostics = {
            "status": "PASS", "protocol": "1kgp_wes_central_vs_fedprox_30_20_20_v1",
            "roster_count": expected_roster, "role_targets": targets, "achieved_role_counts": achieved,
            "role_counts_by_superpopulation": role_by_pop, "client_role_counts_by_site": site_role_counts,
            "family_component_count": len(groups), "family_components_kept_intact": True,
            "relatedness_edge_count": len(edges), "used_close_relatedness_edge_count": used_edges,
            "relatedness_edge_status_counts": dict(Counter(row["status"] for row in relatedness_audit)),
            "cross_population_groups": sorted(set(cross_population_groups)),
            "hg001_component_reserved_for_test": [group["group_id"] for group in test_groups],
            "excluded_ids": [], "test_absent_from_client_assignments": not bool(client_ids & test_sample_ids),
            "supported_contigs": cohort["supported_contigs"],
            "family_components": [{"family_group_id": group["group_id"], "members": group["members"],
                                   "population_counts": dict(group["population_counts"]),
                                   "role": next(role for role in ROLES if group in role_groups[role]),
                                   "site_id": "CENTRAL" if group["group_id"] in test_ids else site_for_group[group["group_id"]]}
                                  for group in sorted(groups, key=lambda item: item["group_id"])],
            "input_sha256": {"metadata": sha256_file(metadata_path), "relatedness": sha256_file(relatedness_path)},
            "assignment_sha256": sha256_file(assignment_path),
            "notes": [
                "Input must be a frozen 70-person eligible roster; no replacement selection occurs here.",
                "HG001/NA12878 and its full connected relatedness component are reserved for test when feasible.",
                "Train and validation components are assigned to their majority superpopulation site; sparse sites may receive a documented cross-population component.",
                "The central and federated arms use the same train and validation individuals.",
            ],
        }
        (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        print(f"assigned exact 30/20/20 roles for {expected_roster} people to {output}")
        return 0
    except Exception as exc:
        diagnostics.update({"error": f"{type(exc).__name__}: {exc}"})
        diagnostics["input_sha256"] = {
            "metadata": sha256_file(metadata_path), "relatedness": sha256_file(relatedness_path),
        }
        (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        print(f"cohort assignment failed; diagnostics written to {output / 'cohort_diagnostics.json'}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
