#!/usr/bin/env python3
"""Build deterministic, family/relatedness-safe population-enriched silos."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

NA = "NA"


def read_tsv(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle, delimiter="\t")]


def write_tsv(path: Path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, NA) if row.get(column, NA) not in {None, ""} else NA for column in columns})

SUPERPOPS = {"AFR", "AMR", "EAS", "EUR", "SAS"}
ROLES = {"train_validation_test", "validation_test_only", "benchmark_test_only", "eda_only"}
METRICS = ("total_variants", "snv_count", "snvs", "insertion_count", "insertions", "deletion_count", "deletions", "multiallelic_sites", "het_count", "heterozygous_calls", "hom_alt_count", "homozygous_alt_calls", "titv", "ti_tv", "call_rate", "missing_genotype_rate", "mean_depth", "callable_bases", "callable_fraction", "duplicate_rate", "insert_size")


class UnionFind:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def value(row, *keys, default=NA):
    for key in keys:
        if row.get(key, "").strip() not in {"", ".", NA}:
            return row[key].strip()
    return default


def number(text):
    try:
        return float(text) if text not in {"", ".", NA} else None
    except (TypeError, ValueError):
        return None


def digest_fraction(seed, group, namespace="population-split-v1"):
    payload = json.dumps([namespace, str(seed), group], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest, int(digest, 16)


def choose_split(digest_integer, validation_fraction, test_fraction):
    denominator = 2 ** 256
    test_cut = Fraction(str(test_fraction))
    validation_cut = test_cut + Fraction(str(validation_fraction))
    if digest_integer * test_cut.denominator < denominator * test_cut.numerator:
        return "test"
    if digest_integer * validation_cut.denominator < denominator * validation_cut.numerator:
        return "validation"
    return "train"


def choose_silo(superpopulation, digest_integer, cross_population_fraction):
    """Keep most groups in their population silo, with deterministic mixing."""
    if superpopulation == "MIXED" or cross_population_fraction == 0:
        return superpopulation

    denominator = 2 ** 256
    threshold = Fraction(str(1.0 - cross_population_fraction))
    if digest_integer * threshold.denominator < denominator * threshold.numerator:
        return superpopulation

    alternatives = sorted(SUPERPOPS - {superpopulation})
    remainder = digest_integer - int(denominator * threshold)
    mixing_range = denominator - int(denominator * threshold)
    index = min(len(alternatives) - 1, (remainder * len(alternatives)) // mixing_range)
    return alternatives[index]


def metric_summary(rows, metric):
    values = []
    for row in rows:
        parsed = number(row.get(metric, ""))
        if parsed is not None:
            values.append(parsed)
    if not values:
        return {"mean": NA, "median": NA, "missing": len(rows)}
    return {"mean": f"{statistics.mean(values):.6g}", "median": f"{statistics.median(values):.6g}", "missing": len(rows) - len(values)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--family", type=Path)
    ap.add_argument("--relatedness", type=Path)
    ap.add_argument("--sample-metrics", type=Path)
    ap.add_argument("--population-metrics", type=Path)
    ap.add_argument("--output", type=Path, default=Path("workflows/deepvariant_federated/flower_app/outputs/population_silo_assignments.tsv"))
    ap.add_argument("--summary-output", type=Path, default=Path("workflows/deepvariant_federated/flower_app/outputs/population_silo_summary.tsv"))
    ap.add_argument("--relatedness-audit-output", type=Path, default=Path("workflows/deepvariant_federated/flower_app/outputs/relatedness_audit.tsv"))
    ap.add_argument("--diagnostics-output", type=Path, default=Path("workflows/deepvariant_federated/flower_app/outputs/population_silo_diagnostics.json"))
    ap.add_argument("--seed", type=int, default=20261007)
    ap.add_argument("--validation-fraction", type=float, default=0.10)
    ap.add_argument("--test-fraction", type=float, default=0.20)
    ap.add_argument(
        "--cross-population-fraction",
        type=float,
        default=0.20,
        help="fraction of assignment groups mixed into another population silo (default: 0.20)",
    )
    ap.add_argument("--default-data-role", choices=sorted(ROLES), default=None)
    ap.add_argument(
        "--override-data-role",
        choices=sorted(ROLES),
        default=None,
        help="explicitly replace every manifest data_role (for example, promote an EDA-only cohort)",
    )
    ap.add_argument("--allow-mixed-families", action="store_true")
    args = ap.parse_args()
    if args.validation_fraction <= 0 or args.test_fraction <= 0 or args.validation_fraction + args.test_fraction >= 1:
        raise ValueError("validation and test fractions must be positive and sum to less than 1")
    if args.cross_population_fraction < 0 or args.cross_population_fraction >= 1:
        raise ValueError("cross-population fraction must be >= 0 and < 1")

    rows = read_tsv(args.manifest)
    if not rows:
        raise ValueError(f"manifest is empty: {args.manifest}")
    sample_ids = [row.get("sample_id", "").strip() for row in rows]
    if not all(sample_ids) or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id must be nonempty and unique")
    by_id = {row["sample_id"]: row for row in rows}
    if args.family:
        family_rows = read_tsv(args.family)
        seen_family_ids = set()
        for family_row in family_rows:
            sample_id = value(family_row, "sample_id", default=NA)
            if sample_id in seen_family_ids:
                raise ValueError(f"duplicate family row: {sample_id}")
            seen_family_ids.add(sample_id)
            if sample_id in by_id:
                by_id[sample_id].update({key: val for key, val in family_row.items() if key != "sample_id" and val not in {"", NA}})
    role_inferred = False
    for row in rows:
        pop = value(row, "superpopulation")
        if pop not in SUPERPOPS:
            raise ValueError(f"sample {row['sample_id']} has unknown superpopulation: {pop}")
        role = args.override_data_role or value(row, "data_role", default=args.default_data_role or NA)
        if role == NA:
            raise ValueError("manifest requires data_role; pass --default-data-role for a documented legacy manifest")
        if role not in ROLES:
            raise ValueError(f"sample {row['sample_id']} has invalid data_role: {role}")
        if not row.get("data_role", "").strip():
            role_inferred = True
        row["_role"], row["_pop"] = role, pop
        cohort = value(row, "cohort", default="UNKNOWN")
        family = value(row, "family_id", default=NA)
        row["_family_key"] = f"{cohort}:{family}" if family != NA else f"singleton:{row['sample_id']}"
        row["_family_metadata_missing"] = family == NA

    uf = UnionFind(sample_ids)
    family_members = defaultdict(list)
    for row in rows:
        family_members[row["_family_key"]].append(row["sample_id"])
    for members in family_members.values():
        for member in members[1:]:
            uf.union(members[0], member)
    for row in rows:
        for parent_key in ("father_id", "mother_id"):
            parent = value(row, parent_key, default=NA)
            if parent in by_id:
                uf.union(row["sample_id"], parent)

    related_edges = []
    if args.relatedness:
        for edge in read_tsv(args.relatedness):
            left = value(edge, "sample_id_1", "sample1", default=NA)
            right = value(edge, "sample_id_2", "sample2", default=NA)
            if left not in by_id or right not in by_id:
                related_edges.append({**edge, "status": "UNMATCHED_SAMPLE"})
                continue
            relationship = value(edge, "relationship", default="not_reported").lower()
            if relationship in {"first_degree", "second_degree", "parent_child", "sibling", "duplicate", "identical"}:
                uf.union(left, right)
            related_edges.append({**edge, "status": "USED"})

    components = defaultdict(list)
    for sample_id in sample_ids:
        components[uf.find(sample_id)].append(sample_id)
    component_id = {}
    for members in components.values():
        ordered = sorted(members)
        component_id[ordered[0]] = "group_" + hashlib.sha256("|".join(ordered).encode()).hexdigest()[:16]
    for row in rows:
        row["_group"] = component_id[sorted(components[uf.find(row['sample_id'])])[0]]
    groups = defaultdict(list)
    for row in rows:
        groups[row["_group"]].append(row)

    mixed_groups = {}
    for group, members in groups.items():
        pops = sorted({row["_pop"] for row in members})
        if len(pops) > 1:
            mixed_groups[group] = pops
    if mixed_groups and not args.allow_mixed_families:
        examples = ", ".join(f"{key}={pops}" for key, pops in list(mixed_groups.items())[:5])
        raise ValueError("assignment groups cross superpopulations; resolve or pass --allow-mixed-families: " + examples)

    metrics, unmatched_metrics = {}, []
    if args.sample_metrics:
        for metric_row in read_tsv(args.sample_metrics):
            sample_id = value(metric_row, "sample_id", default=NA)
            if sample_id in metrics:
                raise ValueError(f"duplicate sample metric row: {sample_id}")
            if sample_id not in by_id:
                unmatched_metrics.append(sample_id)
            else:
                metrics[sample_id] = metric_row
    population_metrics = {}
    if args.population_metrics:
        for metric_row in read_tsv(args.population_metrics):
            pop = value(metric_row, "superpopulation", "population", default=NA)
            if pop != NA:
                population_metrics[pop] = metric_row

    assignments, group_records = [], {}
    for group, members in sorted(groups.items()):
        pops = sorted({row["_pop"] for row in members})
        pop = pops[0] if len(pops) == 1 else "MIXED"
        roles = {row["_role"] for row in members}
        digest, digest_integer = digest_fraction(args.seed, group)
        silo_digest, silo_digest_integer = digest_fraction(args.seed, group, "population-silo-v1")
        reserved = choose_split(digest_integer, args.validation_fraction, args.test_fraction)
        assigned_pop = choose_silo(pop, silo_digest_integer, args.cross_population_fraction)
        primary_silo = f"silo_{pop}"
        silo = f"silo_{assigned_pop}"
        silo_reason = "primary_population" if assigned_pop == pop else "cross_population_mixing"
        if "benchmark_test_only" in roles:
            effective, reason = "test", "role_override:benchmark_test_only"
        elif "eda_only" in roles:
            effective, reason = "eda_only", "role_override:eda_only"
        elif "validation_test_only" in roles and reserved == "train":
            effective, reason = "unused_reserved_train", "role_override:validation_test_only"
        else:
            effective, reason = reserved, "hash"
        group_records[group] = {"silo": silo, "primary_silo": primary_silo, "reserved": reserved, "effective": effective, "hash": digest, "silo_hash": silo_digest, "reason": reason, "silo_reason": silo_reason}
        for member in members:
            row = member
            assignments.append({"sample_id": row["sample_id"], "cohort": value(row, "cohort"), "population": value(row, "population"), "superpopulation": row["_pop"], "family_id": value(row, "family_id"), "assignment_group_id": group, "silo_id": silo, "primary_silo_id": primary_silo, "silo_assignment_reason": silo_reason, "data_role": row["_role"], "reserved_split": reserved, "effective_split": effective, "split_reason": reason, "exclusion_reason": row["_role"] if row["_role"] in {"eda_only", "benchmark_test_only", "validation_test_only"} else "", "assignment_hash": digest, "silo_assignment_hash": silo_digest, "assignment_seed": args.seed, "family_metadata_missing": str(row["_family_metadata_missing"]).lower(), "family_leakage_check": "PASS"})

    assignment_by_id = {row["sample_id"]: row for row in assignments}
    audit = []
    for edge in related_edges:
        left = value(edge, "sample_id_1", "sample1", default=NA)
        right = value(edge, "sample_id_2", "sample2", default=NA)
        one, two = assignment_by_id.get(left), assignment_by_id.get(right)
        status = edge.get("status", "UNMATCHED_SAMPLE")
        if one and two and status == "USED":
            status = "PASS" if one["silo_id"] == two["silo_id"] and one["effective_split"] == two["effective_split"] else "VIOLATION"
        audit.append({"sample_id_1": left, "sample_id_2": right, "relationship": value(edge, "relationship", default=NA), "silo_1": one["silo_id"] if one else NA, "silo_2": two["silo_id"] if two else NA, "split_1": one["effective_split"] if one else NA, "split_2": two["effective_split"] if two else NA, "status": status})

    summary, by_silo_split = [], defaultdict(list)
    for assignment in assignments:
        by_silo_split[(assignment["silo_id"], assignment["effective_split"])].append(assignment)
    for (site, split), members in sorted(by_silo_split.items()):
        populations = sorted({member["superpopulation"] for member in members})
        pop = populations[0] if len(populations) == 1 else "MIXED"
        joined = [{**by_id[member["sample_id"]], **metrics.get(member["sample_id"], {})} for member in members]
        result = {"silo_id": site, "superpopulation": pop, "effective_split": split, "sample_count": len(members), "assignment_group_count": len({member["assignment_group_id"] for member in members}), "male_count": sum(value(row, "sex") in {"male", "M", "1"} for row in joined), "female_count": sum(value(row, "sex") in {"female", "F", "2"} for row in joined), "family_metadata_missing_count": sum(row.get("_family_metadata_missing") is True for row in joined), "has_callable_region_count": sum(row.get("has_callable_region") == "true" for row in joined), "has_truth_count": sum(row.get("has_truth") == "true" for row in joined)}
        for metric in METRICS:
            stats = metric_summary(joined, metric)
            result[f"mean_{metric}"], result[f"median_{metric}"], result[f"missing_{metric}"] = stats["mean"], stats["median"], stats["missing"]
        for key, metric_value in population_metrics.get(pop, {}).items():
            if key not in {"population", "superpopulation"}:
                result[f"population_{key}"] = metric_value
        summary.append(result)

    write_tsv(args.output, assignments, ["sample_id", "cohort", "population", "superpopulation", "family_id", "assignment_group_id", "silo_id", "primary_silo_id", "silo_assignment_reason", "data_role", "reserved_split", "effective_split", "split_reason", "exclusion_reason", "assignment_hash", "silo_assignment_hash", "assignment_seed", "family_metadata_missing", "family_leakage_check"])
    write_tsv(args.relatedness_audit_output, audit, ["sample_id_1", "sample_id_2", "relationship", "silo_1", "silo_2", "split_1", "split_2", "status"])
    write_tsv(args.summary_output, summary, list(summary[0]) if summary else ["silo_id", "superpopulation", "effective_split"])
    violations = [row for row in audit if row["status"] == "VIOLATION"]
    diagnostics = {"status": "FAIL" if violations else "PASS", "manifest": str(args.manifest), "sample_count": len(rows), "assignment_group_count": len(groups), "silo_count": len({row["silo_id"] for row in assignments}), "seed": args.seed, "validation_fraction": args.validation_fraction, "test_fraction": args.test_fraction, "cross_population_fraction": args.cross_population_fraction, "role_inferred": role_inferred, "data_role_override": args.override_data_role, "mixed_group_count": len(mixed_groups), "mixed_group_examples": dict(list(mixed_groups.items())[:10]), "unmatched_metric_rows": unmatched_metrics, "relatedness_edge_count": len(related_edges), "relatedness_violation_count": len(violations), "criteria": {"population_enriched": "each group stays in its primary superpopulation silo with deterministic cross-population mixing", "family_integrity": "assignment groups remain within one silo and one effective split", "hash": "population-split-v1 and population-silo-v1 SHA-256 exact rational thresholds", "role_overrides": "benchmark_test_only=test, eda_only=eda_only, validation_test_only=train hash is unused_reserved_train; --override-data-role intentionally replaces input roles", "metrics": "per-sample metrics are diagnostics and do not move samples between silos"}}
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_output.write_text(json.dumps(diagnostics, indent=2) + "\n")
    if violations:
        raise SystemExit(f"relatedness audit failed: {len(violations)} violations")
    print(f"samples={len(rows)} groups={len(groups)} silos={len({row['silo_id'] for row in assignments})} assignments={args.output}")


if __name__ == "__main__":
    main()
