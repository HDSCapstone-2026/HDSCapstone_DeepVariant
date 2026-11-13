#!/usr/bin/env python3
"""Record the fixed stage-35 roster and emit manifest-builder assignments.

The supplied roles/sites are preserved. With the normal policy it checks family
and close-relatedness separation. An explicit stage35-only waiver may instead
write NOT_AUDITED status without claiming that the roster is family-safe.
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
from federated_variant_calling.deepvariant_federated.config import canonical_config_hash, load_federated_config

MISSING = {"", "0", "NA", "N/A", "NONE", "NULL", ".", "FILL_ME", "TODO", "TBD"}
CLOSE_RELATIONSHIPS = {
    "first_degree", "second_degree", "1st_degree", "2nd_degree", "parent_child",
    "sibling", "half_sibling", "duplicate", "identical",
}
NONCLOSE_RELATIONSHIPS = {
    "unrelated", "third_degree", "3rd_degree", "distant", "not_close_relationship",
}
SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")


class UnionFind:
    def __init__(self, values: list[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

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


def write_table(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty assignment table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_waived_assignments(output: Path, provisional: list[dict[str, str]], config: dict,
                             role_targets: dict[str, int], provisional_path: Path) -> None:
    """Preserve the fixed roster while explicitly recording no family audit."""
    assignment_rows = []
    for row in provisional:
        sample = row["sample_id"]
        role = row["role"]
        site = "CENTRAL" if role == "server_eval_test" else row["site_id"]
        assignment_rows.append({
            "sample_id": sample,
            "individual_id": sample,
            "family_id": f"UNVERIFIED:{sample}",
            "father_id": "NONE",
            "mother_id": "NONE",
            "population": row["population"],
            "superpopulation": row["superpopulation"],
            "family_group_id": f"UNVERIFIED:{sample}",
            "cohort_partition": role,
            "cohort_role": role,
            "effective_split": "test" if role == "server_eval_test" else role,
            "site_id": site,
            "silo_id": "CENTRAL" if site == "CENTRAL" else f"silo_{site}",
            "family_leakage_check": "NOT_AUDITED",
            "assignment_seed": str(config["experiment"]["seed"]),
        })
    assignment_rows.sort(key=lambda row: row["sample_id"])
    write_table(output / "cohort_assignments.tsv", assignment_rows)
    with (output / "relatedness_audit.tsv").open("w", encoding="utf-8") as stream:
        stream.write("sample_id_1\tsample_id_2\trelationship\tstatus\n")
    site_role_counts = {
        site: {role: sum(row["site_id"] == site and row["cohort_role"] == role for row in assignment_rows)
               for role in ("train", "validation")}
        for site in SITES
    }
    diagnostics = {
        "status": "NOT_AUDITED",
        "relatedness_violation_count": None,
        "relatedness_pair_count": 0,
        "relatedness_coverage_complete": False,
        "family_audit_policy": "waived_unverified",
        "warning": "Family and close-relatedness separation was not checked; do not describe this roster as family-safe.",
        "protocol": config["experiment"]["id"],
        "roster_count": len(assignment_rows),
        "role_counts": role_targets,
        "site_role_counts": site_role_counts,
        "test_absent_from_client_assignments": not any(
            row["cohort_role"] == "server_eval_test" and row["site_id"] != "CENTRAL"
            for row in assignment_rows
        ),
        "assignment_sha256": sha256(output / "cohort_assignments.tsv"),
        "input_sha256": {"provisional_assignments": sha256(provisional_path)},
        "config_hash": canonical_config_hash(config),
    }
    (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provisional-assignments", type=Path, required=True,
                    help="committed stage35_population_enriched/cohort_assignments.provisional.csv")
    ap.add_argument("--metadata", type=Path,
                    help="audited TSV with sample_id, individual_id, family_id, father_id, mother_id, population, superpopulation")
    ap.add_argument("--relatedness", type=Path,
                    help="complete pair matrix: exactly one row for every pair, categorized relationship column")
    ap.add_argument("--skip-family-audit", action="store_true",
                    help="stage35 only: preserve fixed assignments and mark family status NOT_AUDITED; requires config waiver")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()

    output = args.output_dir.expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    diagnostics: dict = {"status": "FAILED", "relatedness_violation_count": 0}
    try:
        config = load_federated_config(args.config.expanduser().resolve(strict=True))
        if config["cohort"]["roster_size"] != 35:
            raise ValueError("stage35 assignment audit requires federation.stage35.yaml")
        role_targets = config["cohort"]["role_counts"]
        if role_targets != {"train": 25, "validation": 5, "server_eval_test": 5}:
            raise ValueError(f"stage35 role counts must be 25/5/5; got {role_targets}")

        provisional = read_table(args.provisional_assignments.expanduser().resolve(strict=True))
        pcols = {"sample_id", "population", "superpopulation", "role", "site_id"}
        if not provisional or pcols - set(provisional[0]):
            raise ValueError(f"provisional assignments need columns {sorted(pcols)}")
        if len(provisional) != 35 or len({row["sample_id"] for row in provisional}) != 35:
            raise ValueError("provisional assignment table must contain 35 unique sample IDs")
        provisional_by_sample = {row["sample_id"]: row for row in provisional}

        if any(row["role"] not in {"train", "validation", "server_eval_test"} for row in provisional):
            raise ValueError("provisional assignment roles must be train, validation, or server_eval_test")
        for row in provisional:
            if row["superpopulation"] not in SITES:
                raise ValueError(f"unsupported superpopulation for {row['sample_id']}: {row['superpopulation']!r}")
            if row["role"] in {"train", "validation"} and row["site_id"] != row["superpopulation"]:
                raise ValueError(f"{row['sample_id']} is not assigned to its matching superpopulation silo")
            if row["role"] == "server_eval_test" and row["site_id"]:
                raise ValueError(f"test sample {row['sample_id']} must not have a client site assignment")

        observed_counts = {role: sum(row["role"] == role for row in provisional)
                           for role in ("train", "validation", "server_eval_test")}
        if observed_counts != role_targets:
            raise ValueError(f"fixed assignments have role counts {observed_counts}, expected {role_targets}")
        for site in SITES:
            counts = {role: sum(row["role"] == role and row["site_id"] == site for row in provisional)
                      for role in ("train", "validation")}
            test_count = sum(row["role"] == "server_eval_test" and row["superpopulation"] == site for row in provisional)
            if counts != {"train": 5, "validation": 1} or test_count != 1:
                raise ValueError(f"{site} must have 5 train, 1 validation, and 1 central test person; found {counts}, test={test_count}")

        if args.skip_family_audit:
            if config["cohort"].get("family_audit_policy") != "waived_unverified":
                raise ValueError("--skip-family-audit requires cohort.family_audit_policy=waived_unverified")
            if args.metadata or args.relatedness:
                raise ValueError("omit --metadata and --relatedness when explicitly skipping the family audit")
            write_waived_assignments(output, provisional, config, role_targets,
                                     args.provisional_assignments.expanduser().resolve(strict=True))
            print(f"kept fixed 35 assignments; family/relatedness status NOT_AUDITED: {output}")
            return 0
        if not args.metadata or not args.relatedness:
            raise ValueError("--metadata and --relatedness are required unless --skip-family-audit is explicitly set")

        metadata_path = args.metadata.expanduser().resolve(strict=True)
        metadata = read_table(metadata_path)
        required = {"sample_id", "individual_id", "family_id", "father_id", "mother_id", "population", "superpopulation"}
        if not metadata or required - set(metadata[0]):
            raise ValueError(f"metadata requires columns {sorted(required)}")
        if len(metadata) != 35 or {row["sample_id"] for row in metadata} != set(provisional_by_sample):
            raise ValueError("metadata sample IDs must exactly match the 35 fixed assignment IDs")
        by_sample: dict[str, dict[str, str]] = {}
        aliases: dict[str, str] = {}
        for line_no, row in enumerate(metadata, 2):
            sample = row["sample_id"]
            individual = row["individual_id"]
            if not sample or sample in by_sample or individual.upper() in MISSING or individual in aliases:
                raise ValueError(f"metadata line {line_no}: blank or duplicate sample/individual ID")
            if row["family_id"].upper() in MISSING:
                raise ValueError(f"metadata line {line_no}: an audited family_id is required")
            if row["superpopulation"] not in SITES:
                raise ValueError(f"metadata line {line_no}: unsupported superpopulation {row['superpopulation']!r}")
            fixed = provisional_by_sample[sample]
            if (row["population"], row["superpopulation"]) != (fixed["population"], fixed["superpopulation"]):
                raise ValueError(f"metadata population assignment differs from the frozen roster for {sample}")
            if fixed["role"] in {"train", "validation"} and fixed["site_id"] != row["superpopulation"]:
                raise ValueError(f"{sample} is not assigned to its matching superpopulation silo")
            if fixed["role"] == "server_eval_test" and fixed["site_id"]:
                raise ValueError(f"test sample {sample} must not have a client site assignment")
            by_sample[sample] = row
            aliases[sample] = sample
            aliases[individual] = sample

        edge_path = args.relatedness.expanduser().resolve(strict=True)
        edges = read_table(edge_path)
        edge_columns = {"sample_id_1", "sample_id_2", "relationship"}
        if not edges or edge_columns - set(edges[0]):
            raise ValueError(f"relatedness matrix requires columns {sorted(edge_columns)}")
        expected_pairs = {(a, b) for i, a in enumerate(sorted(by_sample)) for b in sorted(by_sample)[i + 1:]}
        seen_pairs: set[tuple[str, str]] = set()
        uf = UnionFind(sorted(by_sample))
        families: dict[str, list[str]] = defaultdict(list)
        for sample, row in by_sample.items():
            families[row["family_id"]].append(sample)
        for members in families.values():
            for sample in members[1:]:
                uf.union(members[0], sample)
        for sample, row in by_sample.items():
            for parent_field in ("father_id", "mother_id"):
                parent = row[parent_field]
                parent_sample = aliases.get(parent) if parent.upper() not in MISSING else None
                if parent_sample:
                    uf.union(sample, parent_sample)

        relatedness_audit = []
        for line_no, edge in enumerate(edges, 2):
            left, right = edge["sample_id_1"], edge["sample_id_2"]
            if left not in by_sample or right not in by_sample or left == right:
                raise ValueError(f"relatedness line {line_no}: pair must name two distinct roster sample IDs")
            pair = tuple(sorted((left, right)))
            if pair in seen_pairs:
                raise ValueError(f"relatedness line {line_no}: duplicate pair {pair}")
            seen_pairs.add(pair)
            relation = edge["relationship"].strip().lower().replace(" ", "_").replace("-", "_")
            if relation in CLOSE_RELATIONSHIPS:
                uf.union(left, right)
                status = "USED"
            elif relation in NONCLOSE_RELATIONSHIPS:
                status = "NOT_CLOSE_RELATIONSHIP"
            else:
                raise ValueError(f"relatedness line {line_no}: unrecognized or missing relationship category {relation!r}")
            relatedness_audit.append({**edge, "status": status})
        if seen_pairs != expected_pairs:
            missing = len(expected_pairs - seen_pairs)
            raise ValueError(f"relatedness matrix must cover all {len(expected_pairs)} unique pairs; missing {missing}")

        components: dict[str, list[str]] = defaultdict(list)
        for sample in sorted(by_sample):
            components[uf.find(sample)].append(sample)
        assignment_rows = []
        family_rows = []
        for members in components.values():
            members.sort()
            group_id = "family_" + hashlib.sha256("|".join(members).encode()).hexdigest()[:16]
            roles = {provisional_by_sample[s]["role"] for s in members}
            sites = {provisional_by_sample[s]["site_id"] for s in members}
            if len(roles) != 1:
                raise ValueError(f"related family component crosses roles: {members}")
            role = next(iter(roles))
            if role != "server_eval_test" and len(sites) != 1:
                raise ValueError(f"related family component crosses client sites: {members}")
            if any(s in {"HG001", "NA12878"} or by_sample[s]["individual_id"] in {"HG001", "NA12878"} for s in members) and role != "server_eval_test":
                raise ValueError(f"HG001/NA12878 component must remain in server test or be excluded: {members}")
            site = "CENTRAL" if role == "server_eval_test" else next(iter(sites))
            pops = Counter(by_sample[s]["superpopulation"] for s in members)
            family_rows.append({"family_group_id": group_id, "members": members, "role": role, "site_id": site,
                                "superpopulation_counts": dict(pops)})
            for sample in members:
                row = by_sample[sample]
                assignment_rows.append({
                    "sample_id": sample, "individual_id": row["individual_id"], "family_id": row["family_id"],
                    "father_id": row["father_id"], "mother_id": row["mother_id"], "population": row["population"],
                    "superpopulation": row["superpopulation"], "family_group_id": group_id,
                    "cohort_partition": role, "cohort_role": role,
                    "effective_split": "test" if role == "server_eval_test" else role,
                    "site_id": site, "silo_id": "CENTRAL" if site == "CENTRAL" else f"silo_{site}",
                    "family_leakage_check": "PASS", "assignment_seed": str(config["experiment"]["seed"]),
                })
        assignment_rows.sort(key=lambda row: row["sample_id"])
        write_table(output / "cohort_assignments.tsv", assignment_rows)
        write_table(output / "relatedness_audit.tsv", relatedness_audit)
        site_role_counts = {
            site: {role: sum(row["site_id"] == site and row["cohort_role"] == role for row in assignment_rows)
                   for role in ("train", "validation")}
            for site in SITES
        }
        diagnostics = {
            "status": "PASS", "relatedness_violation_count": 0,
            "protocol": config["experiment"]["id"], "roster_count": 35,
            "role_counts": observed_counts, "site_role_counts": site_role_counts,
            "relatedness_pair_count": len(relatedness_audit), "relatedness_coverage_complete": True,
            "family_components_kept_within_role_and_site": True,
            "test_absent_from_client_assignments": not any(
                row["cohort_role"] == "server_eval_test" and row["site_id"] != "CENTRAL" for row in assignment_rows),
            "assignment_sha256": sha256(output / "cohort_assignments.tsv"),
            "input_sha256": {"provisional_assignments": sha256(args.provisional_assignments.resolve(strict=True)),
                             "metadata": sha256(metadata_path), "relatedness": sha256(edge_path)},
            "config_hash": canonical_config_hash(config), "family_components": family_rows,
        }
        (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        print(f"audited 35 fixed assignments and {len(relatedness_audit)} sample pairs: {output}")
        return 0
    except Exception as exc:
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
        (output / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        print(f"stage35 assignment audit failed; see {output / 'cohort_diagnostics.json'}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
