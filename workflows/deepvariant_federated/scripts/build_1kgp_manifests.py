#!/usr/bin/env python3
"""Build optional pooled, site-local, and locked-test manifests from separate inventories.

Each inventory contains paths staged under exactly one allocation root. The
builder refuses shared path-bearing inventories and checks sample/region set
equality across the central and client copies.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")
ROOT_OWNERS = {"central": "CENTRAL_BASELINE", "test": "SERVER_EVAL"}
INVENTORY_COLUMNS = {
    "sample_id", "region", "data_source_id", "reference_build", "capture_kit",
    "target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
    "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
    "truth_vcf_index_sha256", "confident_bed_sha256",
}
PATH_COLUMNS = ("target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed")
CHECKSUM_COLUMNS = {
    "target_bed": "target_bed_sha256", "cram_path": "cram_sha256",
    "cram_index_path": "cram_index_sha256", "truth_vcf": "truth_vcf_sha256",
    "truth_vcf_index": "truth_vcf_index_sha256", "confident_bed": "confident_bed_sha256",
}
OUTPUT_FIELDS = [
    "sample_id", "individual_id", "family_id", "site_id", "region", "split", "data_source_id",
    "reference_build", "capture_kit", "target_bed", "cram_path", "cram_index_path",
    "truth_vcf", "truth_vcf_index", "confident_bed", "target_bed_sha256", "cram_sha256",
    "cram_index_sha256", "truth_vcf_sha256", "truth_vcf_index_sha256", "confident_bed_sha256",
]


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"table has no header: {path}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
        return True
    except (OSError, ValueError):
        return False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory_rows(path: Path, root: Path, label: str) -> list[dict[str, str]]:
    rows = read_table(path)
    if not rows or INVENTORY_COLUMNS - set(rows[0]):
        raise ValueError(f"{label} inventory requires columns: {sorted(INVENTORY_COLUMNS)}")
    seen: set[tuple[str, str]] = set()
    checksum_cache: dict[Path, str] = {}
    for line_no, row in enumerate(rows, 2):
        key = (row["sample_id"], row["region"])
        if not all(key) or key in seen:
            raise ValueError(f"{label} inventory line {line_no}: blank or duplicate sample-region {key}")
        seen.add(key)
        for column in INVENTORY_COLUMNS:
            if not row.get(column):
                raise ValueError(f"{label} inventory line {line_no}: {column} is required")
        for column in PATH_COLUMNS:
            candidate = Path(row[column]).expanduser()
            if not candidate.is_absolute():
                raise ValueError(f"{label} inventory line {line_no}: {column} must be an absolute staged path")
            if not within(candidate, root) or not candidate.is_file():
                raise ValueError(f"{label} inventory line {line_no}: {column} is missing or outside {root}")
            expected_hash = row.get(CHECKSUM_COLUMNS[column], "").lower()
            if len(expected_hash) != 64 or any(char not in "0123456789abcdef" for char in expected_hash):
                raise ValueError(f"{label} inventory line {line_no}: {CHECKSUM_COLUMNS[column]} must be a SHA-256 digest")
            if candidate not in checksum_cache:
                checksum_cache[candidate] = sha256(candidate)
            if checksum_cache[candidate] != expected_hash:
                raise ValueError(f"{label} inventory line {line_no}: checksum mismatch for {column}: {candidate}")
    return rows


def write_manifest(path: Path, rows: list[dict[str, str]], root: Path) -> None:
    allowed_root = root.expanduser().resolve(strict=True)
    if not path.parent.resolve(strict=False).is_relative_to(allowed_root):
        raise ValueError(f"manifest output escapes its owner root: {path} outside {allowed_root}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    os.chmod(path.parent, 0o2750)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["sample_id"], row["region"])))
    # Staged roots must use a dedicated owning group for the intended reader
    # (central baseline, one site, or server evaluation); never expose manifests
    # to all users of a shared filesystem.
    os.chmod(path, 0o440)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assignments", required=True, type=Path)
    ap.add_argument("--storage-input-roots", required=True, type=Path,
                    help="JSON map with SERVER_EVAL and one root per site; CENTRAL_BASELINE is optional")
    ap.add_argument("--central-inventory", type=Path,
                    help="optional pooled sample-region inventory staged under CENTRAL_BASELINE")
    ap.add_argument("--site-inventory-dir", required=True, type=Path,
                    help="contains one path-bearing TSV per site: AFR.tsv, AMR.tsv, EAS.tsv, EUR.tsv, SAS.tsv")
    ap.add_argument("--test-inventory", required=True, type=Path,
                    help="locked-test sample-region rows whose paths are staged under SERVER_EVAL")
    ap.add_argument("--config", type=Path,
                    default=Path(__file__).resolve().parents[1] / "config" / "federation.yaml",
                    help="validated federation config defining cohort role counts")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
    from federated_variant_calling.deepvariant_federated.config import load_federated_config
    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    role_counts = config["cohort"]["role_counts"]
    expected_roster = int(config["cohort"]["roster_size"])
    expected_family_status = ("NOT_AUDITED" if config["cohort"]["family_audit_policy"] == "waived_unverified"
                              else "PASS")

    assignments = read_table(args.assignments.expanduser().resolve(strict=True))
    required = {"sample_id", "individual_id", "family_id", "site_id", "cohort_role", "effective_split", "family_leakage_check"}
    if not assignments or required - set(assignments[0]):
        raise ValueError(f"assignment table requires columns: {sorted(required)}")
    by_sample = {row["sample_id"]: row for row in assignments}
    if len(by_sample) != len(assignments) or len(assignments) != expected_roster:
        raise ValueError(f"assignments must contain exactly {expected_roster} unique samples")
    if {row["cohort_role"] for row in assignments} - {"train", "validation", "server_eval_test"}:
        raise ValueError("assignment roles must be train, validation, or server_eval_test")
    expected_counts = {role: sum(row["cohort_role"] == role for row in assignments)
                       for role in ("train", "validation", "server_eval_test")}
    if expected_counts != role_counts:
        raise ValueError(f"assignment role counts differ from the selected config: {expected_counts}; expected {role_counts}")

    roots_file = args.storage_input_roots.expanduser().resolve(strict=True)
    roots = json.loads(roots_file.read_text(encoding="utf-8"))
    expected_owners = set(SITES) | {"SERVER_EVAL"}
    allowed_owners = expected_owners | {"CENTRAL_BASELINE"}
    if (not isinstance(roots, dict) or not expected_owners.issubset(roots)
            or set(roots) - allowed_owners):
        raise ValueError("storage root map must list SERVER_EVAL and all five sites; CENTRAL_BASELINE is optional")
    has_central = "CENTRAL_BASELINE" in roots
    if has_central != (args.central_inventory is not None):
        raise ValueError("provide both CENTRAL_BASELINE root and --central-inventory, or omit both")
    resolved_roots = {owner: Path(raw).expanduser().resolve(strict=True) for owner, raw in roots.items()}
    for owner, root in resolved_roots.items():
        if not root.is_dir():
            raise ValueError(f"storage root {owner} is not a directory: {root}")
        for other, other_root in resolved_roots.items():
            if owner != other and (within(root, other_root) or within(other_root, root)):
                raise ValueError(f"storage roots overlap or nest: {owner} and {other}")

    central_rows = (inventory_rows(args.central_inventory.expanduser().resolve(strict=True),
                                   resolved_roots["CENTRAL_BASELINE"], "central")
                    if has_central else [])
    test_rows = inventory_rows(args.test_inventory.expanduser().resolve(strict=True),
                               resolved_roots["SERVER_EVAL"], "server-evaluation")
    site_rows: dict[str, list[dict[str, str]]] = {}
    for site in SITES:
        site_inventory = (args.site_inventory_dir.expanduser().resolve(strict=True) / f"{site}.tsv")
        site_rows[site] = inventory_rows(site_inventory, resolved_roots[site], site)

    expected_development_samples = {sample for sample, row in by_sample.items()
                                    if row["cohort_role"] in {"train", "validation"}}
    expected_test_samples = {sample for sample, row in by_sample.items()
                             if row["cohort_role"] == "server_eval_test"}
    if has_central and {row["sample_id"] for row in central_rows} != expected_development_samples:
        expected_development_count = role_counts["train"] + role_counts["validation"]
        raise ValueError(f"central inventory must contain exactly the pooled {expected_development_count} train/validation samples")
    for site in SITES:
        expected_site_samples = {sample for sample, row in by_sample.items()
                                 if row["cohort_role"] in {"train", "validation"} and row["site_id"] == site}
        if {row["sample_id"] for row in site_rows[site]} != expected_site_samples:
            raise ValueError(f"{site} inventory must contain exactly that site's assigned train/validation samples")
    if {row["sample_id"] for row in test_rows} != expected_test_samples:
        raise ValueError(f"server-evaluation inventory must contain exactly the {role_counts['server_eval_test']} locked-test samples")

    central_keys: set[tuple[str, str, str]] = set()
    site_keys: set[tuple[str, str, str]] = set()
    test_keys: set[tuple[str, str, str]] = set()
    outputs: dict[str, list[dict[str, str]]] = {}

    def materialize(rows: list[dict[str, str]], owner: str, expected_role: str,
                    destination: list[dict[str, str]], central_view: bool = False) -> set[tuple[str, str, str]]:
        keys: set[tuple[str, str, str]] = set()
        for line_no, inventory_row in enumerate(rows, 2):
            sample = inventory_row["sample_id"]
            assignment = by_sample.get(sample)
            if assignment is None or assignment["cohort_role"] != expected_role:
                raise ValueError(f"{owner} inventory line {line_no}: {sample} is not assigned role {expected_role}")
            if assignment["family_leakage_check"] != expected_family_status:
                raise ValueError(f"{owner} inventory line {line_no}: family status must be {expected_family_status}")
            if owner in SITES and assignment["site_id"] != owner:
                raise ValueError(f"{owner} inventory line {line_no}: sample {sample} belongs to {assignment['site_id']}")
            split = "server_eval_test" if expected_role == "server_eval_test" else expected_role
            key = (sample, inventory_row["region"], split)
            if key in keys:
                raise ValueError(f"{owner} inventory contains duplicate key {key}")
            keys.add(key)
            row = {column: inventory_row[column] for column in OUTPUT_FIELDS if column in inventory_row}
            row.update({"individual_id": assignment["individual_id"], "family_id": assignment["family_id"],
                        "site_id": "" if expected_role == "server_eval_test" else ("CENTRAL" if central_view else owner),
                        "split": split})
            destination.append(row)
        return keys

    if has_central:
        central_train, central_validation = [], []
        for role, destination in (("train", central_train), ("validation", central_validation)):
            central_keys |= materialize([row for row in central_rows
                                         if by_sample.get(row["sample_id"], {}).get("cohort_role") == role],
                                        "CENTRAL_BASELINE", role, destination, central_view=True)
        outputs["centralized_train.csv"] = central_train
        outputs["centralized_validation.csv"] = central_validation

    for site in SITES:
        for role in ("train", "validation"):
            destination: list[dict[str, str]] = []
            keys = materialize([row for row in site_rows[site]
                                if by_sample.get(row["sample_id"], {}).get("cohort_role") == role],
                               site, role, destination)
            site_keys |= keys
            outputs[f"{site}_{role}.csv"] = destination

    test_manifest_rows: list[dict[str, str]] = []
    test_keys = materialize(test_rows, "SERVER_EVAL", "server_eval_test", test_manifest_rows)
    outputs["server_eval_test.csv"] = test_manifest_rows

    expected_development_keys = {
        (row["sample_id"], row["region"], by_sample[row["sample_id"]]["cohort_role"])
        for rows in site_rows.values()
        for row in rows
        if by_sample[row["sample_id"]]["cohort_role"] in {"train", "validation"}
    }
    if has_central and central_keys != expected_development_keys:
        raise ValueError("central manifests do not cover exactly the pooled train/validation inventory")
    if site_keys != expected_development_keys:
        raise ValueError("site manifests do not match the central sample-region-role set exactly")
    if {sample for sample, _, _ in test_keys} != expected_test_samples:
        raise ValueError("server-evaluation inventory does not cover exactly the locked test sample set")
    if any(sample in expected_test_samples for rows in site_rows.values() for row in rows for sample in [row["sample_id"]]):
        raise ValueError("locked-test sample appears in a client inventory")

    # Keep output manifests inside their own allowlist roots.
    if has_central:
        central_manifest_dir = resolved_roots["CENTRAL_BASELINE"] / "manifests"
        for filename in ("centralized_train.csv", "centralized_validation.csv"):
            write_manifest(central_manifest_dir / filename, outputs[filename], resolved_roots["CENTRAL_BASELINE"])
    for site in SITES:
        site_manifest_dir = resolved_roots[site] / "manifests"
        for role in ("train", "validation"):
            filename = f"{site}_{role}.csv"
            write_manifest(site_manifest_dir / filename, outputs[filename], resolved_roots[site])
    write_manifest(resolved_roots["SERVER_EVAL"] / "manifests" / "server_eval_test.csv",
                   outputs["server_eval_test.csv"], resolved_roots["SERVER_EVAL"])

    count = 13 if has_central else 11
    print(f"wrote {count} manifests: {'central, ' if has_central else ''}five site-local, and server-evaluation")
    if expected_family_status == "NOT_AUDITED":
        print("WARNING: family/relatedness screening was waived; this cohort is not certified family-safe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
