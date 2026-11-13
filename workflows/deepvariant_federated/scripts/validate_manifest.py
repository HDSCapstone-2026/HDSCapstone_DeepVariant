#!/usr/bin/env python3
"""Validate a versioned, role-separated WES data manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import re
import sys

REQUIRED = {"sample_id", "individual_id", "region", "split", "data_source_id", "reference_build",
            "capture_kit", "target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
            "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
            "truth_vcf_index_sha256", "confident_bed_sha256"}
CHECKSUM_COLUMNS = {
    "target_bed": "target_bed_sha256", "cram_path": "cram_sha256",
    "cram_index_path": "cram_index_sha256", "truth_vcf": "truth_vcf_sha256",
    "truth_vcf_index": "truth_vcf_index_sha256", "confident_bed": "confident_bed_sha256",
}
ALLOWED_SPLITS = {"train", "validation", "server_eval_test"}
REGION = re.compile(r"^([^:\s]+):(\d+)-(\d+)$")


def path_is_within(path: Path, root: Path) -> bool:
    candidate = path.expanduser().resolve(strict=False)
    allowed = root.expanduser().resolve(strict=False)
    try:
        candidate.relative_to(allowed)
    except ValueError:
        return False
    return True


def read_fai(path: Path) -> dict[str, int]:
    lengths = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"invalid FAI line {line_no}")
            name, length = fields[0], int(fields[1])
            if name in lengths:
                raise ValueError(f"duplicate reference contig: {name}")
            lengths[name] = length
    return lengths


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interval(region: str, lengths: dict[str, int], supported_contigs: set[str]) -> tuple[str, int, int]:
    match = REGION.fullmatch(region)
    if not match:
        raise ValueError(f"region must use contig:start-end syntax: {region}")
    contig, start_text, end_text = match.groups()
    start, end = int(start_text), int(end_text)
    if contig not in lengths:
        raise ValueError(f"region contig absent from reference: {contig}")
    if start < 1 or end < start or end > lengths[contig]:
        raise ValueError(f"region is outside reference bounds: {region}")
    if contig not in supported_contigs:
        raise ValueError(f"region contig is outside the configured supported-contig list: {region}")
    return contig, start, end


def read_bed_intervals(path: Path) -> dict[str, list[tuple[int, int]]]:
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"malformed BED line {line_no}: {path}")
            bed_start, bed_end = int(fields[1]), int(fields[2])
            if bed_start < 0 or bed_end <= bed_start:
                raise ValueError(f"invalid BED coordinates line {line_no}: {path}")
            intervals[fields[0]].append((bed_start, bed_end))
    merged_by_contig = {}
    for bed_contig, contig_intervals in intervals.items():
        merged = []
        for bed_start, bed_end in sorted(contig_intervals):
            if merged and bed_start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], bed_end))
            else:
                merged.append((bed_start, bed_end))
        merged_by_contig[bed_contig] = merged
    return merged_by_contig


def bed_is_region_limited(path: Path, contig: str, start: int, end: int) -> bool:
    """Require all BED intervals to be inside the row's bounded execution window."""
    intervals = read_bed_intervals(path)
    if not intervals or set(intervals) != {contig}:
        return False
    region_start, region_end = start - 1, end
    return all(region_start <= bed_start and bed_end <= region_end
               for bed_start, bed_end in intervals[contig])


def bed_overlaps_region(path: Path, contig: str, start: int, end: int) -> bool:
    intervals = read_bed_intervals(path).get(contig, [])
    region_start, region_end = start - 1, end
    return any(bed_start < region_end and bed_end > region_start for bed_start, bed_end in intervals)


def bed_covers_bed(container: Path, contained: Path) -> bool:
    """Return whether every base in `contained` is covered by `container`."""
    container_intervals = read_bed_intervals(container)
    for contig, intervals in read_bed_intervals(contained).items():
        available = container_intervals.get(contig, [])
        available_index = 0
        for start, end in intervals:
            while available_index < len(available) and available[available_index][1] <= start:
                available_index += 1
            if available_index >= len(available):
                return False
            outer_start, outer_end = available[available_index]
            if outer_start > start or outer_end < end:
                return False
    return True


def _resolved(manifest_dir: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (manifest_dir / path).resolve(strict=False) if not path.is_absolute() else path.resolve(strict=False)


def read_table(path: Path) -> list[dict[str, str]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [{key: (value or "").strip() for key, value in row.items()} for row in csv.DictReader(handle, delimiter=delimiter)]


def normalize_site(value: str) -> str:
    """Normalize the existing assignment builder's logical silo IDs."""
    return value.removeprefix("silo_") if value.startswith("silo_") else value


def validate_manifest(manifest: Path, fai: Path, *, purpose: str, expected_build: str | None = None,
                      silo_assignments: Path | None = None, relatedness_audit: Path | None = None,
                      silo_diagnostics: Path | None = None, input_allowlist_root: Path | None = None,
                      expected_site_id: str | None = None, config_path: Path | None = None,
                      allow_cached_examples_without_reads: bool = False) -> int:
    training_purposes = {"client", "central", "central_baseline"}
    if purpose not in training_purposes | {"server"}:
        raise ValueError("purpose must be client, central, central_baseline, or server")
    if purpose in training_purposes and (not isinstance(expected_site_id, str) or not expected_site_id.strip()):
        raise ValueError(f"{purpose} manifest validation requires --expected-site-id")
    if purpose in {"central", "central_baseline"} and expected_site_id != "CENTRAL":
        raise ValueError(f"{purpose} manifests must bind to expected site CENTRAL")
    if allow_cached_examples_without_reads and purpose != "client":
        raise ValueError("missing-read waiver is allowed only for client manifests backed by cached examples")
    if purpose == "server" and expected_site_id is not None:
        raise ValueError("--expected-site-id applies only to training manifests")
    if input_allowlist_root is None:
        raise ValueError("an input allowlist root is required")
    input_root = input_allowlist_root.expanduser().resolve(strict=False)
    if not path_is_within(manifest, input_root):
        raise ValueError("manifest escapes the input allowlist")
    if not path_is_within(fai, input_root):
        raise ValueError("reference FAI escapes the input allowlist")
    lengths = read_fai(fai)
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "federation.yaml"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
    from federated_variant_calling.deepvariant_federated.config import load_federated_config
    config = load_federated_config(config_path.expanduser().resolve(strict=True))
    supported_contigs = set(config["cohort"]["supported_contigs"])
    role_counts = config["cohort"]["role_counts"]
    family_audit_waived = config["cohort"]["family_audit_policy"] == "waived_unverified"
    expected_family_status = "NOT_AUDITED" if family_audit_waived else "PASS"
    expected_diagnostics_status = "NOT_AUDITED" if family_audit_waived else "PASS"
    missing_contigs = supported_contigs - set(lengths)
    if missing_contigs:
        raise ValueError(f"configured supported contigs are missing from reference FAI: {sorted(missing_contigs)}")
    delimiter = "\t" if manifest.suffix.lower() in {".tsv", ".txt"} else ","
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = set(reader.fieldnames or [])
        required = (REQUIRED - {"cram_path", "cram_index_path", "cram_sha256", "cram_index_sha256"}
                    if allow_cached_examples_without_reads else REQUIRED)
        missing = required - fields
        if missing:
            raise ValueError(f"manifest is missing required columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("manifest contains no data rows")
    manifest_splits = {(row.get("split") or "").strip() for row in rows}
    if len(manifest_splits) != 1:
        raise ValueError("each manifest must contain exactly one cohort role")
    manifest_split = next(iter(manifest_splits))
    unique_samples = {row.get("sample_id", "").strip() for row in rows}
    if purpose in {"central", "central_baseline"}:
        expected_people = role_counts.get(manifest_split)
        if expected_people is None or len(unique_samples) != expected_people:
            raise ValueError(f"central {manifest_split!r} manifest must contain exactly {expected_people} people")
    expected_test_people = role_counts["server_eval_test"]
    if purpose == "server" and (manifest_split != "server_eval_test" or len(unique_samples) != expected_test_people):
        raise ValueError(f"server manifest must contain exactly {expected_test_people} locked server_eval_test people")

    if not silo_assignments or not relatedness_audit or not silo_diagnostics:
        raise ValueError("silo assignments, relatedness audit, and silo diagnostics are required")
    for audit_path in (silo_assignments, relatedness_audit, silo_diagnostics):
        if not audit_path.is_file():
            raise ValueError(f"population assignment audit file is missing: {audit_path}")
        if not path_is_within(audit_path, input_root):
            raise ValueError(f"population assignment audit escapes the input allowlist: {audit_path}")
    assignments = read_table(silo_assignments)
    assignment_columns = {
        "sample_id", "silo_id", "effective_split", "family_id", "family_leakage_check",
        "cohort_partition", "cohort_role", "site_id",
    }
    if not assignments or assignment_columns - set(assignments[0]):
        raise ValueError(f"silo assignment table requires columns: {sorted(assignment_columns)}")
    assignment_by_sample = {row["sample_id"]: row for row in assignments}
    if len(assignment_by_sample) != len(assignments):
        raise ValueError("silo assignment table contains duplicate sample IDs")
    if purpose != "client" and len(assignment_by_sample) != config["cohort"]["roster_size"]:
        raise ValueError(f"silo assignment table must contain exactly {config['cohort']['roster_size']} samples")
    assignment_role_counts = {
        role: sum(row.get("cohort_role") == role for row in assignments)
        for role in ("train", "validation", "server_eval_test")
    }
    if purpose != "client" and assignment_role_counts != role_counts:
        raise ValueError(f"silo assignment role counts differ from config: {assignment_role_counts}; expected {role_counts}")
    if purpose == "client":
        foreign_assignments = sorted({normalize_site(row.get("silo_id", "")) for row in assignments
                                      if normalize_site(row.get("silo_id", "")) != expected_site_id})
        if foreign_assignments:
            raise ValueError(
                "client silo assignment audit contains rows for other sites; "
                "provide a site-local, redacted audit file"
            )
        expected_site_samples = {
            row["sample_id"] for row in assignments
            if row.get("site_id") == expected_site_id and row.get("cohort_role") == manifest_split
        }
        if unique_samples != expected_site_samples:
            raise ValueError(
                f"client {expected_site_id} {manifest_split} manifest must contain exactly its assigned "
                f"{len(expected_site_samples)} people"
            )
    elif purpose in {"central", "central_baseline"}:
        expected_central_samples = {
            row["sample_id"] for row in assignments if row.get("cohort_role") == manifest_split
        }
        if unique_samples != expected_central_samples:
            raise ValueError(f"central {manifest_split} manifest does not match the full assigned cohort role")
    elif purpose == "server":
        expected_server_samples = {
            row["sample_id"] for row in assignments if row.get("cohort_role") == "server_eval_test"
        }
        if unique_samples != expected_server_samples:
            raise ValueError("server manifest does not match the full assigned locked-test cohort")
    audit_rows = read_table(relatedness_audit)
    if audit_rows and "status" not in audit_rows[0]:
        raise ValueError("relatedness audit must contain a status column")
    if purpose == "client":
        # Client controllers only need their own assignment rows and a
        # redacted pass/fail relatedness summary. Do not distribute a global
        # audit that reveals other sites' sample IDs or family relationships.
        audit_sample_columns = {"sample_id", "sample_id_1", "sample_id_2"}
        for row in audit_rows:
            for column in audit_sample_columns.intersection(row):
                sample_id = row.get(column, "").strip()
                if sample_id and sample_id not in assignment_by_sample:
                    raise ValueError("client relatedness audit contains another site's sample identifier")
    violations = [row for row in audit_rows if row.get("status") == "VIOLATION"]
    if violations:
        raise ValueError(f"relatedness audit contains {len(violations)} violations")
    diagnostics = json.loads(silo_diagnostics.read_text(encoding="utf-8"))
    if purpose == "client":
        expected_client_diagnostic_keys = (
            {"status", "relatedness_violation_count", "family_audit_policy"}
            if family_audit_waived else {"status", "relatedness_violation_count"}
        )
        if set(diagnostics) != expected_client_diagnostic_keys:
            raise ValueError("client diagnostics have unexpected fields for the selected family-audit policy")
    if family_audit_waived:
        if (diagnostics.get("status") != expected_diagnostics_status
                or diagnostics.get("family_audit_policy") != "waived_unverified"
                or diagnostics.get("relatedness_violation_count") is not None or audit_rows):
            raise ValueError("stage35 family audit waiver record is inconsistent or contains fabricated pair results")
    elif diagnostics.get("status") != "PASS" or int(diagnostics.get("relatedness_violation_count", 0)) != 0:
        raise ValueError("population silo diagnostics do not report a passing family/relatedness audit")

    seen = set()
    checksum_cache: dict[Path, str] = {}
    participants: dict[str, set[str]] = defaultdict(set)
    families: dict[str, set[str]] = defaultdict(set)
    intervals_by_individual: dict[str, list[tuple[str, int, int, str]]] = defaultdict(list)
    server_splits = {"server_eval_test"}
    client_splits = {"train", "validation"}
    for line_no, row in enumerate(rows, 2):
        row = {key: (value or "").strip() for key, value in row.items()}
        required_row = (REQUIRED - {"cram_path", "cram_index_path", "cram_sha256", "cram_index_sha256"}
                        if allow_cached_examples_without_reads else REQUIRED)
        for key in required_row:
            if not row.get(key):
                raise ValueError(f"line {line_no}: {key} is required")
        if allow_cached_examples_without_reads:
            read_fields = (row.get("cram_path", ""), row.get("cram_index_path", ""),
                           row.get("cram_sha256", ""), row.get("cram_index_sha256", ""))
            if any(read_fields) and not all(read_fields):
                raise ValueError(f"line {line_no}: cached-example read fields must be either all present or all blank")
        split = row["split"]
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"line {line_no}: unrecognized split {split!r}")
        if purpose in training_purposes and split in server_splits:
            raise ValueError(f"line {line_no}: evaluation data cannot be supplied to a training process")
        if purpose == "server" and split != "server_eval_test":
            raise ValueError(f"line {line_no}: locked server test manifest must contain only server_eval_test rows")
        if expected_build and row["reference_build"] != expected_build:
            raise ValueError(f"line {line_no}: reference build differs from configured build")
        assignment = assignment_by_sample.get(row["sample_id"])
        if assignment is None:
            raise ValueError(f"line {line_no}: sample is absent from audited population silo assignments")
        if purpose == "client" and (assignment["cohort_role"] not in {"train", "validation"}
                                     or assignment["site_id"] != expected_site_id):
            raise ValueError(f"line {line_no}: client sample is not assigned to its site and train/validation role")
        if purpose in {"central", "central_baseline"} and assignment["cohort_role"] not in {"train", "validation"}:
            raise ValueError(f"line {line_no}: central baseline accepts only pooled train/validation roles")
        if purpose == "server" and assignment["cohort_role"] != "server_eval_test":
            raise ValueError(f"line {line_no}: server sample is outside the locked-test role")
        expected_split = {"train": "train", "validation": "validation", "server_eval_test": "test"}[split]
        if assignment.get("effective_split") != expected_split:
            raise ValueError(f"line {line_no}: split disagrees with audited assignment for {row['sample_id']}")
        if assignment.get("family_leakage_check") != expected_family_status:
            raise ValueError(f"line {line_no}: family status is not {expected_family_status} for {row['sample_id']}")
        if split in client_splits and assignment.get("cohort_role") != split:
            raise ValueError(f"line {line_no}: manifest split disagrees with cohort role for {row['sample_id']}")
        assigned_family = assignment.get("family_id", "")
        if row.get("family_id") and assigned_family not in {"", "NA", row["family_id"]}:
            raise ValueError(f"line {line_no}: family_id differs from audited assignment")
        # The existing population assignment tool writes logical names as
        # ``silo_AFR``; the Flower allowlist uses the corresponding site ID
        # ``AFR``. Normalize only that established prefix at this boundary.
        assigned_site = normalize_site(assignment.get("silo_id", ""))
        if purpose == "client" and split in client_splits and row.get("site_id") != assigned_site:
            raise ValueError(f"line {line_no}: site_id disagrees with audited silo for {row['sample_id']}")
        if purpose == "client" and row.get("site_id") != expected_site_id:
            raise ValueError(f"line {line_no}: client row is assigned to {row.get('site_id')!r}, expected site {expected_site_id!r}")
        if purpose in {"central", "central_baseline"} and row.get("site_id") != "CENTRAL":
            raise ValueError(f"line {line_no}: {purpose} row must be consumed at CENTRAL")
        key = (row["sample_id"], row["region"], split)
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate sample-region-split row {key}")
        seen.add(key)
        contig, start, end = interval(row["region"], lengths, supported_contigs)
        individual = row["individual_id"]
        if not individual:
            raise ValueError(f"line {line_no}: individual_id is required for leakage checks")
        participants[individual].add(split)
        family = row.get("family_id", "").strip()
        if family:
            families[family].add(split)
        intervals_by_individual[individual].append((contig, start, end, split))
        for key in ("target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed"):
            if (allow_cached_examples_without_reads and key in {"cram_path", "cram_index_path"}
                    and not row.get(key)):
                continue
            path = _resolved(manifest.parent, row[key])
            if not path_is_within(path, input_root):
                raise ValueError(f"line {line_no}: {key} escapes the input allowlist")
            if not path.is_file():
                raise ValueError(f"line {line_no}: {key} does not exist: {path}")
            expected_hash = row[CHECKSUM_COLUMNS[key]].lower()
            if len(expected_hash) != 64 or any(char not in "0123456789abcdef" for char in expected_hash):
                raise ValueError(f"line {line_no}: {CHECKSUM_COLUMNS[key]} must be a SHA-256 digest")
            if path not in checksum_cache:
                checksum_cache[path] = sha256_file(path)
            if checksum_cache[path] != expected_hash:
                raise ValueError(f"line {line_no}: checksum mismatch for {key}: {path}")
        target_bed = _resolved(manifest.parent, row["target_bed"])
        if not bed_is_region_limited(target_bed, contig, start, end):
            raise ValueError(f"line {line_no}: target BED must contain only intervals inside {row['region']}")
        if not bed_overlaps_region(target_bed, contig, start, end):
            raise ValueError(f"line {line_no}: target BED has no captured bases in {row['region']}")
        # Rows are bounded execution windows. The target and confident BEDs
        # may contain gaps inside a window; every confident base must still be
        # inside the sample's target BED and inside this window.
        bed = _resolved(manifest.parent, row["confident_bed"])
        confidence_bases = 0
        if not bed_is_region_limited(bed, contig, start, end):
            raise ValueError(f"line {line_no}: confident BED is not restricted to {row['region']}")
        for intervals in read_bed_intervals(bed).values():
            confidence_bases += sum(bed_end - bed_start for bed_start, bed_end in intervals)
        if confidence_bases == 0:
            raise ValueError(f"line {line_no}: confident BED has no bases in {row['region']}")
        if not bed_covers_bed(target_bed, bed):
            raise ValueError(f"line {line_no}: confident BED extends outside the declared WES target")
        if split in client_splits and not row.get("site_id", "").strip():
            raise ValueError(f"line {line_no}: client rows require site_id")

    for individual, splits in participants.items():
        if client_splits.intersection(splits) and server_splits.intersection(splits):
            raise ValueError(f"individual {individual} is present in client and server evaluation data")
        if "train" in splits and "validation" in splits:
            raise ValueError(f"individual {individual} is present in both train and validation")
    for family, splits in families.items():
        if client_splits.intersection(splits) and server_splits.intersection(splits):
            raise ValueError(f"family {family} crosses client and server evaluation splits")
        if "train" in splits and "validation" in splits:
            raise ValueError(f"family {family} crosses client train and validation")

    if family_audit_waived:
        print("WARNING: family/relatedness screening was waived; manifest is not certified family-safe", file=sys.stderr)

    for individual, intervals in intervals_by_individual.items():
        for i, (contig_a, start_a, end_a, split_a) in enumerate(intervals):
            for contig_b, start_b, end_b, split_b in intervals[i + 1:]:
                if contig_a != contig_b or split_a == split_b:
                    continue
                if max(start_a, start_b) <= min(end_a, end_b):
                    raise ValueError(f"individual {individual} has overlapping regions across {split_a}/{split_b}")
    return len(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fai", type=Path, required=True)
    parser.add_argument("--purpose", choices=("client", "central", "central_baseline", "server"), required=True)
    parser.add_argument("--reference-build")
    parser.add_argument("--silo-assignments", type=Path, required=True)
    parser.add_argument("--relatedness-audit", type=Path, required=True)
    parser.add_argument("--silo-diagnostics", type=Path, required=True)
    parser.add_argument("--input-allowlist-root", type=Path, required=True)
    parser.add_argument("--expected-site-id", help="bind a client to its site, or a central training manifest to CENTRAL")
    parser.add_argument("--config", type=Path, help="federation config supplying supported contigs")
    parser.add_argument("--allow-cached-examples-without-reads", action="store_true",
                        help="allow blank CRAM/CRAI fields for client manifests whose TFRecords are already prepared")
    args = parser.parse_args(argv)
    try:
        count = validate_manifest(args.manifest, args.fai, purpose=args.purpose,
                                  expected_build=args.reference_build, silo_assignments=args.silo_assignments,
                                  relatedness_audit=args.relatedness_audit, silo_diagnostics=args.silo_diagnostics,
                                  input_allowlist_root=args.input_allowlist_root,
                                  expected_site_id=args.expected_site_id, config_path=args.config,
                                  allow_cached_examples_without_reads=args.allow_cached_examples_without_reads)
    except (OSError, ValueError) as exc:
        print(f"manifest validation failed: {exc}", file=sys.stderr)
        return 2
    print(f"validated {count} rows ({args.purpose})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
