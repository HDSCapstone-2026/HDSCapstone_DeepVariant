#!/usr/bin/env python3
"""Create exact per-file read-only mounts and translated manifests for one silo.

The script only describes existing files; it does not copy/download inputs or
mount a shared parent directory. Test rows and test-related columns are rejected.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re

SITES = {"S1", "S2", "S3", "S4", "S5"}
PATH_FIELDS = ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed", "target_bed")
FORBIDDEN_FIELDS = {"test_manifest", "test_hash", "test_sha256", "test_strata", "test_strata_hash"}


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def input_directory_digest(path: Path) -> str:
    entries = []
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"read-only input package contains a symlink: {item}")
        if item.is_file():
            entries.append((item.relative_to(path).as_posix(), item.stat().st_size, sha256_file(item)))
        elif not item.is_dir():
            raise ValueError(f"read-only input package contains an unsupported path: {item}")
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def hardlink_package_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise ValueError(f"existing packaged input differs from its source: {destination}")
        return
    try:
        os.link(source, destination, follow_symlinks=True)
    except OSError as exc:
        raise ValueError(f"could not hard-link read-only input into silo package: {exc}") from exc


def directory_digest(path: Path) -> str:
    path = path.resolve(strict=True)
    provenance_path = path.parent / "cached_shards_provenance.json"
    if not provenance_path.is_file():
        raise ValueError(f"silo shard view lacks cached-shard provenance: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    records = provenance.get("shards")
    if not isinstance(records, list):
        raise ValueError("cached-shard provenance has no shard records")
    expected = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("view_path"), str):
            raise ValueError("cached-shard provenance contains an invalid record")
        view_path = Path(record["view_path"]).resolve(strict=False)
        try:
            relative = view_path.relative_to(path).as_posix()
        except ValueError:
            continue
        if relative in expected:
            raise ValueError("cached-shard provenance duplicates a view path")
        expected[relative] = record
    if not expected:
        raise ValueError(f"cached-shard provenance has no entries for {path}")
    actual = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"staged shard view contains a symlink: {item}")
        if item.is_file():
            actual[item.relative_to(path).as_posix()] = item
        elif not item.is_dir():
            raise ValueError(f"staged shard view contains an unsupported filesystem entry: {item}")
    if set(expected) - set(actual):
        raise ValueError("staged shard view is missing a provenance-listed file")
    entries = []
    for relative, record in sorted(expected.items()):
        item = actual.pop(relative)
        if item.stat().st_size != int(record.get("bytes", -1)):
            raise ValueError(f"staged shard size differs from provenance: {item}")
        entries.append((relative, int(record["bytes"]), record["source_sha256"]))
    # Tune views also contain small dataset/provenance metadata files. Hash
    # those files directly while using the staged SHA-256 values for TFRecords.
    for relative, item in sorted(actual.items()):
        entries.append((relative, item.stat().st_size, sha256_file(item)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def inside(path: Path, roots: list[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            pass
    return False


def read_table(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        fields = reader.fieldnames or []
        if FORBIDDEN_FIELDS & set(fields):
            raise ValueError("client input manifest contains forbidden test-path/hash columns")
        if not {"sample_id", "site_id", "split"}.issubset(fields):
            raise ValueError("input manifest must contain sample_id, site_id, and split")
        return fields, [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-id", choices=sorted(SITES), required=True)
    parser.add_argument("--assignment-ledger", type=Path, required=True)
    parser.add_argument("--site-manifest", type=Path, required=True,
                        help="one site's filtered train and validation rows")
    parser.add_argument("--cached-shard-view", type=Path, required=True,
                        help="this silo's staged directory from stage_run1050_cached_shards.py")
    parser.add_argument("--cached-shards-only", action="store_true",
                        help="reject raw read/label path columns and expose only assigned cached examples")
    parser.add_argument("--allowed-root", type=Path, action="append", required=True)
    parser.add_argument("--shared-file", action="append", default=[], metavar="ROLE=PATH",
                        help="approved read-only file such as reference, schema, or initialization checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    site = args.site_id
    allowed_roots = [path.expanduser().resolve(strict=True) for path in args.allowed_root]
    if any(not root.is_dir() for root in allowed_roots):
        raise ValueError("each allowed root must be a directory")

    ledger_fields, ledger_rows = read_table(args.assignment_ledger.expanduser().resolve(strict=True))
    if not {"sample_id", "site_id", "split"}.issubset(ledger_fields):
        raise ValueError("assignment ledger must contain sample_id, site_id, and split")
    expected = {(row["sample_id"], row["split"]) for row in ledger_rows if row["site_id"] == site}
    if any(row.get("split") == "test" for row in ledger_rows):
        raise ValueError("assignment ledger must not include locked test records")
    fields, rows = read_table(args.site_manifest.expanduser().resolve(strict=True))
    raw_path_columns = set(PATH_FIELDS).intersection(fields)
    if args.cached_shards_only and raw_path_columns:
        raise ValueError("cached-shards-only manifest must not contain raw WES or truth path columns")
    observed = {(row["sample_id"], row["split"]) for row in rows}
    if (observed != expected or len(observed) != len(rows)
            or any(row["site_id"] != site for row in rows)):
        raise ValueError("filtered manifest rows do not match this site's frozen development assignment")
    if any(row["split"] not in {"train", "validation"} for row in rows):
        raise ValueError("client manifests may contain only train and validation rows")

    output = args.output_dir.expanduser().resolve(strict=False)
    if output.exists():
        raise ValueError("output directory already exists; refusing to overwrite a mount contract")
    output.mkdir(parents=True, exist_ok=False)
    sources: dict[str, dict[str, str]] = {}
    manifest_path = args.site_manifest.expanduser().resolve(strict=True)
    translated = []
    for row in rows:
        rewritten = dict(row)
        for field in (() if args.cached_shards_only else PATH_FIELDS):
            raw = row.get(field, "")
            if not raw:
                if field in {"cram_path", "cram_index_path"}:
                    continue
                raise ValueError(f"{manifest_path}: {field} is required for cached-example reuse")
            source = Path(raw).expanduser()
            if not source.is_absolute():
                source = manifest_path.parent / source
            source = source.resolve(strict=True)
            if not source.is_file() or not inside(source, allowed_roots):
                raise ValueError(f"manifest file is missing or outside the approved source roots: {field}")
            key = sha256_file(source)
            target = f"/inputs/objects/{field}/{key}/{source.name}"
            sources[target] = {"source_path": str(source), "sha256": key, "role": field}
            rewritten[field] = target
        translated.append(rewritten)

    for spec in args.shared_file:
        if "=" not in spec:
            raise ValueError("--shared-file must be ROLE=PATH")
        role, raw_path = spec.split("=", 1)
        if not role or not raw_path:
            raise ValueError("--shared-file must have a non-empty role and path")
        source = Path(raw_path).expanduser().resolve(strict=True)
        if not source.is_file() or not inside(source, allowed_roots):
            raise ValueError(f"shared file is missing or outside approved source roots: {role}")
        key = sha256_file(source)
        package = output / "mount_views" / "shared" / role / key
        hardlink_package_file(source, package / source.name)
        target = f"/inputs/shared/{role}/{key}"
        sources[target] = {"source_path": str(package), "sha256": key, "role": role,
                           "mount_type": "directory"}

    shard_site_root = args.cached_shard_view.expanduser().resolve(strict=True)
    if not inside(shard_site_root, allowed_roots):
        raise ValueError("silo-specific shard view is outside the approved source roots")
    train_view = shard_site_root / "prepared_train_examples"
    tune_view = shard_site_root / "prepared_validation_examples"
    expected_train = {row["sample_id"] for row in rows if row["split"] == "train"}
    expected_tune = {row["sample_id"] for row in rows if row["split"] == "validation"}
    expected_train_names = {re.sub(r"[^A-Za-z0-9_.-]", "_", sample) for sample in expected_train}
    actual_train_names = {path.name for path in train_view.iterdir() if path.is_dir()} if train_view.is_dir() else set()
    train_shards = [shard for sample in expected_train_names
                    for shard in (train_view / sample).glob("examples.tfrecord-*-of-*.gz")]
    if actual_train_names != expected_train_names or len(train_shards) != 4 * len(expected_train):
        raise ValueError("staged training shards differ from assigned train samples")
    for sample in expected_train_names:
        shards = list((train_view / sample).glob("examples.tfrecord-*-of-*.gz"))
        indices = {match.group(1) for shard in shards
                   if (match := re.fullmatch(r"examples\.tfrecord-(\d{5})-of-00004\.gz", shard.name))}
        if len(shards) != 4 or indices != {f"{index:05d}" for index in range(4)}:
            raise ValueError(f"training shards are incomplete for assigned sample {sample}")
    tune_shards = list(tune_view.glob("tune*.tfrecord-*-of-*.gz")) if tune_view.is_dir() else []
    expected_tune_names = {re.sub(r"[^A-Za-z0-9_.-]", "_", sample) for sample in expected_tune}
    if len(tune_shards) != 4 * len(expected_tune) or {
            path.name.split(".examples.tfrecord-", 1)[0].removeprefix("tune.") for path in tune_shards
    } != expected_tune_names:
        raise ValueError("staged tuning shards differ from assigned validation samples")
    for label, source, target in (
        ("cached_train_shards", train_view, "/inputs/prepared_train_examples"),
        ("cached_validation_shards", tune_view, "/inputs/prepared_validation_examples"),
    ):
        if not source.is_dir():
            raise ValueError(f"missing silo-specific cached shard directory: {source}")
        sources[target] = {"source_path": str(source), "sha256": directory_digest(source),
                           "role": label, "target_path": target, "read_only": "true",
                           "mount_type": "directory"}

    with (output / "site_manifest.translated.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(translated)
    for split, filename in (("train", "train_manifest.translated.tsv"),
                            ("validation", "validation_manifest.translated.tsv")):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in translated if row["split"] == split)

    manifest_package = output / "mount_views" / "manifests"
    for source, target_name in (
        (output / "train_manifest.translated.tsv", "train.tsv"),
        (output / "validation_manifest.translated.tsv", "validation.tsv"),
        (output / "site_manifest.translated.tsv", "development.tsv"),
    ):
        hardlink_package_file(source, manifest_package / target_name)
    sources["/inputs/manifests"] = {
        "source_path": str(manifest_package),
        "sha256": input_directory_digest(manifest_package),
        "role": "client_manifests",
        "mount_type": "directory",
    }

    audit_package = output / "mount_views" / "audit"
    for filename, target_name in (
        ("silo_assignments.csv", "silo_assignments.csv"),
        ("relatedness_audit.tsv", "relatedness_audit.tsv"),
        ("silo_diagnostics.json", "silo_diagnostics.json"),
    ):
        source = manifest_path.parent / filename
        source = source.resolve(strict=True)
        if not inside(source, allowed_roots):
            raise ValueError(f"site-local audit file is outside approved source roots: {filename}")
        hardlink_package_file(source, audit_package / target_name)
    sources["/inputs/audit"] = {
        "source_path": str(audit_package),
        "sha256": input_directory_digest(audit_package),
        "role": "site_local_audit",
        "mount_type": "directory",
    }

    for target, record in sources.items():
        record["target_path"] = target
        record["read_only"] = "true"
    ledger_path = args.assignment_ledger.expanduser().resolve(strict=True)
    payload = {
        "schema_version": 1,
        "site_id": site,
        "assignment_ledger_sha256": sha256_file(ledger_path),
        "site_manifest_sha256": sha256_file(manifest_path),
        "mount_policy": "dedicated per-silo input directories and shard views only; all mounts read-only; no parent containing another silo, shared cache, or evaluator data",
        "mounts": sorted(sources.values(), key=lambda item: item["target_path"]),
    }
    (output / "mounts.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "README.txt").write_text(
        "Bind only each listed dedicated input directory to its target path, read-only.\n"
        "Never bind a parent containing another silo, the shared source cache, or evaluator data.\n"
        "This client mount contract contains development records only; do not add evaluator/test inputs.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
