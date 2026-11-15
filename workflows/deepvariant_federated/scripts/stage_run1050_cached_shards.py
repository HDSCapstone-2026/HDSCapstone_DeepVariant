#!/usr/bin/env python3
"""Create silo-specific hard-link views of the VM's verified RUN600 shards.

This stages no raw reads, labels, or test examples and never downloads or
regenerates examples. The shared source directory is not part of the output
tree, so a client can bind only its own prepared_* directories.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path

SITES = ("S1", "S2", "S3", "S4", "S5")
SPLITS = ("train", "validation")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def cached_digest(path: Path, cache: dict[str, dict[str, int | str]]) -> str:
    resolved = path.resolve(strict=True)
    stat_result = resolved.stat()
    key = str(resolved)
    prior = cache.get(key)
    if (prior and prior.get("size_bytes") == stat_result.st_size
            and prior.get("mtime_ns") == stat_result.st_mtime_ns
            and isinstance(prior.get("sha256"), str)):
        return str(prior["sha256"])
    value = digest(resolved)
    cache[key] = {"size_bytes": stat_result.st_size, "mtime_ns": stat_result.st_mtime_ns,
                  "sha256": value}
    return value


def count_tfrecord_examples(path: Path) -> int:
    count = 0
    with gzip.open(path, "rb") as stream:
        while True:
            length = stream.read(8)
            if not length:
                return count
            if len(length) != 8:
                raise ValueError(f"truncated TFRecord length in {path}")
            for size in (4, struct.unpack("<Q", length)[0], 4):
                remaining = size
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError(f"truncated TFRecord record in {path}")
                    remaining -= len(block)
            count += 1


def safe_sample_name(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", sample_id)


def load_ledger(path: Path) -> dict[str, dict[str, list[str]]]:
    selected = {site: {split: [] for split in SPLITS} for site in SITES}
    seen: set[tuple[str, str]] = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "split", "site_id"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("assignment ledger must include sample_id, split, and site_id")
        for line, row in enumerate(reader, 2):
            sample = (row.get("sample_id") or "").strip()
            split = (row.get("split") or "").strip()
            site = (row.get("site_id") or "").strip()
            if split == "test":
                raise ValueError("test records are forbidden in client shard views")
            if site not in SITES or split not in SPLITS or not sample:
                raise ValueError(f"{path}:{line}: invalid development assignment row")
            key = (sample, split)
            if key in seen:
                raise ValueError(f"duplicate sample/split assignment: {key}")
            seen.add(key)
            selected[site][split].append(sample)
    if sum(len(selected[site]["train"]) for site in SITES) != 1000:
        raise ValueError("assignment ledger must contain 1,000 train records")
    if sum(len(selected[site]["validation"]) for site in SITES) != 50:
        raise ValueError("assignment ledger must contain 50 tune records")
    return selected


def source_shards(cache_root: Path, sample: str, split: str) -> list[Path]:
    role = "train" if split == "train" else "tune"
    pattern = f"{sample}_{role}.tfrecord-*-of-00004.gz"
    candidates = sorted(cache_root.glob(pattern))
    if len(candidates) != 4:
        raise ValueError(f"expected four cached {role} shards for one assigned sample; found {len(candidates)}")
    result = []
    for shard in candidates:
        match = re.fullmatch(rf"{re.escape(sample)}_{role}\.tfrecord-(\d{{5}})-of-00004\.gz", shard.name)
        if not match or int(match.group(1)) not in range(4):
            raise ValueError(f"invalid cached shard name: {shard.name}")
        resolved = shard.resolve(strict=True)
        if not resolved.is_file() or resolved.stat().st_size == 0:
            raise ValueError(f"cached shard is missing or empty: {shard}")
        result.append(resolved)
    if len({path.name for path in result}) != 4:
        raise ValueError(f"cached shard indexes are not unique for {sample} {split}")
    return result


def hardlink_readonly_view(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(source, destination):
            raise ValueError(f"existing staged path is not the verified source inode: {destination}")
        return
    try:
        os.link(source, destination, follow_symlinks=True)
    except OSError as exc:
        raise ValueError(f"could not hard-link cached shard into silo view; no copy fallback used: {exc}") from exc
    if not os.path.samefile(source, destination):
        raise ValueError(f"staged shard is not the verified source inode: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignment-ledger", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True,
                        help="directory containing sample_train/sample_tune TFRecord shards")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="new private root; never place it under the shared cache")
    parser.add_argument("--validation-manifest", action="append", required=True, metavar="SITE=PATH",
                        help="site-filtered validation manifest, repeated once per site")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--parabricks-reference", type=Path, required=True)
    parser.add_argument("--example-info", type=Path, required=True)
    parser.add_argument("--reference-build", required=True)
    parser.add_argument("--source-hash-cache", type=Path,
                        help="private JSON SHA-256 inventory reused across assignment-specific views")
    parser.add_argument("--resume", action="store_true",
                        help="resume an output root that has STAGING_INCOMPLETE.txt; preserve and verify existing links")
    args = parser.parse_args()
    ledger_path = args.assignment_ledger.expanduser().resolve(strict=True)
    cache_root = args.cache_root.expanduser().resolve(strict=True)
    if not cache_root.is_dir():
        raise ValueError("cache root must be a directory")
    output_root = args.output_root.expanduser().resolve(strict=False)
    incomplete_marker = output_root / "STAGING_INCOMPLETE.txt"
    if output_root.exists() and not args.resume:
        raise ValueError("output root already exists; refusing to replace an existing silo view")
    if args.resume and (not output_root.is_dir() or not incomplete_marker.is_file()):
        raise ValueError("--resume requires an existing output root with STAGING_INCOMPLETE.txt")
    if output_root == cache_root or cache_root in output_root.parents or output_root in cache_root.parents:
        raise ValueError("silo views and shared cache must have non-overlapping directory roots")
    assignment = load_ledger(ledger_path)
    validation_manifests = {}
    for item in args.validation_manifest:
        if "=" not in item:
            raise ValueError("--validation-manifest must be SITE=PATH")
        site, raw_path = item.split("=", 1)
        if site not in SITES or site in validation_manifests:
            raise ValueError("validation manifests must contain each site exactly once")
        manifest = Path(raw_path).expanduser().resolve(strict=True)
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        observed = {row.get("sample_id", "").strip() for row in rows
                    if row.get("split", "").strip() == "validation"
                    and row.get("site_id", "").strip() == site}
        if observed != set(assignment[site]["validation"]):
            raise ValueError(f"{site} validation manifest differs from its frozen assignment ledger")
        validation_manifests[site] = manifest
    if set(validation_manifests) != set(SITES):
        raise ValueError("one validation manifest is required for each of S1-S5")
    reference = args.reference.expanduser().resolve(strict=True)
    parabricks_reference = args.parabricks_reference.expanduser().resolve(strict=True)
    example_info = args.example_info.expanduser().resolve(strict=True)
    if not all(path.is_file() for path in (reference, parabricks_reference, example_info)):
        raise ValueError("reference and example-info inputs must be existing files")
    # These immutable shared files are identical for every silo in this
    # assignment. Hash them once rather than rereading multi-GB references five
    # times while producing the per-site validation provenance.
    reference_sha256 = digest(reference)
    parabricks_reference_sha256 = digest(parabricks_reference)
    example_info_sha256 = digest(example_info)
    source_hash_cache: dict[str, dict[str, int | str]] = {}
    cache_path = None
    if args.source_hash_cache is not None:
        cache_path = args.source_hash_cache.expanduser().resolve(strict=False)
        if cache_path.exists():
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("source hash cache must be a JSON object")
            source_hash_cache = loaded
    # Earlier staging versions recorded source hashes and view paths but not
    # source paths. Recover those hashes from the assignment plus exact shard
    # index, after proving each staged file is still a hard link to its source.
    if args.resume:
        ledger_hash = digest(ledger_path)
        for site in SITES:
            prior_path = output_root / site / "cached_shards_provenance.json"
            if not prior_path.is_file():
                continue
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            if prior.get("site_id") != site or prior.get("assignment_ledger_sha256") != ledger_hash:
                raise ValueError(f"existing {site} provenance belongs to a different assignment")
            for record in prior.get("shards", []):
                sample = record.get("sample_id")
                split = record.get("split")
                if sample not in assignment[site].get(split, []):
                    raise ValueError(f"existing {site} provenance contains an unassigned sample")
                view = Path(record.get("view_path", "")).resolve(strict=True)
                if view.stat().st_size != record.get("bytes"):
                    raise ValueError(f"existing staged shard size differs from provenance: {view}")
                sources = source_shards(cache_root, sample, split)
                index = re.search(r"-(\d{5})-of-00004\.gz$", view.name)
                if index is None:
                    raise ValueError(f"existing staged shard has an invalid name: {view}")
                source = next((item for item in sources if item.name.endswith(f"-{index.group(1)}-of-00004.gz")), None)
                if source is None or not os.path.samefile(source, view):
                    raise ValueError(f"existing staged shard is not the assigned cached source: {view}")
                prior_hash = record.get("source_sha256") or record.get("sha256")
                if isinstance(prior_hash, str):
                    stat_result = source.stat()
                    source_hash_cache[str(source)] = {
                        "size_bytes": stat_result.st_size,
                        "mtime_ns": stat_result.st_mtime_ns,
                        "sha256": prior_hash,
                    }
    output_root.mkdir(parents=True, exist_ok=args.resume)
    if not args.resume:
        incomplete_marker.write_text(
            "Staging is incomplete until STAGING_COMPLETE.json is written. "
            "Resume with --resume; do not use this view for training.\n",
            encoding="utf-8",
        )
    for site in SITES:
        site_root = output_root / site
        train_root = site_root / "prepared_train_examples"
        tune_root = site_root / "prepared_validation_examples"
        records = []
        for split in SPLITS:
            for sample in sorted(assignment[site][split]):
                sample_name = safe_sample_name(sample)
                shards = source_shards(cache_root, sample, split)
                for source in shards:
                    index = re.search(r"-(\d{5})-of-00004\.gz$", source.name).group(1)
                    if split == "train":
                        destination = train_root / sample_name / f"examples.tfrecord-{index}-of-00004.gz"
                    else:
                        destination = tune_root / f"tune.{sample_name}.examples.tfrecord-{index}-of-00004.gz"
                    hardlink_readonly_view(source, destination)
                    records.append({"sample_id": sample, "split": split,
                                    "source_path": str(source), "source_sha256": cached_digest(source, source_hash_cache),
                                    "view_path": str(destination), "bytes": destination.stat().st_size})
        site_root.mkdir(parents=True, exist_ok=True)
        (site_root / "cached_shards_provenance.json").write_text(json.dumps({
            "schema_version": 1,
            "site_id": site,
            "assignment_ledger_sha256": digest(ledger_path),
            "source": "preexisting_run600_cached_examples",
            "downloaded": False,
            "examples_regenerated": False,
            "mount_policy": "bind prepared_train_examples and prepared_validation_examples read-only",
            "shard_count": len(records),
            "shards": records,
            "reference_sha256": reference_sha256,
            "parabricks_reference_sha256": parabricks_reference_sha256,
            "example_info_sha256": example_info_sha256,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for directory in (train_root, tune_root):
            if not directory.exists():
                directory.mkdir(parents=True)
        tune_example_info = tune_root / "example_info.json"
        if not tune_example_info.exists() or not os.path.samefile(example_info, tune_example_info):
            shutil.copy2(example_info, tune_example_info)
        tune_records = []
        for shard in sorted(tune_root.glob("tune*.tfrecord-*-of-*.gz")):
            tune_records.append({"name": shard.name, "size_bytes": shard.stat().st_size,
                                 "sha256": digest(shard)})
        validation_manifest = validation_manifests[site]
        existing_manifest_path = tune_root / "validation_examples_manifest.json"
        existing_config_path = tune_root / "tune.dataset_config.pbtxt"
        existing_manifest = None
        if existing_manifest_path.is_file() and existing_config_path.is_file():
            existing_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
            if (existing_manifest.get("site_id") != site
                    or existing_manifest.get("validation_manifest_sha256") != digest(validation_manifest)
                    or existing_manifest.get("shards") != tune_records
                    or existing_manifest.get("reference_sha256") != reference_sha256
                    or existing_manifest.get("example_info_sha256") != example_info_sha256):
                raise ValueError(f"existing {site} tune metadata differs from verified inputs")
            num_examples = existing_manifest.get("num_examples")
            if not isinstance(num_examples, int) or num_examples < 1:
                raise ValueError(f"existing {site} tune metadata has an invalid example count")
        else:
            num_examples = sum(count_tfrecord_examples(tune_root / record["name"]) for record in tune_records)
            (tune_root / "tune.dataset_config.pbtxt").write_text(
                f'name: "{site}_tune"\n'
                f'tfrecord_path: "{tune_root}/tune*.tfrecord-*-of-*.gz"\n'
                f"num_examples: {num_examples}\n", encoding="utf-8")
            (tune_root / "validation_examples_manifest.json").write_text(json.dumps({
                "schema_version": "1", "site_id": site, "reference_build": args.reference_build,
                "validation_manifest_sha256": digest(validation_manifest),
                "reference_sha256": reference_sha256,
                "parabricks_reference_sha256": parabricks_reference_sha256,
                "example_info_sha256": example_info_sha256, "num_examples": num_examples,
                "shards": tune_records, "source": "preexisting_centralized_run600_cached_examples",
                "examples_generated": False,
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    completion = {
        "schema_version": 1,
        "status": "complete",
        "assignment_ledger_sha256": digest(ledger_path),
        "sites": {
            site: {
                "shard_count": json.loads((output_root / site / "cached_shards_provenance.json").read_text())[
                    "shard_count"],
                "validation_manifest_sha256": json.loads((output_root / site / "prepared_validation_examples" /
                                                            "validation_examples_manifest.json").read_text())[
                    "validation_manifest_sha256"],
            }
            for site in SITES
        },
        "downloaded": False,
        "examples_regenerated": False,
    }
    (output_root / "STAGING_COMPLETE.json").write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    incomplete_marker.unlink(missing_ok=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = (json.dumps(source_hash_cache, indent=2, sort_keys=True) + "\n").encode()
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temporary.write_bytes(cache_payload)
        temporary.replace(cache_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
