#!/usr/bin/env python3
"""Build one central or site allocation's train/tune TFRecords from manifests.

This controller runs on the corresponding central or site allocation. It
streams only manifest-listed CRAM intervals, calls the pinned Parabricks
make_examples image, then shuffles each role and writes the DeepVariant
dataset config files. Paths are checked again here because this script is the
last boundary before reading labels.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gzip
import json
from pathlib import Path
import re
import struct
import shutil
import subprocess
import sys

from bed_utils import merge_bed_files


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
        return True
    except (ValueError, OSError):
        return False


def table(path: Path) -> list[dict[str, str]]:
    delim = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{key: (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(stream, delimiter=delim)]


def resolve(path: Path, manifest: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = manifest.parent / candidate
    return candidate.resolve(strict=True)


def run(command: list[str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _skip_exact(stream, size: int, label: str) -> None:
    remaining = size
    while remaining:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise SystemExit(f"truncated TFRecord frame in {label}")
        remaining -= len(chunk)


def _count_tfrecord_shard(path: Path) -> int:
    count = 0
    try:
        with gzip.open(path, "rb") as stream:
            while True:
                length_bytes = stream.read(8)
                if not length_bytes:
                    break
                if len(length_bytes) != 8:
                    raise SystemExit(f"truncated TFRecord length in {path}")
                _skip_exact(stream, 4, str(path))  # length CRC
                payload_size = struct.unpack("<Q", length_bytes)[0]
                _skip_exact(stream, payload_size, str(path))
                _skip_exact(stream, 4, str(path))  # payload CRC
                count += 1
    except (OSError, EOFError) as exc:
        raise SystemExit(f"could not read TFRecord shard {path}: {exc}") from exc
    if count < 1:
        raise SystemExit(f"TFRecord shard contains no examples: {path}")
    return count


def count_tfrecord_examples(paths: list[Path], *, workers: int = 1) -> int:
    """Count framed records in parallel without running the external shuffle."""
    if not paths:
        return 0
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(paths)))) as pool:
        return sum(pool.map(_count_tfrecord_shard, paths))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path, *, prefer_symlink: bool = False) -> None:
    if prefer_symlink:
        destination.symlink_to(source)
        return
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def main() -> int:
    ap = argparse.ArgumentParser()
    for name in ("train-manifest", "validation-manifest", "reference", "parabricks-reference", "reference-fai",
                 "input-allowlist-root", "runtime-allowlist-root", "output-dir",
                 "make-examples-image", "samtools", "singularity", "shuffle-python", "shuffle-script"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--site-id", required=True)
    ap.add_argument("--example-info", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--expected-build", required=True)
    ap.add_argument("--reuse-train-examples-dir", type=Path)
    ap.add_argument("--reuse-validation-examples-dir", type=Path)
    ap.add_argument("--assignment-id")
    ap.add_argument("--reuse-train-examples-digest")
    ap.add_argument("--reuse-validation-examples-digest")
    ap.add_argument("--cached-counts-cache", type=Path)
    ap.add_argument("--skip-shuffle", action="store_true",
                    help="use the original TFRecord shards directly (the centralized WES path does this)")
    args = ap.parse_args()

    root = args.input_allowlist_root.expanduser().resolve(strict=True)
    reuse_train_dir = None
    if args.reuse_train_examples_dir is not None:
        reuse_train_dir = args.reuse_train_examples_dir.expanduser().resolve(strict=True)
        if not reuse_train_dir.is_dir() or not within(reuse_train_dir, root):
            raise SystemExit("reused training examples must be a directory inside the site input allowlist")
        if not args.skip_shuffle:
            raise SystemExit("reusing train examples requires --skip-shuffle")
    reuse_validation_dir = None
    if args.reuse_validation_examples_dir is not None:
        reuse_validation_dir = args.reuse_validation_examples_dir.expanduser().resolve(strict=True)
        if not reuse_validation_dir.is_dir() or not within(reuse_validation_dir, root):
            raise SystemExit("reused validation examples must be a directory inside the site input allowlist")
        if not args.skip_shuffle:
            raise SystemExit("reusing validation examples requires --skip-shuffle")
    cached_examples_only = reuse_train_dir is not None and reuse_validation_dir is not None
    runtime_root = args.runtime_allowlist_root.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve(strict=False)
    for label, path in (("train manifest", args.train_manifest), ("validation manifest", args.validation_manifest),
                        ("reference", args.reference), ("Parabricks reference", args.parabricks_reference),
                        ("reference FAI", args.reference_fai),
                        ("example info", args.example_info)):
        if not within(path, root):
            raise SystemExit(f"{label} escapes the site input allowlist")
    if args.threads < 1:
        raise SystemExit("threads must be positive")
    if not args.singularity.is_file() or not args.make_examples_image.is_file():
        raise SystemExit("Singularity executable or pinned Parabricks training image is missing")
    if not args.samtools.is_file():
        raise SystemExit("samtools executable is missing")
    for label, path in (("shuffle Python", args.shuffle_python), ("DeepVariant shuffle script", args.shuffle_script)):
        if not within(path, runtime_root) or not path.is_file():
            raise SystemExit(f"{label} is missing or escapes the runtime allowlist")
    output.mkdir(parents=True, exist_ok=False)

    rows_by_split = {
        "train": table(args.train_manifest),
        "tune": table(args.validation_manifest),
    }
    if not rows_by_split["train"] or not rows_by_split["tune"]:
        raise SystemExit("training allocation needs non-empty train and validation manifests")
    cached_counts = None
    if args.cached_counts_cache is not None:
        if not cached_examples_only or not args.assignment_id:
            raise SystemExit("cached example-count reuse requires RUN1050 assignment identity and both shard views")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.assignment_id):
            raise SystemExit("assignment ID is not a safe cache key")
        if not re.fullmatch(r"[0-9a-f]{64}", args.reuse_train_examples_digest or ""):
            raise SystemExit("audited training-shard digest is missing or invalid")
        if not re.fullmatch(r"[0-9a-f]{64}", args.reuse_validation_examples_digest or ""):
            raise SystemExit("audited tune-shard digest is missing or invalid")
        if args.cached_counts_cache.is_file():
            try:
                cached_counts = json.loads(args.cached_counts_cache.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(f"cached example-count attestation is invalid: {exc}") from exc
            expected = {
                "schema_version": 1,
                "status": "validated",
                "site_id": args.site_id,
                "assignment_id": args.assignment_id,
                "train_manifest_sha256": sha256_file(args.train_manifest),
                "validation_manifest_sha256": sha256_file(args.validation_manifest),
                "train_shards_sha256": args.reuse_train_examples_digest,
                "tune_shards_sha256": args.reuse_validation_examples_digest,
            }
            if any(cached_counts.get(key) != value for key, value in expected.items()):
                raise SystemExit("cached example-count attestation does not match the frozen manifests or shard views")
            if (not isinstance(cached_counts.get("num_train_examples"), int)
                    or cached_counts["num_train_examples"] < 1
                    or not isinstance(cached_counts.get("num_tune_examples"), int)
                    or cached_counts["num_tune_examples"] < 1):
                raise SystemExit("cached example-count attestation has invalid example totals")
    role_example_counts: dict[str, int] = {}
    for role, rows in rows_by_split.items():
        manifest = args.train_manifest if role == "train" else args.validation_manifest
        target_dir = output / role
        target_dir.mkdir()
        examples = []
        grouped: dict[str, dict[str, object]] = {}
        for row_no, row in enumerate(rows, 2):
            expected_split = "train" if role == "train" else "validation"
            if row.get("split") != expected_split or row.get("site_id") != args.site_id:
                raise SystemExit(f"{manifest}:{row_no}: split or site ID changed after manifest validation")
            if row.get("reference_build") not in (None, "", args.expected_build):
                raise SystemExit(f"{manifest}:{row_no}: reference build mismatch")
            if cached_examples_only:
                if not row.get("sample_id"):
                    raise SystemExit(f"{manifest}:{row_no}: sample_id is required for cached examples")
                forbidden = {"cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index",
                             "confident_bed", "target_bed"}.intersection(row)
                if forbidden:
                    raise SystemExit(
                        f"{manifest}:{row_no}: cached-shards-only manifest exposes raw path columns: "
                        f"{sorted(forbidden)}"
                    )
                sample_id = row["sample_id"]
                if sample_id in grouped:
                    raise SystemExit(f"{manifest}:{row_no}: duplicate sample in cached manifest: {sample_id}")
                grouped[sample_id] = {"static": {}, "target_beds": [],
                                      "confident_beds": [], "regions": set()}
                continue
            region = row.get("region", "")
            if not re.fullmatch(r"[^:\s]+:[0-9]+-[0-9]+", region):
                raise SystemExit(f"{manifest}:{row_no}: invalid region {region!r}")
            reuse_role_dir = reuse_train_dir if role == "train" else reuse_validation_dir
            values = {}
            for key in ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed", "target_bed"):
                if key in {"cram_path", "cram_index_path"} and not row.get(key, "") and reuse_role_dir is not None:
                    continue
                values[key] = resolve(root, manifest, row[key])
            if any(not within(path, root) for path in values.values()):
                raise SystemExit(f"{manifest}:{row_no}: data path escapes the site allowlist")

            sample_id = row["sample_id"]
            static = {key: values[key] for key in ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index")
                      if key in values}
            group = grouped.setdefault(sample_id, {
                "static": static, "target_beds": [], "confident_beds": [], "regions": set(),
            })
            if group["static"] != static:
                raise SystemExit(f"{manifest}:{row_no}: input paths change across windows for {sample_id}")
            group["target_beds"].append(values["target_bed"])
            group["confident_beds"].append(values["confident_bed"])
            group["regions"].add(region)

        if role == "train" and reuse_train_dir is not None:
            expected_samples = {re.sub(r"[^A-Za-z0-9_.-]", "_", sample_id) for sample_id in grouped}
            actual_samples = {path.name for path in reuse_train_dir.iterdir() if path.is_dir()}
            if actual_samples != expected_samples:
                raise SystemExit(
                    f"reused train sample folders differ from the manifest: "
                    f"missing={sorted(expected_samples - actual_samples)}, "
                    f"unexpected={sorted(actual_samples - expected_samples)}"
                )
            for sample in sorted(expected_samples):
                source_dir = reuse_train_dir / sample
                shards = sorted(source_dir.glob("examples.tfrecord-*-of-*.gz"))
                shard_indices = []
                for shard in shards:
                    match = re.fullmatch(r"examples\.tfrecord-(\d+)-of-(\d+)\.gz", shard.name)
                    if not match or not within(shard, root) or shard.stat().st_size == 0:
                        raise SystemExit(f"invalid or out-of-root reused shard: {shard}")
                    shard_indices.append((int(match.group(1)), int(match.group(2))))
                if len(shards) != 4 or set(shard_indices) != {(i, 4) for i in range(4)}:
                    raise SystemExit(f"expected four complete train shards for {sample}, found {len(shards)}")
                for shard in shards:
                    destination = target_dir / f"train.{sample}.{shard.name}"
                    link_or_copy(shard, destination, prefer_symlink=cached_examples_only)
                    examples.append(destination)
        elif role == "tune" and reuse_validation_dir is not None:
            expected_samples = {re.sub(r"[^A-Za-z0-9_.-]", "_", sample_id) for sample_id in grouped}
            marker_path = reuse_validation_dir / "validation_examples_manifest.json"
            source_info = reuse_validation_dir / "example_info.json"
            if not marker_path.is_file() or not source_info.is_file():
                raise SystemExit("reused validation examples need their provenance manifest and example_info.json")
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(f"could not read validation reuse manifest: {exc}") from exc
            if (marker.get("schema_version") != "1" or marker.get("site_id") != args.site_id
                    or marker.get("reference_build") != args.expected_build
                    or marker.get("validation_manifest_sha256") != sha256_file(args.validation_manifest)
                    or (cached_counts is None and (
                        marker.get("reference_sha256") != sha256_file(args.reference)
                        or marker.get("parabricks_reference_sha256") != sha256_file(args.parabricks_reference)
                        or marker.get("example_info_sha256") != sha256_file(args.example_info)
                        or sha256_file(source_info) != sha256_file(args.example_info)))
                    or (cached_counts is not None and (
                        marker.get("reference_sha256") != cached_counts.get("reference_sha256")
                        or marker.get("parabricks_reference_sha256") != cached_counts.get("parabricks_reference_sha256")
                        or marker.get("example_info_sha256") != cached_counts.get("example_info_sha256")
                        or cached_counts.get("source_example_info_sha256") != marker.get("example_info_sha256")))):
                raise SystemExit("reused validation examples do not match this site's manifest, build, or example_info")
            shard_records = marker.get("shards")
            if not isinstance(shard_records, list) or not shard_records:
                raise SystemExit("validation reuse manifest has no shard records")
            expected_records = {item.get("name"): item for item in shard_records
                                if isinstance(item, dict) and isinstance(item.get("name"), str)}
            if len(expected_records) != len(shard_records):
                raise SystemExit("validation reuse manifest contains invalid or duplicate shard records")
            actual_shards = sorted(reuse_validation_dir.glob("tune*.tfrecord-*-of-*.gz"))
            if {path.name for path in actual_shards} != set(expected_records):
                raise SystemExit("reused validation shard files differ from the provenance manifest")
            for sample in sorted(expected_samples):
                shards = sorted(reuse_validation_dir.glob(f"tune.{sample}.examples.tfrecord-*-of-*.gz"))
                shard_indices = []
                shard_count = None
                for shard in shards:
                    match = re.fullmatch(rf"tune\.{re.escape(sample)}\.examples\.tfrecord-(\d+)-of-(\d+)\.gz", shard.name)
                    if not match or not within(shard, root) or shard.stat().st_size == 0:
                        raise SystemExit(f"invalid or out-of-root reused validation shard: {shard}")
                    index, total = int(match.group(1)), int(match.group(2))
                    if shard_count is None:
                        shard_count = total
                    if total != shard_count:
                        raise SystemExit(f"inconsistent validation shard count for {sample}")
                    shard_indices.append(index)
                    record = expected_records.get(shard.name, {})
                    if (record.get("size_bytes") != shard.stat().st_size
                            or (cached_counts is None and record.get("sha256") != sha256_file(shard))):
                        raise SystemExit(f"validation shard checksum or size mismatch: {shard}")
                    destination = target_dir / shard.name
                    link_or_copy(shard, destination, prefer_symlink=cached_examples_only)
                    examples.append(destination)
                if not shards or set(shard_indices) != set(range(shard_count or 0)):
                    raise SystemExit(f"incomplete validation shards for {sample}")
            source_config = (reuse_validation_dir / "tune.dataset_config.pbtxt").read_text(encoding="utf-8")
            match_examples = re.search(r"(?m)^num_examples:\s*(\d+)\s*$", source_config)
            expected_count = marker.get("num_examples")
            if (f'name: "{args.site_id}_tune"' not in source_config or not match_examples
                    or int(match_examples.group(1)) != expected_count):
                raise SystemExit("reused validation dataset config does not match its provenance manifest")
            if cached_counts is None:
                if count_tfrecord_examples(examples, workers=args.threads) != expected_count:
                    raise SystemExit("reused validation TFRecord count differs from its provenance manifest")
            elif int(expected_count) != cached_counts["num_tune_examples"]:
                raise SystemExit("cached tune example count differs from the frozen staging provenance")
        else:
            for sample_id, group in grouped.items():
                sample = re.sub(r"[^A-Za-z0-9_.-]", "_", sample_id)
                sample_dir = target_dir / sample
                sample_dir.mkdir()
                static = group["static"]
                cram = sample_dir / "reads.cram"
                cram_index = sample_dir / "reads.cram.crai"
                cram.symlink_to(static["cram_path"])
                cram_index.symlink_to(static["cram_index_path"])
                bam = sample_dir / "reads.bam"
                run([str(args.samtools), "view", "-b", "-@", str(args.threads), "-T",
                     str(args.reference), "-o", str(bam), str(cram)])
                run([str(args.samtools), "index", "-@", str(args.threads), str(bam)])
                truth = sample_dir / "truth.vcf.gz"
                truth_index = sample_dir / "truth.vcf.gz.tbi"
                confident = sample_dir / "confident.bed"
                truth.symlink_to(static["truth_vcf"])
                truth_index.symlink_to(static["truth_vcf_index"])
                merged_targets = sample_dir / "capture_targets.bed"
                merge_bed_files(group["target_beds"], merged_targets, args.reference_fai)
                merge_bed_files(group["confident_beds"], confident, args.reference_fai)
                example_prefix = sample_dir / "examples.tfrecord.gz"
                bind = f"{root}:{root},{output}:{output}"
                command = [str(args.singularity), "exec", "--nv", "--bind", bind,
                           str(args.make_examples_image), "pbrun", "make_examples",
                           "--ref", str(args.parabricks_reference), "--reads", str(bam),
                           "--truth-variants", str(truth), "--confident-regions", str(confident),
                           "--interval-file", str(merged_targets), "--use-wes-model",
                           "--examples", str(example_prefix),
                           "--disable-use-window-selector-model", "--channel-insert-size",
                           "--num-gpus", "1", "--num-streams-per-gpu", "2",
                           "--num-cpu-threads-per-stream", str(max(1, args.threads // 2))]
                run(command)
                shards = sorted(sample_dir.glob("examples.tfrecord-*.gz"))
                if not shards or any(not shard.is_file() or shard.stat().st_size == 0 for shard in shards):
                    raise SystemExit(f"Parabricks emitted no complete example shards for {sample_id}")
                examples.extend(shards)
                bam.unlink(missing_ok=True)
                Path(f"{bam}.bai").unlink(missing_ok=True)
                Path(f"{bam}.csi").unlink(missing_ok=True)

        info = target_dir / "example_info.json"
        shutil.copyfile(args.example_info, info)
        dataset_config = target_dir / f"{role}.dataset_config.pbtxt"
        if args.skip_shuffle:
            direct_examples = []
            for shard in examples:
                if shard.parent == target_dir:
                    direct_examples.append(shard)
                    continue
                sample = shard.parent.name
                destination = target_dir / f"{role}.{sample}.{shard.name}"
                link_or_copy(shard, destination, prefer_symlink=cached_examples_only)
                direct_examples.append(destination)
            examples = direct_examples
            if cached_counts is not None:
                num_examples = (cached_counts["num_train_examples"] if role == "train"
                                else cached_counts["num_tune_examples"])
            else:
                num_examples = count_tfrecord_examples(examples, workers=args.threads)
            role_example_counts[role] = num_examples
            record_pattern = target_dir / f"{role}*.tfrecord-*-of-*.gz"
            dataset_config.write_text(
                f'name: "{args.site_id}_{role}"\n'
                f'tfrecord_path: "{record_pattern}"\n'
                f'num_examples: {num_examples}\n',
                encoding="utf-8",
            )
        else:
            shuffle_prefix = target_dir / f"{role}.shuffled"
            command = [str(args.shuffle_python), str(args.shuffle_script),
                       f"--input_pattern_list={','.join(str(path) for path in examples)}",
                       f"--output_pattern_prefix={shuffle_prefix}",
                       f"--output_dataset_config_pbtxt={dataset_config}",
                       f"--output_dataset_name={args.site_id}_{role}",
                       "--runner=DirectRunner", "--direct_num_workers=1",
                       "--job_server_timeout=600"]
            run(command)
            shuffled = sorted(target_dir.glob(f"{role}.shuffled*.tfrecord.gz"))
            if not shuffled:
                raise SystemExit(f"shuffle did not emit a valid {role} dataset; no client update will be returned")
        if not dataset_config.is_file() or dataset_config.stat().st_size == 0:
            raise SystemExit(f"dataset config is missing for {role}; no client update will be returned")
        config_text = dataset_config.read_text(encoding="utf-8")
        if "num_examples:" not in config_text or "tfrecord_path:" not in config_text:
            raise SystemExit(f"invalid DeepVariant dataset config: {dataset_config}")
        for sample_dir in target_dir.iterdir():
            if sample_dir.is_dir() and sample_dir.name != "__pycache__":
                shutil.rmtree(sample_dir)

    if args.cached_counts_cache is not None and cached_counts is None:
        marker = json.loads((reuse_validation_dir / "validation_examples_manifest.json").read_text(encoding="utf-8"))
        cache_payload = {
            "schema_version": 1, "status": "validated", "site_id": args.site_id,
            "assignment_id": args.assignment_id,
            "train_manifest_sha256": sha256_file(args.train_manifest),
            "validation_manifest_sha256": sha256_file(args.validation_manifest),
            "train_shards_sha256": args.reuse_train_examples_digest,
            "tune_shards_sha256": args.reuse_validation_examples_digest,
            "num_train_examples": role_example_counts["train"],
            "num_tune_examples": role_example_counts["tune"],
            "reference_sha256": marker["reference_sha256"],
            "parabricks_reference_sha256": marker["parabricks_reference_sha256"],
            "example_info_sha256": marker["example_info_sha256"],
            "source_example_info_sha256": marker["example_info_sha256"],
        }
        args.cached_counts_cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.cached_counts_cache.with_suffix(args.cached_counts_cache.suffix + ".tmp")
        temporary.write_text(json.dumps(cache_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(args.cached_counts_cache)

    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
