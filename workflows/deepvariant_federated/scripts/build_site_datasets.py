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
from pathlib import Path
import re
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
    args = ap.parse_args()

    root = args.input_allowlist_root.expanduser().resolve(strict=True)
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
            if row.get("reference_build") != args.expected_build:
                raise SystemExit(f"{manifest}:{row_no}: reference build mismatch")
            region = row.get("region", "")
            if not re.fullmatch(r"[^:\s]+:[0-9]+-[0-9]+", region):
                raise SystemExit(f"{manifest}:{row_no}: invalid region {region!r}")
            values = {key: resolve(root, manifest, row[key]) for key in
                      ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed", "target_bed")}
            if any(not within(path, root) for path in values.values()):
                raise SystemExit(f"{manifest}:{row_no}: data path escapes the site allowlist")

            sample_id = row["sample_id"]
            static = {key: values[key] for key in ("cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index")}
            group = grouped.setdefault(sample_id, {
                "static": static, "target_beds": [], "confident_beds": [], "regions": set(),
            })
            if group["static"] != static:
                raise SystemExit(f"{manifest}:{row_no}: input paths change across windows for {sample_id}")
            group["target_beds"].append(values["target_bed"])
            group["confident_beds"].append(values["confident_bed"])
            group["regions"].add(region)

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
            # The BAM is only an input to make_examples. Remove this large
            # temporary immediately, keeping only the compressed examples
            # needed for the subsequent shuffle.
            bam.unlink(missing_ok=True)
            Path(f"{bam}.bai").unlink(missing_ok=True)
            Path(f"{bam}.csi").unlink(missing_ok=True)

        info = target_dir / "example_info.json"
        shutil.copyfile(args.example_info, info)
        shuffle_prefix = target_dir / f"{role}.shuffled"
        dataset_config = target_dir / f"{role}.dataset_config.pbtxt"
        # Match the centralized Cannon workflow: Parabricks shuffle can exit
        # silently on this cluster, so use Google's pinned r1.10 Beam script
        # in the configured dv_shuffle Python environment.
        command = [str(args.shuffle_python), str(args.shuffle_script),
                   f"--input_pattern_list={','.join(str(path) for path in examples)}",
                   f"--output_pattern_prefix={shuffle_prefix}",
                   f"--output_dataset_config_pbtxt={dataset_config}",
                   f"--output_dataset_name={args.site_id}_{role}",
                   "--runner=DirectRunner", "--direct_num_workers=1",
                   "--job_server_timeout=600"]
        run(command)
        shuffled = sorted(target_dir.glob(f"{role}.shuffled*.tfrecord.gz"))
        if not shuffled or not dataset_config.is_file() or dataset_config.stat().st_size == 0:
            raise SystemExit(f"Parabricks shuffle did not emit a valid {role} dataset; no client update will be returned")
        config_text = dataset_config.read_text(encoding="utf-8")
        if "num_examples:" not in config_text or "tfrecord_path:" not in config_text:
            raise SystemExit(f"invalid DeepVariant dataset config: {dataset_config}")
        for sample_dir in target_dir.iterdir():
            if sample_dir.is_dir() and sample_dir.name != "__pycache__":
                shutil.rmtree(sample_dir)

    print(str(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
