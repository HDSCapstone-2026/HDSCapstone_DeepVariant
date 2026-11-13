#!/usr/bin/env python3
"""Wire the existing centralized small-150 cache into two federated clients.

This helper never downloads CRAMs and never calls make_examples. It verifies
and hard-links the already generated TFRecords, then writes role-separated
manifests for AFR, the mixed non-AFR client (AMR site ID), and central test.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
from collections import Counter

import yaml


SITES = ("AFR", "AMR")
ALL_ROOTS = ("AFR", "AMR", "EAS", "EUR", "SAS", "SERVER_EVAL")
CONTIGS = tuple(f"chr{i}" for i in range(1, 23))
MANIFEST_FIELDS = [
    "sample_id", "individual_id", "family_id", "site_id", "region", "split",
    "data_source_id", "reference_build", "capture_kit", "target_bed",
    "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed",
    "target_bed_sha256", "cram_sha256", "cram_index_sha256", "truth_vcf_sha256",
    "truth_vcf_index_sha256", "confident_bed_sha256",
]
ASSIGNMENT_FIELDS = [
    "sample_id", "individual_id", "family_id", "silo_id", "site_id",
    "effective_split", "cohort_role", "cohort_partition", "family_leakage_check",
]


def table(path: Path, delimiter: str | None = None) -> list[dict[str, str]]:
    delimiter = delimiter or ("\t" if path.suffix.lower() in {".tsv", ".txt"} else ",")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return [{key: (value or "").strip() for key, value in row.items()}
                for row in csv.DictReader(stream, delimiter=delimiter)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hardlink(source: Path, destination: Path) -> Path:
    source = source.expanduser().resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if os.path.samefile(source, destination):
            return destination
        raise SystemExit(f"refusing to replace existing staged file: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def tfrecord_count(path: Path) -> int:
    count = 0
    with gzip.open(path, "rb") as stream:
        while True:
            length = stream.read(8)
            if not length:
                break
            if len(length) != 8:
                raise SystemExit(f"truncated TFRecord length: {path}")
            if len(stream.read(4)) != 4:
                raise SystemExit(f"truncated TFRecord length checksum: {path}")
            remaining = struct.unpack("<Q", length)[0]
            while remaining:
                block = stream.read(min(remaining, 1024 * 1024))
                if not block:
                    raise SystemExit(f"truncated TFRecord payload: {path}")
                remaining -= len(block)
            if len(stream.read(4)) != 4:
                raise SystemExit(f"truncated TFRecord payload checksum: {path}")
            count += 1
    if count < 1:
        raise SystemExit(f"empty TFRecord shard: {path}")
    return count


def read_fai(path: Path) -> dict[str, int]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        result[fields[0]] = int(fields[1])
    return result


def index_sources(roots: list[Path]) -> dict[str, list[Path]]:
    wanted = (".target.cram", ".target.cram.crai", "_exome_truth.vcf.gz",
              "_exome_truth.vcf.gz.tbi", "_exome.targets.bed", "_exome_confident.bed")
    index: dict[str, list[Path]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for current, _, files in os.walk(root, followlinks=False):
            for name in files:
                if name.endswith(wanted):
                    path = Path(current) / name
                    if path.is_file() and path.stat().st_size:
                        index.setdefault(name, []).append(path)
    return index


def choose(index: dict[str, list[Path]], name: str, *, preferred: Path | None = None) -> Path:
    if preferred is not None:
        local = preferred / name
        if local.is_file() and local.stat().st_size:
            return local.resolve(strict=True)
    candidates = index.get(name, [])
    if not candidates:
        raise SystemExit(f"required cached file is missing: {name}; no download or generation was attempted")
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.stat().st_size)).resolve(strict=True)


def bed_intersection_by_contig(target_path: Path, confidence_path: Path, contig: str) -> bytes:
    """Clip a confidence BED to this sample's captured WES intervals."""
    def intervals(path: Path) -> list[tuple[int, int]]:
        values = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) >= 3 and fields[0] == contig:
                    start, end = int(fields[1]), int(fields[2])
                    if start >= 0 and end > start:
                        values.append((start, end))
        return sorted(values)

    target_intervals = intervals(target_path)
    confidence_intervals = intervals(confidence_path)
    clipped = []
    target_idx = confidence_idx = 0
    while target_idx < len(target_intervals) and confidence_idx < len(confidence_intervals):
        target_start, target_end = target_intervals[target_idx]
        confidence_start, confidence_end = confidence_intervals[confidence_idx]
        start, end = max(target_start, confidence_start), min(target_end, confidence_end)
        if end > start:
            clipped.append(f"{contig}\t{start}\t{end}\n")
        if target_end <= confidence_end:
            target_idx += 1
        else:
            confidence_idx += 1
    return "".join(clipped).encode()


def bed_by_contig(path: Path, contig: str) -> bytes:
    lines = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3 and fields[0] == contig:
                start, end = int(fields[1]), int(fields[2])
                if start >= 0 and end > start:
                    lines.append(line if line.endswith("\n") else line + "\n")
    return "".join(lines).encode()


def save_bed(root: Path, content: bytes, cache: dict[tuple[Path, str], Path]) -> Path:
    if not content:
        raise SystemExit("a cached exome BED has no intervals on one of chr1-22")
    digest = hashlib.sha256(content).hexdigest()
    key = (root.resolve(), digest)
    if key not in cache:
        path = root / "derived_beds" / f"{digest}.bed"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        cache[key] = path
    return cache[key]


def write_tsv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def create_placeholder_tool(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body + "\n", encoding="utf-8")
    path.chmod(0o750)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--private-root", type=Path, required=True)
    args = ap.parse_args()
    repo = args.repo.expanduser().resolve(strict=True)
    dv = repo / "workflows/deepvariant_centralized"
    fed = repo / "workflows/deepvariant_federated"
    private = args.private_root.expanduser().resolve(strict=False)
    if private.exists():
        raise SystemExit(f"private root already exists; use a new run directory: {private}")

    train_manifest = table(dv / "src/wes/train_manifest_small.csv")
    split_rows = table(dv / "src/wes/split_small_150.csv")
    test_rows = table(dv / "src/wes/manifest_small_test_giab.csv")
    split_by_sample = {row["sample"]: row for row in split_rows}
    train_by_sample = {row["sample"]: row for row in train_manifest}
    test_samples = {row["sample"] for row in test_rows}
    if len(train_by_sample) != 200 or len(test_samples) != 57 or len(split_by_sample) != 250:
        raise SystemExit("small-150 roster files do not have the expected 200/250/57 unique sample rows")
    if set(train_by_sample) != {row["sample"] for row in split_rows if row["split"] in {"train", "tune"}}:
        raise SystemExit("train_manifest_small.csv differs from the frozen 150/50 split roster")
    split_test = {row["sample"] for row in split_rows if row["split"] == "test"}
    giab_samples = {f"HG{i:03d}" for i in range(1, 8)}
    if test_samples != split_test | giab_samples or test_samples & set(train_by_sample):
        raise SystemExit("locked test roster must equal 50 split_small_150 test IDs plus HG001-HG007")

    site_for: dict[str, str] = {}
    role_for: dict[str, str] = {}
    all_people: list[tuple[str, str, str]] = []
    for sample, row in train_by_sample.items():
        assigned = split_by_sample[sample]
        role = "validation" if assigned["split"] == "tune" else "train"
        site = "AFR" if assigned["superpop"] == "AFR" else "AMR"
        site_for[sample], role_for[sample] = site, role
        all_people.append((sample, site, role))
    for sample in split_test:
        all_people.append((sample, "SERVER_EVAL", "server_eval_test"))
    for sample in sorted(giab_samples):
        if sample not in test_samples:
            raise SystemExit(f"GIAB sample missing from locked test manifest: {sample}")
        all_people.append((sample, "SERVER_EVAL", "server_eval_test"))
    if len(all_people) != 257 or len({sample for sample, _, _ in all_people}) != 257:
        raise SystemExit("expected 257 disjoint samples across train, validation, and test")

    counts = Counter((site, role) for _, site, role in all_people if site in SITES)
    expected = {("AFR", "train"): 74, ("AFR", "validation"): 25,
                ("AMR", "train"): 76, ("AMR", "validation"): 25}
    if {key: counts[key] for key in expected} != expected:
        raise SystemExit(f"frozen allocation differs from the requested AFR/mixed-client roster: {dict(counts)}")
    mixed_train = Counter(split_by_sample[sample]["superpop"] for sample, site, role in all_people
                          if site == "AMR" and role == "train")
    if mixed_train != {"AMR": 73, "EAS": 1, "EUR": 1, "SAS": 1}:
        raise SystemExit(f"mixed client must contain 73 AMR plus one EAS/EUR/SAS train sample: {dict(mixed_train)}")

    work = dv / "work_wes_full"
    source_index = index_sources([work, dv / "giab_truth"])
    examples = dv / "examples_small"
    refs = dv / "refs"
    source_checkpoint = dv / "checkpoints/wes_pretrained"
    required_sources = [
        refs / "GRCh38_full.fa", refs / "GRCh38_full.fa.fai",
        refs / "GRCh38_pb.fa", refs / "GRCh38_pb.fa.fai",
        source_checkpoint / "deepvariant.wes.ckpt.index",
        source_checkpoint / "deepvariant.wes.ckpt.data-00000-of-00001",
        source_checkpoint / "model.example_info.json", dv / "training_config/dv_config.py",
        dv / "containers/deepvariant_latest-gpu.sif", dv / "containers/pb_train_4.3.2-1.sif",
        dv / "containers/parabricks_4.7.1-1.sif", dv / "containers/samtools_latest.sif",
        dv / "containers/bcftools.sif",
    ]
    for path in required_sources:
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"required local runtime/checkpoint file is missing: {path}")

    private.mkdir(parents=True, mode=0o700)
    inputs = {owner: private / "inputs" / owner for owner in ALL_ROOTS}
    for root in inputs.values():
        root.mkdir(parents=True, mode=0o700)
    runtime = private / "runtime"
    runtime.mkdir(mode=0o700)
    experiment = private / "experiments" / "wes_deepvariant_fedprox_small150_v1"
    (experiment / "server").mkdir(parents=True)
    site_configs = private / "site-configs"
    site_configs.mkdir()
    for site in SITES:
        (experiment / "sites" / site).mkdir(parents=True)
        (private / "shared-global-models" / site).mkdir(parents=True)
    roots_path = runtime / "storage_input_roots.json"
    roots_path.write_text(json.dumps({key: str(value) for key, value in inputs.items()}, indent=2) + "\n")
    roots_path.chmod(0o600)

    wrapper = runtime / "bin/apptainer-wrapper"
    create_placeholder_tool(wrapper, 'exec /usr/bin/apptainer "$@"')
    samtools_wrapper = runtime / "bin/samtools-wrapper"
    create_placeholder_tool(samtools_wrapper,
        f'exec /usr/bin/apptainer exec "{dv / "containers/samtools_latest.sif"}" samtools "$@"')
    shuffle_python = runtime / "bin/shuffle-disabled-python"
    create_placeholder_tool(shuffle_python, 'echo "TFRecord shuffle disabled for cached central WES examples" >&2; exit 2')
    shuffle_script = runtime / "deepvariant/r1.10/shuffle_tfrecords_beam.py"
    shuffle_script.parent.mkdir(parents=True, exist_ok=True)
    shuffle_script.write_text("# unused: small-150 directly reuses centralized WES TFRecords\n", encoding="utf-8")
    shuffle_script.chmod(0o440)

    root_files: dict[str, dict[str, Path]] = {}
    for owner, input_root in inputs.items():
        ckpt = input_root / "checkpoints/wes_pretrained"
        refdir = input_root / "reference"
        for source, dest in (
            (refs / "GRCh38_full.fa", refdir / "GRCh38_full.fa"),
            (refs / "GRCh38_full.fa.fai", refdir / "GRCh38_full.fa.fai"),
            (refs / "GRCh38_pb.fa", refdir / "GRCh38_pb.fa"),
            (refs / "GRCh38_pb.fa.fai", refdir / "GRCh38_pb.fa.fai"),
            (source_checkpoint / "deepvariant.wes.ckpt.index", ckpt / "deepvariant.wes.ckpt.index"),
            (source_checkpoint / "deepvariant.wes.ckpt.data-00000-of-00001", ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"),
            (source_checkpoint / "model.example_info.json", ckpt / "model.example_info.json"),
            (dv / "training_config/dv_config.py", ckpt / "dv_config.py"),
        ):
            hardlink(source, dest)
        root_files[owner] = {"reference": refdir / "GRCh38_full.fa",
                             "reference_fai": refdir / "GRCh38_full.fa.fai",
                             "parabricks_reference": refdir / "GRCh38_pb.fa",
                             "parabricks_reference_fai": refdir / "GRCh38_pb.fa.fai",
                             "example_info": ckpt / "model.example_info.json",
                             "dv_config": ckpt / "dv_config.py",
                             "base_checkpoint_index": ckpt / "deepvariant.wes.ckpt.index",
                             "base_checkpoint_data": ckpt / "deepvariant.wes.ckpt.data-00000-of-00001"}

    fai_lengths = read_fai(refs / "GRCh38_full.fa.fai")
    bed_cache: dict[tuple[Path, str], Path] = {}
    checksum_cache: dict[Path, str] = {}
    person_sources: dict[str, dict[str, Path]] = {}
    for sample, site, role in all_people:
        preferred = None
        example_role = "train" if role == "train" else "tune"
        if role in {"train", "validation"}:
            example = examples / f"{sample}_{example_role}.tfrecord-00000-of-00004.gz"
            if not example.is_symlink() and not example.is_file():
                raise SystemExit(f"cached {example_role} TFRecord shard missing for {sample}: {example}")
            if not example.exists():
                raise SystemExit(f"cached {example_role} TFRecord shard link is broken for {sample}: {example}")
            preferred = example.resolve(strict=True).parent
        asset_root = inputs[site] / "assets" / sample
        if sample in giab_samples:
            giab = dv / "giab_truth" / sample
            truth_name = f"{sample}_GRCh38_1_22_v4.2.1_benchmark.vcf.gz"
            truth_source = giab / truth_name
            truth_index_source = giab / f"{truth_name}.tbi"
            confident_source = giab / f"{sample}_GRCh38_1_22_v4.2.1_benchmark.bed"
            if not confident_source.is_file():
                confident_source = giab / f"{sample}_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed"
            if not all(path.is_file() and path.stat().st_size for path in
                       (truth_source, truth_index_source, confident_source)):
                raise SystemExit(f"cached GIAB truth/index/confidence BED missing for {sample}; no download attempted")
        else:
            truth_source = choose(source_index, f"{sample}_exome_truth.vcf.gz", preferred=preferred)
            truth_index_source = choose(source_index, f"{sample}_exome_truth.vcf.gz.tbi", preferred=preferred)
            confident_source = choose(source_index, f"{sample}_exome_confident.bed", preferred=preferred)
        source_files = {
            "truth": truth_source.resolve(strict=True),
            "truth_index": truth_index_source.resolve(strict=True),
            "target": choose(source_index, f"{sample}_exome.targets.bed", preferred=preferred),
            "confident": confident_source,
        }
        # The centralized pipeline deletes its staged CRAM after example
        # generation. Training/tuning consumes the cached TFRecords directly;
        # only the locked test split needs read files for variant calling.
        if role not in {"train", "validation"}:
            source_files["cram"] = choose(source_index, f"{sample}.target.cram", preferred=preferred)
            source_files["cram_index"] = choose(source_index, f"{sample}.target.cram.crai", preferred=preferred)
        staged = {}
        for key, source in source_files.items():
            filename = {"cram": "reads.cram", "cram_index": "reads.cram.crai",
                        "truth": "truth.vcf.gz", "truth_index": "truth.vcf.gz.tbi",
                        "target": "source_targets.bed", "confident": "source_confident.bed"}[key]
            staged[key] = hardlink(source, asset_root / filename)
        person_sources[sample] = staged

        sample_examples = None
        if role in {"train", "validation"}:
            sample_examples = {}
            if role == "train":
                destdir = inputs[site] / "prepared_train_examples" / sample
                destdir.mkdir(parents=True, exist_ok=True)
                for shard in range(4):
                    source = examples / f"{sample}_train.tfrecord-{shard:05d}-of-00004.gz"
                    if not source.exists():
                        raise SystemExit(f"missing cached train shard; refusing to regenerate: {source}")
                    sample_examples[str(shard)] = hardlink(
                        source, destdir / f"examples.tfrecord-{shard:05d}-of-00004.gz")
            else:
                valdir = inputs[site] / "prepared_validation_examples"
                valdir.mkdir(parents=True, exist_ok=True)
                for shard in range(4):
                    source = examples / f"{sample}_tune.tfrecord-{shard:05d}-of-00004.gz"
                    if not source.exists():
                        raise SystemExit(f"missing cached tune shard; refusing to regenerate: {source}")
                    sample_examples[str(shard)] = hardlink(
                        source, valdir / f"tune.{sample}.examples.tfrecord-{shard:05d}-of-00004.gz")

    def path_hash(path: Path) -> str:
        resolved = path.resolve(strict=True)
        if resolved not in checksum_cache:
            checksum_cache[resolved] = sha256(resolved)
        return checksum_cache[resolved]

    manifests: dict[tuple[str, str], Path] = {}
    manifest_rows: dict[tuple[str, str], list[dict[str, str]]] = {}
    for owner in ("AFR", "AMR", "SERVER_EVAL"):
        input_root = inputs[owner]
        output_splits = (("server_eval_test",) if owner == "SERVER_EVAL" else ("train", "validation"))
        for split in output_splits:
            expected_role = split
            members = [(sample, site, role) for sample, site, role in all_people
                       if site == owner and role == expected_role]
            rows = []
            for sample, site, role in members:
                source = person_sources[sample]
                split_label = "test" if role == "server_eval_test" else role
                for contig in CONTIGS:
                    end = fai_lengths.get(contig)
                    if end is None:
                        raise SystemExit(f"reference lacks {contig}")
                    target = save_bed(input_root, bed_by_contig(source["target"], contig), bed_cache)
                    confident_content = (
                        bed_intersection_by_contig(source["target"], source["confident"], contig)
                        if sample in giab_samples else bed_by_contig(source["confident"], contig)
                    )
                    confident = save_bed(input_root, confident_content, bed_cache)
                    rows.append({
                        "sample_id": sample, "individual_id": sample, "family_id": "",
                        "site_id": site, "region": f"{contig}:1-{end}", "split": split,
                        "data_source_id": "GIAB_NIST_v4.2.1" if sample in giab_samples else "1KGP_phase3_WGS_truth",
                        "reference_build": "GRCh38", "capture_kit": "centralized_agilent_WES_default_unverified",
                        "target_bed": str(target),
                        "cram_path": str(source["cram"]) if "cram" in source else "",
                        "cram_index_path": str(source["cram_index"]) if "cram_index" in source else "",
                        "truth_vcf": str(source["truth"]),
                        "truth_vcf_index": str(source["truth_index"]), "confident_bed": str(confident),
                        "target_bed_sha256": path_hash(target),
                        "cram_sha256": path_hash(source["cram"]) if "cram" in source else "",
                        "cram_index_sha256": path_hash(source["cram_index"]) if "cram_index" in source else "",
                        "truth_vcf_sha256": path_hash(source["truth"]),
                        "truth_vcf_index_sha256": path_hash(source["truth_index"]),
                        "confident_bed_sha256": path_hash(confident),
                    })
            name = f"server_eval_test.csv" if owner == "SERVER_EVAL" else f"{owner}_{split}.csv"
            manifest = input_root / "manifests" / name
            write_manifest(manifest, rows)
            manifests[(owner, split)] = manifest
            manifest_rows[(owner, split)] = rows

    # Reuse the cached tune TFRecords as validation examples. The provenance
    # marker binds every shard to the exact site manifest, reference, and
    # example-info file expected by build_site_datasets.py and the client.
    for site in SITES:
        site_root = inputs[site]
        validation_dir = site_root / "prepared_validation_examples"
        validation_manifest = manifests[(site, "validation")]
        shard_records = []
        num_examples = 0
        for shard in sorted(validation_dir.glob("tune*.tfrecord-*-of-*.gz")):
            shard_records.append({"name": shard.name, "size_bytes": shard.stat().st_size,
                                  "sha256": sha256(shard)})
            num_examples += tfrecord_count(shard)
        expected_shards = 4 * expected[(site, "validation")]
        if len(shard_records) != expected_shards:
            raise SystemExit(f"{site}: expected {expected_shards} reused validation shards, found {len(shard_records)}")
        source_info = source_checkpoint / "model.example_info.json"
        shutil.copy2(source_info, validation_dir / "example_info.json")
        (validation_dir / "tune.dataset_config.pbtxt").write_text(
            f'name: "{site}_tune"\n'
            f'tfrecord_path: "{validation_dir}/tune*.tfrecord-*-of-*.gz"\n'
            f"num_examples: {num_examples}\n", encoding="utf-8")
        validation_provenance = {
            "schema_version": "1", "site_id": site, "reference_build": "GRCh38",
            "validation_manifest_sha256": sha256(validation_manifest),
            "reference_sha256": sha256(root_files[site]["reference"]),
            "parabricks_reference_sha256": sha256(root_files[site]["parabricks_reference"]),
            "example_info_sha256": sha256(root_files[site]["example_info"]),
            "num_examples": num_examples, "shards": shard_records,
            "source": "existing_centralized_small150_tune_examples",
            "examples_generated": False,
        }
        (validation_dir / "validation_examples_manifest.json").write_text(
            json.dumps(validation_provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    assignment_rows = []
    for sample, site, role in all_people:
        superpop = "GIAB" if sample in giab_samples else split_by_sample[sample]["superpop"]
        effective = "test" if role == "server_eval_test" else role
        assignment_rows.append({
            "sample_id": sample, "individual_id": sample, "family_id": "",
            "silo_id": f"silo_{site}" if site in SITES else "SERVER_EVAL",
            "site_id": site, "effective_split": effective, "cohort_role": role,
            "cohort_partition": superpop, "family_leakage_check": "NOT_AUDITED",
        })
    audit = {owner: inputs[owner] / "audits/small150" for owner in ALL_ROOTS}
    for owner in ALL_ROOTS:
        audit[owner].mkdir(parents=True, exist_ok=True)
    write_tsv(audit["SERVER_EVAL"] / "cohort_assignments.tsv", ASSIGNMENT_FIELDS, assignment_rows)
    write_tsv(audit["SERVER_EVAL"] / "relatedness_audit.tsv", ["status", "sample_id_1", "sample_id_2"], [])
    diagnostics = {"status": "NOT_AUDITED", "relatedness_violation_count": None,
                   "family_audit_policy": "waived_unverified"}
    (audit["SERVER_EVAL"] / "cohort_diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    for site in SITES:
        local_rows = [row for row in assignment_rows if row["site_id"] == site]
        write_tsv(audit[site] / "cohort_assignments.site_local.tsv", ASSIGNMENT_FIELDS, local_rows)
        write_tsv(audit[site] / "relatedness_audit.site_local.tsv", ["status", "sample_id_1", "sample_id_2"], [])
        (audit[site] / "cohort_diagnostics.site_local.json").write_text(json.dumps(diagnostics, indent=2) + "\n")

    template = yaml.safe_load((fed / "config/federation.small150.yaml").read_text(encoding="utf-8"))
    server_input = inputs["SERVER_EVAL"]
    config_path = server_input / "config/federation.small150.yaml"
    template["evaluation"]["validation_manifest"] = str(inputs["AFR"] / "manifests/AFR_validation.csv")
    template["evaluation"]["test_manifest"] = str(manifests[("SERVER_EVAL", "server_eval_test")])
    template["storage"]["experiment_root"] = str(experiment)
    template["storage"]["scratch_root"] = str(private / "scratch")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
    config_path.chmod(0o440)

    # Put the schema at its final path now; checkpoint validation will write it.
    schema_server = server_input / "checkpoints/wes_pretrained/federated_schema.json"
    schema_server.parent.mkdir(parents=True, exist_ok=True)
    for site in SITES:
        site_root = inputs[site]
        site_ckpt = site_root / "checkpoints/wes_pretrained"
        config = {
            "site_id": site, "federation_config": str(config_path),
            "workflow_entrypoint": str(fed / "dv_federated_pipeline.nf"),
            "nextflow_profile": "local", "nextflow_threads": 2,
            "allow_unisolated_brev_e2e": True,
            "input_allowlist_root": str(site_root), "runtime_allowlist_root": str(repo.parent),
            "storage_input_roots_file": str(roots_path), "experiment_root": str(experiment),
            "output_allowlist_root": str(experiment / "sites" / site),
            "shared_checkpoint_root": str(private / "shared-global-models" / site),
            "train_manifest": str(manifests[(site, "train")]),
            "validation_manifest": str(manifests[(site, "validation")]),
            "skip_tfrecord_shuffle": True,
            "reuse_train_examples_dir": str(site_root / "prepared_train_examples"),
            "reuse_validation_examples_dir": str(site_root / "prepared_validation_examples"),
            "reference": str(root_files[site]["reference"]),
            "parabricks_reference": str(root_files[site]["parabricks_reference"]),
            "reference_fai": str(root_files[site]["reference_fai"]),
            "example_info": str(root_files[site]["example_info"]),
            "dv_config": str(root_files[site]["dv_config"]),
            "base_checkpoint_index": str(root_files[site]["base_checkpoint_index"]),
            "base_checkpoint_data": str(root_files[site]["base_checkpoint_data"]),
            "checkpoint_schema": str(site_ckpt / "federated_schema.json"),
            "silo_assignments": str(audit[site] / "cohort_assignments.site_local.tsv"),
            "relatedness_audit": str(audit[site] / "relatedness_audit.site_local.tsv"),
            "silo_diagnostics": str(audit[site] / "cohort_diagnostics.site_local.json"),
            "runtime": {
                "make_examples_image": str(dv / "containers/pb_train_4.3.2-1.sif"),
                "training_image": str(dv / "containers/deepvariant_latest-gpu.sif"),
                "samtools_executable": str(samtools_wrapper),
                "singularity_executable": str(wrapper),
                "shuffle_python": str(shuffle_python), "shuffle_script": str(shuffle_script),
            },
        }
        path = site_configs / f"{site}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        path.chmod(0o600)

    # Preserve an auditable list of links and note that this setup did not fetch or generate examples.
    summary = {
        "status": "reused_cached_inputs",
        "data_downloaded": False,
        "examples_generated": False,
        "cohort_counts": {"train": 150, "validation": 50, "test_1kgp": 50, "test_giab": 7},
        "site_counts": {f"{site}_{role}": counts[(site, role)] for site in SITES for role in ("train", "validation")},
        "train_example_shards_reused": sum(expected[(site, "train")] * 4 for site in SITES),
        "validation_example_shards_reused": sum(expected[(site, "validation")] * 4 for site in SITES),
        "validation_examples_by_site": {
            site: json.loads((inputs[site] / "prepared_validation_examples" /
                              "validation_examples_manifest.json").read_text())
            ["num_examples"] for site in SITES
        },
        "manifests": {f"{owner}_{split}": str(path) for (owner, split), path in manifests.items()},
        "private_root": str(private),
        "federation_config": str(config_path),
        "site_config_dir": str(site_configs),
        "server_input_root": str(server_input),
        "runtime_root": str(repo.parent),
    }
    summary_path = private / "small150_reuse_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
