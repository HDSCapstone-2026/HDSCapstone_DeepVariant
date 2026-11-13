#!/usr/bin/env python3
"""Stage stage-35 WES inputs into independent site and test roots.

This is a staging-only command. It follows the centralized ``wes_cohort``
interval choices: CRAMs are filtered to the shared capture BED, labels are
extracted across the shared 1KGP exome BED, and per-region confidence intervals
are the intersection of those BEDs. It writes owner-specific inventory
tables; it does not train, call variants, or evaluate the locked test set.

The stage-35 pilot may use the same shared BEDs as the centralized profile.
That reproduces the centralized workflow's assumptions, not sample-specific
capture/callability verification; the audit records this distinction.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")
REQUIRED_OWNERS = set(SITES) | {"SERVER_EVAL"}
OPTIONAL_OWNERS = {"CENTRAL_BASELINE"}
INVENTORY_FIELDS = (
    "sample_id", "region", "data_source_id", "reference_build", "capture_kit",
    "target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index",
    "confident_bed", "target_bed_sha256", "cram_sha256", "cram_index_sha256",
    "truth_vcf_sha256", "truth_vcf_index_sha256", "confident_bed_sha256",
)
CHECKSUM_FIELDS = {
    "target_bed": "target_bed_sha256",
    "cram_path": "cram_sha256",
    "cram_index_path": "cram_index_sha256",
    "truth_vcf": "truth_vcf_sha256",
    "truth_vcf_index": "truth_vcf_index_sha256",
    "confident_bed": "confident_bed_sha256",
}
METADATA_FIELDS = {
    "sample_id", "capture_kit", "target_bed", "callable_bed", "data_source_id", "reference_build",
    "target_bed_coordinate_system", "callable_bed_coordinate_system", "metadata_basis",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"TSV has no header: {path}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_file(path: str | Path, label: str) -> Path:
    result = Path(path).expanduser().resolve(strict=True)
    if not result.is_file() or result.stat().st_size == 0:
        raise ValueError(f"{label} is missing or empty: {result}")
    return result


def normalize_contig(name: str, supported: set[str]) -> str | None:
    candidate = name if name.startswith("chr") else f"chr{name}"
    return candidate if candidate in supported else None


def read_bed(path: Path, supported: set[str], lengths: dict[str, int]) -> dict[str, list[tuple[int, int]]]:
    result: dict[str, list[tuple[int, int]]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                raise ValueError(f"malformed BED line {line_no}: {path}")
            contig = normalize_contig(fields[0], supported)
            if contig is None:
                continue
            start, end = int(fields[1]), int(fields[2])
            if start < 0 or end <= start or end > lengths[contig]:
                raise ValueError(f"invalid/out-of-reference BED interval at {path}:{line_no}")
            result.setdefault(contig, []).append((start, end))
    return {contig: merge_intervals(intervals) for contig, intervals in result.items()}


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def intersect_beds(
    target: dict[str, list[tuple[int, int]]],
    callable_regions: dict[str, list[tuple[int, int]]],
) -> dict[str, list[tuple[int, int]]]:
    result: dict[str, list[tuple[int, int]]] = {}
    for contig in sorted(set(target) & set(callable_regions)):
        left, right = target[contig], callable_regions[contig]
        i = j = 0
        intersections: list[tuple[int, int]] = []
        while i < len(left) and j < len(right):
            start, end = max(left[i][0], right[j][0]), min(left[i][1], right[j][1])
            if start < end:
                intersections.append((start, end))
            if left[i][1] <= right[j][1]:
                i += 1
            else:
                j += 1
        if intersections:
            result[contig] = merge_intervals(intersections)
    return result


def read_fai(path: Path) -> dict[str, int]:
    lengths: dict[str, int] = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                raise ValueError(f"malformed FAI line {line_no}: {path}")
            lengths[fields[0]] = int(fields[1])
    return lengths


def window_rows(
    targets: dict[str, list[tuple[int, int]]],
    eligible: dict[str, list[tuple[int, int]]],
    lengths: dict[str, int],
    width: int,
) -> list[tuple[str, int, int, list[tuple[int, int]], list[tuple[int, int]]]]:
    """Group target/callable intersections into bounded execution windows."""
    rows = []
    for contig in sorted(eligible, key=lambda value: int(value.removeprefix("chr"))):
        buckets: dict[int, list[tuple[int, int]]] = {}
        for start, end in eligible[contig]:
            cursor = start
            while cursor < end:
                window_start = (cursor // width) * width
                window_end = min(window_start + width, lengths[contig])
                chunk_end = min(end, window_end)
                buckets.setdefault(window_start, []).append((cursor, chunk_end))
                cursor = chunk_end
        for window_start, confidence_parts in sorted(buckets.items()):
            window_end = min(window_start + width, lengths[contig])
            target_parts = []
            for start, end in targets.get(contig, []):
                clipped = (max(start, window_start), min(end, window_end))
                if clipped[0] < clipped[1]:
                    target_parts.append(clipped)
            conf_parts = merge_intervals(confidence_parts)
            region = f"{contig}:{window_start + 1}-{window_end}"
            rows.append((region, window_start, window_end, merge_intervals(target_parts), conf_parts))
    return rows


def parse_roots(path: Path) -> dict[str, Path]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(raw, dict) or not REQUIRED_OWNERS.issubset(raw)
            or set(raw) - (REQUIRED_OWNERS | OPTIONAL_OWNERS)):
        raise ValueError("root map must contain SERVER_EVAL and all five sites; CENTRAL_BASELINE is optional")
    roots = {}
    for owner, value in raw.items():
        root = Path(value).expanduser()
        if not root.is_absolute():
            raise ValueError(f"storage root {owner} must be absolute: {value}")
        roots[owner] = root.resolve(strict=True)
        if not roots[owner].is_dir():
            raise ValueError(f"storage root is not a directory: {owner}: {root}")
        mode = roots[owner].stat().st_mode
        if not (mode & stat.S_ISGID) or mode & 0o007 or (mode & 0o050) != 0o050:
            raise ValueError(
                f"storage root {owner} must be setgid, group-readable/traversable, and deny other access: {root}"
            )
        if not os.access(roots[owner], os.W_OK | os.X_OK):
            raise ValueError(f"staging identity needs write/traverse access to pre-provisioned root {owner}: {root}")
    for owner, root in roots.items():
        for other, other_root in roots.items():
            if owner == other:
                continue
            try:
                root.relative_to(other_root)
            except ValueError:
                pass
            else:
                raise ValueError(f"storage roots overlap or nest: {owner} and {other}")
            try:
                other_root.relative_to(root)
            except ValueError:
                pass
            else:
                raise ValueError(f"storage roots overlap or nest: {owner} and {other}")
    return roots


def parse_cram_map(path: Path) -> dict[str, str]:
    mapping = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2 or not fields[0] or not fields[1].startswith(("https://", "http://")):
                raise ValueError(f"invalid CRAM map row {line_no}: {path}")
            if fields[0] in mapping:
                raise ValueError(f"duplicate CRAM map sample: {fields[0]}")
            mapping[fields[0]] = fields[1]
    return mapping


def run(command: list[str], *, capture: bool = False) -> str:
    result = subprocess.run(command, check=True, text=True,
                            stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.PIPE if capture else None)
    return result.stdout if capture else ""


class Containers:
    def __init__(self, singularity: str, samtools_image: Path, bcftools_image: Path, binds: list[str]):
        self.prefix = [singularity, "exec"]
        for bind in binds:
            self.prefix.extend(["--bind", bind])
        self.samtools_image = str(samtools_image)
        self.bcftools_image = str(bcftools_image)

    def samtools(self, *args: str, capture: bool = False) -> str:
        return run(self.prefix + [self.samtools_image, "samtools", *map(str, args)], capture=capture)

    def bcftools(self, *args: str, capture: bool = False) -> str:
        return run(self.prefix + [self.bcftools_image, "bcftools", *map(str, args)], capture=capture)


def curl_content_length(url: str) -> int:
    headers = run(["curl", "-fsSIL", "--retry", "3", url], capture=True)
    values = re.findall(r"(?im)^content-length:\s*(\d+)\s*$", headers)
    if not values or int(values[-1]) <= 0:
        raise ValueError(f"could not determine remote CRAM size: {url}")
    return int(values[-1])


def download_ranged(url: str, destination: Path, workers: int = 8) -> None:
    length = curl_content_length(url)
    count = min(workers, length)
    ranges = []
    for index in range(count):
        start = (index * length) // count
        end = ((index + 1) * length) // count - 1
        part = destination.with_name(f"{destination.name}.part{index:02d}")

        ranges.append((start, end, part))

    def fetch_part(item: tuple[int, int, Path]) -> Path:
        start, end, part = item
        run(["curl", "-fLsS", "--retry", "5", "-r", f"{start}-{end}", "-o", str(part), url])
        expected = end - start + 1
        if part.stat().st_size != expected:
            raise ValueError(f"short CRAM download range {start}-{end} from {url}")
        return part

    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        parts = list(pool.map(fetch_part, ranges))
    with destination.open("wb") as output:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            part.unlink()
    if destination.stat().st_size != length:
        raise ValueError(f"downloaded CRAM size mismatch for {url}")


def ensure_owner_directories(parent: Path, root: Path) -> None:
    """Create owner subdirectories without changing the pre-provisioned root."""
    resolved_parent = parent.resolve(strict=False)
    resolved_root = root.resolve(strict=True)
    try:
        relative = resolved_parent.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"staged destination escapes owner root: {parent} outside {root}") from exc
    parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    current = resolved_root
    for part in relative.parts:
        current = current / part
        # Owner-group read/execute only; no access for other accounts. Root ACLs
        # must assign this group to the intended central/site/server identity.
        os.chmod(current, 0o2750)


def atomic_copy(source: Path, destination: Path, root: Path) -> None:
    ensure_owner_directories(destination.parent, root)
    if destination.exists():
        if destination.is_file() and sha256(destination) == sha256(source):
            os.chmod(destination, 0o440)
            return
        raise FileExistsError(f"refusing to replace different staged input: {destination}")
    with tempfile.NamedTemporaryFile(prefix=f".{destination.name}.", dir=destination.parent, delete=False) as stream:
        temp_path = Path(stream.name)
    try:
        shutil.copy2(source, temp_path)
        # Read-only for owner and the root's restricted group, never world-readable.
        os.chmod(temp_path, 0o440)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def write_bed(path: Path, contig: str, intervals: Iterable[tuple[int, int]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for start, end in intervals:
            stream.write(f"{contig}\t{start}\t{end}\n")


def validate_cram_sample(tools: Containers, cram: Path, sample: str) -> None:
    header = tools.samtools("view", "-H", str(cram), capture=True)
    sample_names = set(re.findall(r"(?:^|\t)SM:([^\t\n]+)", header, flags=re.MULTILINE))
    if sample not in sample_names:
        raise ValueError(f"CRAM read-group sample IDs {sorted(sample_names)} do not include assigned sample {sample}")


def extract_sample_labels(
    tools: Containers,
    sample: str,
    label_regions: dict[str, list[tuple[int, int]]],
    label_files: dict[str, Path],
    work: Path,
    output_vcf: Path,
) -> None:
    parts = []
    for contig in sorted(label_regions, key=lambda value: int(value.removeprefix("chr"))):
        source = label_files[contig]
        header = tools.bcftools("view", "-h", str(source), capture=True)
        source_contigs = set(re.findall(r"^##contig=<ID=([^,>]+)", header, flags=re.MULTILINE))
        if sample not in tools.bcftools("query", "-l", str(source), capture=True).splitlines():
            raise ValueError(f"sample {sample} is absent from WGS label VCF {source}")
        source_contig = contig if contig in source_contigs else contig.removeprefix("chr")
        if source_contig not in source_contigs:
            raise ValueError(f"label VCF {source} has no supported contig for {contig}")
        query_bed = work / f"{contig}.query.bed"
        write_bed(query_bed, source_contig, label_regions[contig])
        rename_map = work / f"{contig}.rename.tsv"
        rename_map.write_text(f"{source_contig}\t{contig}\n", encoding="utf-8")
        part = work / f"{contig}.bcf"
        commands = [
            tools.prefix + [tools.bcftools_image, "bcftools", "view", "-s", sample, "-R", str(query_bed),
                            "-f", "PASS,.", "-v", "snps,indels", str(source), "-Ou"],
            tools.prefix + [tools.bcftools_image, "bcftools", "view", "-i", 'GT="alt"', "-Ou"],
            tools.prefix + [tools.bcftools_image, "bcftools", "annotate", "--rename-chrs", str(rename_map), "-Ou"],
            tools.prefix + [tools.bcftools_image, "bcftools", "norm", "-d", "all", "-Ob", "-o", str(part)],
        ]
        processes = []
        try:
            previous = None
            for command in commands:
                process = subprocess.Popen(command, stdin=previous.stdout if previous else None,
                                           stdout=subprocess.PIPE if command != commands[-1] else subprocess.DEVNULL)
                if previous and previous.stdout:
                    previous.stdout.close()
                processes.append(process)
                previous = process
            statuses = [process.wait() for process in processes]
            if any(status != 0 for status in statuses):
                raise subprocess.CalledProcessError(next(status for status in statuses if status != 0), commands)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
        if not part.is_file():
            raise RuntimeError(f"bcftools did not create label shard: {part}")
        parts.append(part)

    if not parts:
        raise ValueError(f"no supported callable target intervals for sample {sample}")
    concat = subprocess.Popen(
        tools.prefix + [tools.bcftools_image, "bcftools", "concat", "-Ou", *map(str, parts)],
        stdout=subprocess.PIPE,
    )
    sorter = subprocess.run(
        tools.prefix + [tools.bcftools_image, "bcftools", "sort", "-T", str(work / "sort_tmp"),
                        "-Oz", "-o", str(output_vcf)],
        stdin=concat.stdout,
    )
    if concat.stdout:
        concat.stdout.close()
    if sorter.returncode != 0 or concat.wait() != 0:
        raise RuntimeError(f"could not concatenate/sort sample labels for {sample}")
    tools.bcftools("index", "-t", str(output_vcf))
    if not output_vcf.is_file() or not Path(f"{output_vcf}.tbi").is_file():
        raise RuntimeError(f"sample label VCF/index was not created for {sample}")
    count = tools.bcftools("index", "-n", str(output_vcf), capture=True).strip()
    if not count.isdigit() or int(count) == 0:
        raise ValueError(f"no WGS label variants overlap this sample's target/callable intervals: {sample}")


def stage_sample(
    sample: str,
    assignment: dict[str, str],
    metadata: dict[str, str],
    *,
    roots: dict[str, Path],
    cram_url: str,
    label_files: dict[str, Path],
    reference: Path,
    supported: set[str],
    lengths: dict[str, int],
    tools: Containers,
    scratch: Path,
    inventory_parts: Path,
    window_size: int,
) -> dict[str, object]:
    sample_work = Path(tempfile.mkdtemp(prefix=f"{sample}.", dir=scratch))
    try:
        target_source = require_file(metadata["target_bed"], f"{sample} capture target BED")
        callable_source = require_file(metadata["callable_bed"], f"{sample} callable BED")
        target = read_bed(target_source, supported, lengths)
        callable_regions = read_bed(callable_source, supported, lengths)
        evaluation_regions = intersect_beds(target, callable_regions)
        if not evaluation_regions:
            raise ValueError(f"no target/callable overlap for sample {sample}")
        target_bed = sample_work / f"{sample}.capture_targets.bed"
        with target_bed.open("w", encoding="utf-8") as stream:
            for contig in sorted(target, key=lambda value: int(value.removeprefix("chr"))):
                for start, end in target[contig]:
                    stream.write(f"{contig}\t{start}\t{end}\n")

        full_cram = sample_work / f"{sample}.source.cram"
        download_ranged(cram_url, full_cram)
        validate_cram_sample(tools, full_cram, sample)
        tools.samtools("index", "-@", "4", str(full_cram))
        filtered_cram = sample_work / f"{sample}.target.cram"
        tools.samtools("view", "-C", "-@", "4", "-T", str(reference), "-L", str(target_bed),
                       "-o", str(filtered_cram), str(full_cram))
        tools.samtools("index", "-@", "4", str(filtered_cram))
        tools.samtools("quickcheck", str(filtered_cram))
        filtered_index = Path(f"{filtered_cram}.crai")
        if not filtered_index.is_file():
            raise RuntimeError(f"samtools index missing for {sample}: {filtered_index}")

        truth_vcf = sample_work / f"{sample}.1kgp_phase3.vcf.gz"
        # Central ExtractTruth extracts from kg_exome_bed; model examples and
        # calling use the capture target; evaluation intersects both BEDs.
        extract_sample_labels(tools, sample, callable_regions, label_files, sample_work, truth_vcf)
        rows = window_rows(target, evaluation_regions, lengths, window_size)
        if not rows:
            raise ValueError(f"no interval rows generated for sample {sample}")

        role = assignment["cohort_role"]
        site = assignment["site_id"]
        owners = ([site] + (["CENTRAL_BASELINE"] if "CENTRAL_BASELINE" in roots else [])
                  if role in {"train", "validation"} else ["SERVER_EVAL"])
        if role not in {"train", "validation", "server_eval_test"}:
            raise ValueError(f"unexpected stage-35 role for {sample}: {role}")
        region_rows = []
        for owner in owners:
            root = roots[owner]
            target_path = root / "targets" / f"{sample}.capture.bed"
            cram_path = root / "reads" / f"{sample}.target.cram"
            cram_index_path = Path(f"{cram_path}.crai")
            truth_path = root / "labels" / f"{sample}.1kgp_phase3.vcf.gz"
            truth_index_path = Path(f"{truth_path}.tbi")
            atomic_copy(target_source, target_path, root)
            atomic_copy(filtered_cram, cram_path, root)
            atomic_copy(filtered_index, cram_index_path, root)
            atomic_copy(truth_vcf, truth_path, root)
            atomic_copy(Path(f"{truth_vcf}.tbi"), truth_index_path, root)
            stable_hashes = {
                "cram_sha256": sha256(cram_path),
                "cram_index_sha256": sha256(cram_index_path),
                "truth_vcf_sha256": sha256(truth_path),
                "truth_vcf_index_sha256": sha256(truth_index_path),
            }

            for region, start, end, target_parts, confidence_parts in rows:
                contig = region.split(":", 1)[0]
                token = f"{contig}_{start:09d}_{end:09d}"
                row_target = root / "targets" / "intervals" / sample / f"{token}.target.bed"
                confident_bed = root / "targets" / "confident" / sample / f"{token}.bed"
                # Each row uses bounded, region-specific BEDs. The confidence
                # BED is exactly target intersect callable, clipped to region.
                row_target.parent.mkdir(parents=True, exist_ok=True)
                confident_bed.parent.mkdir(parents=True, exist_ok=True)
                target_tmp = sample_work / f"{token}.target.bed"
                confident_tmp = sample_work / f"{token}.confident.bed"
                write_bed(target_tmp, contig, target_parts)
                write_bed(confident_tmp, contig, confidence_parts)
                atomic_copy(target_tmp, row_target, root)
                atomic_copy(confident_tmp, confident_bed, root)
                row = {
                    "sample_id": sample,
                    "region": region,
                    "data_source_id": metadata["data_source_id"],
                    "reference_build": metadata["reference_build"],
                    "capture_kit": metadata["capture_kit"],
                    "target_bed": str(row_target.resolve()),
                    "cram_path": str(cram_path.resolve()),
                    "cram_index_path": str(cram_index_path.resolve()),
                    "truth_vcf": str(truth_path.resolve()),
                    "truth_vcf_index": str(truth_index_path.resolve()),
                    "confident_bed": str(confident_bed.resolve()),
                }
                for field in ("target_bed", "cram_path", "cram_index_path", "truth_vcf", "truth_vcf_index", "confident_bed"):
                    checksum_field = CHECKSUM_FIELDS[field]
                    row[f"{field}_sha256"] = (
                        stable_hashes[checksum_field] if checksum_field in stable_hashes
                        else sha256(Path(row[field]))
                    )
                    # Inventory names for CRAM checksums are concise and fixed
                    # by build_1kgp_manifests.py; use that same field contract.
                    if f"{field}_sha256" != checksum_field:
                        row[checksum_field] = row.pop(f"{field}_sha256")
                region_rows.append((owner, row))

        for owner in owners:
            fragment = inventory_parts / owner / f"{sample}.tsv"
            fragment.parent.mkdir(parents=True, exist_ok=True)
            with fragment.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=INVENTORY_FIELDS, delimiter="\t")
                writer.writeheader()
                writer.writerows(row for row_owner, row in region_rows if row_owner == owner)
        return {
            "sample_id": sample,
            "role": role,
            "site_id": site,
            "owners": owners,
            "window_count": len(rows),
            "target_interval_count": sum(len(intervals) for intervals in target.values()),
            "evaluation_interval_count": sum(len(intervals) for intervals in evaluation_regions.values()),
            "capture_kit": metadata["capture_kit"],
            "metadata_basis": metadata["metadata_basis"],
            "data_source_id": metadata["data_source_id"],
            "target_bed_coordinate_system": metadata["target_bed_coordinate_system"],
            "callable_bed_coordinate_system": metadata["callable_bed_coordinate_system"],
            "capture_target_bed_sha256": sha256(target_source),
            "callable_bed_sha256": sha256(callable_source),
            "staged_cram_sha256": sha256(filtered_cram),
            "staged_truth_vcf_sha256": sha256(truth_vcf),
        }
    finally:
        shutil.rmtree(sample_work, ignore_errors=True)


def merge_inventory_parts(parts_root: Path, output_dir: Path, expected_by_owner: dict[str, set[str]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    site_dir = output_dir / "site_inventory_dir"
    site_dir.mkdir()
    paths = {"SERVER_EVAL": output_dir / "test_inventory.tsv",
             **{site: site_dir / f"{site}.tsv" for site in SITES}}
    if "CENTRAL_BASELINE" in expected_by_owner:
        paths["CENTRAL_BASELINE"] = output_dir / "central_inventory.tsv"
    for owner, destination in paths.items():
        fragments = sorted((parts_root / owner).glob("*.tsv"))
        seen = set()
        rows = []
        for fragment in fragments:
            with fragment.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                rows.extend(dict(row) for row in reader)
                seen.add(fragment.stem)
        if seen != expected_by_owner[owner]:
            raise ValueError(f"staged sample set for {owner} is {sorted(seen)}, expected {sorted(expected_by_owner[owner])}")
        with destination.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=INVENTORY_FIELDS, delimiter="\t")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (row["sample_id"], row["region"])))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assignments", required=True, type=Path, help="audited stage-35 assignment TSV")
    parser.add_argument("--capture-metadata", required=True, type=Path,
        help="TSV with centralized WES BED defaults and explicit metadata_basis, or separately verified per-sample equivalents")
    parser.add_argument("--storage-input-roots", required=True, type=Path)
    parser.add_argument("--cram-map", required=True, type=Path, help="central WES 1kg_exome_crams.tsv")
    parser.add_argument("--label-pattern", required=True,
                        help="local 1KGP VCF pattern with {chrom}, e.g. /scratch/1kg_labels/ALL.{chrom}.vcf.gz")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-fai", required=True, type=Path)
    parser.add_argument("--parabricks-reference", required=True, type=Path)
    parser.add_argument("--parabricks-reference-fai", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--samtools-image", required=True, type=Path)
    parser.add_argument("--bcftools-image", required=True, type=Path)
    parser.add_argument("--singularity", default=shutil.which("singularity") or shutil.which("apptainer"))
    parser.add_argument("--container-bind", action="append", default=[],
                        help="repeatable Singularity bind, default /n:/n")
    parser.add_argument("--scratch-dir", required=True, type=Path,
                        help="private staging scratch with enough room for concurrent full CRAMs")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="new private directory for five site inventories, one test inventory, and optional central inventory")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--window-size", type=int, default=5_000_000)
    args = parser.parse_args()

    if not args.singularity:
        raise ValueError("Singularity/Apptainer executable was not found; set --singularity")
    if args.workers < 1 or args.window_size < 1:
        raise ValueError("--workers and --window-size must be positive")
    binds = args.container_bind or ["/n:/n"]
    for path, label in (
        (args.assignments, "assignments"), (args.capture_metadata, "capture metadata"),
        (args.storage_input_roots, "storage root map"), (args.cram_map, "CRAM URL map"),
        (args.reference, "GRCh38 reference"), (args.reference_fai, "reference FAI"),
        (args.parabricks_reference, "Parabricks reference"),
        (args.parabricks_reference_fai, "Parabricks reference FAI"), (args.config, "federation config"),
        (args.samtools_image, "samtools image"), (args.bcftools_image, "bcftools image"),
    ):
        require_file(path, label)

    sys_path = Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"
    sys.path.insert(0, str(sys_path))
    from federated_variant_calling.deepvariant_federated.config import load_federated_config

    config = load_federated_config(args.config.expanduser().resolve(strict=True))
    cohort = config["cohort"]
    role_counts = cohort["role_counts"]
    supported = set(cohort["supported_contigs"])
    if cohort["roster_size"] != 35 or role_counts != {"train": 25, "validation": 5, "server_eval_test": 5}:
        raise ValueError("this staging command is only for the declared 25/5/5 stage-35 config")
    if cohort.get("family_audit_policy") != "waived_unverified":
        raise ValueError("this staging command expects the stage-35 explicitly waived family-audit policy")
    assignments = read_tsv(args.assignments.expanduser().resolve(strict=True))
    required_assignment_fields = {"sample_id", "site_id", "cohort_role", "family_leakage_check"}
    if not assignments or required_assignment_fields - set(assignments[0]):
        raise ValueError(f"assignment TSV requires {sorted(required_assignment_fields)}")
    by_sample = {row["sample_id"]: row for row in assignments}
    if len(by_sample) != 35 or len(by_sample) != len(assignments):
        raise ValueError("assignment TSV must contain exactly 35 unique samples")
    invalid_samples = sorted(
        sample for sample in by_sample
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", sample)
    )
    if invalid_samples:
        raise ValueError(f"assignment contains blank or unsafe sample IDs: {invalid_samples}")
    invalid_roles = sorted({row["cohort_role"] for row in assignments}
                           - {"train", "validation", "server_eval_test"})
    if invalid_roles:
        raise ValueError(f"assignment contains unsupported roles: {invalid_roles}")
    observed_counts = {role: sum(row["cohort_role"] == role for row in assignments)
                       for role in ("train", "validation", "server_eval_test")}
    if observed_counts != role_counts:
        raise ValueError(f"assignment role counts differ from stage-35 config: {observed_counts}")
    for row in assignments:
        if row["family_leakage_check"] != "NOT_AUDITED":
            raise ValueError(f"stage-35 assignment must retain family status NOT_AUDITED: {row['sample_id']}")
        if row["cohort_role"] in {"train", "validation"} and row["site_id"] not in SITES:
            raise ValueError(f"development sample {row['sample_id']} must be assigned to one of {SITES}")
        if row["cohort_role"] == "server_eval_test" and row["site_id"] != "CENTRAL":
            raise ValueError(f"locked-test sample {row['sample_id']} must have site_id=CENTRAL in the audit output")
    for site in SITES:
        site_counts = {
            role: sum(row["site_id"] == site and row["cohort_role"] == role for row in assignments)
            for role in ("train", "validation")
        }
        if site_counts != {"train": 5, "validation": 1}:
            raise ValueError(f"{site} must have exactly 5 train and 1 validation samples: {site_counts}")

    metadata_rows = read_tsv(args.capture_metadata.expanduser().resolve(strict=True))
    if not metadata_rows or METADATA_FIELDS - set(metadata_rows[0]):
        raise ValueError(f"capture metadata TSV requires columns: {sorted(METADATA_FIELDS)}")
    metadata = {row["sample_id"]: row for row in metadata_rows}
    if len(metadata) != len(metadata_rows) or set(metadata) != set(by_sample):
        raise ValueError("capture metadata must contain exactly the 35 assigned sample IDs once each")
    for sample, row in metadata.items():
        if not all(row.get(field) for field in METADATA_FIELDS):
            raise ValueError(f"capture metadata for {sample} contains blank required fields")
        if row["reference_build"] != config["data"]["reference_build"]:
            raise ValueError(f"capture metadata for {sample} is not on configured GRCh38")
        if row["metadata_basis"] not in {
            "CENTRALIZED_WES_PROFILE_DEFAULT_UNVERIFIED", "SAMPLE_SPECIFIC_VERIFIED"
        }:
            raise ValueError(
                f"capture metadata for {sample} must explicitly identify its basis as "
                "CENTRALIZED_WES_PROFILE_DEFAULT_UNVERIFIED or SAMPLE_SPECIFIC_VERIFIED"
            )
        for coordinate_field in ("target_bed_coordinate_system", "callable_bed_coordinate_system"):
            if row[coordinate_field] != "BED0_HALF_OPEN":
                raise ValueError(f"capture metadata for {sample} must declare {coordinate_field}=BED0_HALF_OPEN")
        for field in ("target_bed", "callable_bed"):
            if not Path(row[field]).expanduser().is_absolute():
                raise ValueError(f"capture metadata for {sample}: {field} must be an absolute path")
        row["target_bed"] = str(require_file(row["target_bed"], f"{sample} target BED"))
        row["callable_bed"] = str(require_file(row["callable_bed"], f"{sample} callable BED"))

    roots = parse_roots(args.storage_input_roots.expanduser().resolve(strict=True))
    cram_urls = parse_cram_map(args.cram_map.expanduser().resolve(strict=True))
    absent_urls = set(by_sample) - set(cram_urls)
    if absent_urls:
        raise ValueError(f"assigned samples missing from WES CRAM URL map: {sorted(absent_urls)}")
    label_files = {}
    for contig in supported:
        match = re.fullmatch(r"chr(\d+)", contig)
        if not match:
            raise ValueError(f"stage-35 currently supports autosomes chr1-chr22 only, got {contig}")
        chrom = contig
        label_path = Path(args.label_pattern.replace("{chrom}", chrom)).expanduser().resolve(strict=True)
        require_file(label_path, f"{contig} 1KGP WGS VCF")
        require_file(f"{label_path}.tbi", f"{contig} 1KGP WGS VCF index")
        label_files[contig] = label_path
    lengths = read_fai(args.reference_fai.expanduser().resolve(strict=True))
    missing = supported - set(lengths)
    if missing:
        raise ValueError(f"reference FAI lacks configured contigs: {sorted(missing)}")

    scratch = args.scratch_dir.expanduser().resolve(strict=False)
    scratch.mkdir(parents=True, exist_ok=True)
    os.chmod(scratch, 0o700)
    if not os.access(scratch, os.W_OK):
        raise ValueError(f"staging scratch is not writable: {scratch}")
    output_dir = args.output_dir.expanduser().resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(f"choose a new output directory; already exists: {output_dir}")
    inventory_parts = scratch / f"stage35_inventory_fragments_{os.getpid()}"
    inventory_parts.mkdir(parents=True, exist_ok=False)
    os.chmod(inventory_parts, 0o700)
    tools = Containers(
        str(args.singularity), args.samtools_image.expanduser().resolve(strict=True),
        args.bcftools_image.expanduser().resolve(strict=True), binds,
    )

    try:
        expected_by_owner = {owner: set() for owner in roots}
        for sample, assignment in by_sample.items():
            role, site = assignment["cohort_role"], assignment["site_id"]
            if role in {"train", "validation"}:
                expected_by_owner[site].add(sample)
                if "CENTRAL_BASELINE" in expected_by_owner:
                    expected_by_owner["CENTRAL_BASELINE"].add(sample)
            elif role == "server_eval_test":
                expected_by_owner["SERVER_EVAL"].add(sample)
            else:
                raise ValueError(f"invalid cohort role for {sample}: {role}")
        if any(not expected_by_owner[site] for site in SITES):
            raise ValueError("every configured site must have assigned training/validation samples")

        for owner, expected_samples in expected_by_owner.items():
            root = roots[owner]
            for source, rel in (
                (args.reference, "reference/GRCh38_full.fa"),
                (args.reference_fai, "reference/GRCh38_full.fa.fai"),
                (args.parabricks_reference, "reference/GRCh38_pb.fa"),
                (args.parabricks_reference_fai, "reference/GRCh38_pb.fa.fai"),
            ):
                atomic_copy(source.expanduser().resolve(strict=True), root / rel, root)
            # Reference copies are authorized baseline/site/server inputs, but
            # this script does not provision or verify operating-system ACLs.

        print(f"Stage-35 input staging: {len(by_sample)} samples, {args.workers} workers; no training or evaluation")
        audit_rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    stage_sample, sample, assignment, metadata[sample], roots=roots,
                    cram_url=cram_urls[sample], label_files=label_files,
                    reference=args.reference.expanduser().resolve(strict=True),
                    supported=supported, lengths=lengths, tools=tools, scratch=scratch,
                    inventory_parts=inventory_parts, window_size=args.window_size,
                ): sample for sample, assignment in by_sample.items()
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                audit_rows.append(result)
                print(f"staged {result['sample_id']}: {result['window_count']} bounded regions -> {','.join(result['owners'])}")

        merge_inventory_parts(inventory_parts, output_dir, expected_by_owner)
        audit = {
            "protocol": "stage35_wes_input_staging_v1",
            "config_sha256": sha256(args.config.expanduser().resolve(strict=True)),
            "assignments_sha256": sha256(args.assignments.expanduser().resolve(strict=True)),
            "capture_metadata_sha256": sha256(args.capture_metadata.expanduser().resolve(strict=True)),
            "storage_roots_map_sha256": sha256(args.storage_input_roots.expanduser().resolve(strict=True)),
            "cram_url_map_sha256": sha256(args.cram_map.expanduser().resolve(strict=True)),
            "window_size_bp": args.window_size,
            "role_counts": observed_counts,
            "supported_contigs": sorted(supported),
            "sample_staging": sorted(audit_rows, key=lambda row: row["sample_id"]),
            "metadata_basis": sorted({row["metadata_basis"] for row in metadata.values()}),
            "sample_identity_status": "sample IDs checked in CRAM read groups and WGS VCFs; biological identity not independently verified",
            "owner_sample_ids": {owner: sorted(samples) for owner, samples in expected_by_owner.items()},
            "locked_test_absent_from_all_client_inventories": not any(
                sample in expected_by_owner[site]
                for sample in expected_by_owner["SERVER_EVAL"]
                for site in SITES
            ),
            "training_or_evaluation_executed": False,
            "filesystem_acl_verified": False,
        }
        (output_dir / "staging_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        # Protect path-bearing inventory metadata by default.
        for current, dirs, files in os.walk(output_dir):
            os.chmod(current, 0o700)
            for filename in files:
                os.chmod(Path(current) / filename, 0o600)
        print(f"inventories written under {output_dir}")
        print("The five test samples were copied only to SERVER_EVAL; no client/test manifest was run.")
        print("Next: build and validate ten client manifests and one locked-test manifest.")
    finally:
        shutil.rmtree(inventory_parts, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
