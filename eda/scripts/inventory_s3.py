#!/usr/bin/env python3
"""Parse ``aws s3 ls --recursive`` output into a structured inventory."""
from __future__ import annotations
import argparse
import re
import subprocess
from pathlib import Path
from common import NA, sample_from_key, write_tsv

ASSET_TYPES = [(".g.vcf.gz", "GVCF"), (".vcf.gz.tbi", "VCF_INDEX"), (".vcf.gz.csi", "VCF_INDEX"),
               (".vcf.gz", "VCF"), (".cram", "CRAM"), (".crai", "CRAI"), (".bed.gz", "BED"),
               (".bed", "BED"), (".csv", "METRICS"), (".tsv", "METRICS"), (".json", "RUN_METADATA")]

def classify(key: str) -> tuple[str, str]:
    lower = key.lower()
    for suffix, asset in ASSET_TYPES:
        if lower.endswith(suffix):
            return Path(key).name, asset
    return Path(key).name, "OTHER"

def parse(lines: list[str]) -> list[dict[str, str]]:
    rows = []
    pattern = re.compile(r"^(\d{4}-\d\d-\d\d)\s+(\d\d:\d\d:\d\d)\s+(\d+)\s+(.+)$")
    for line in lines:
        match = pattern.match(line.strip())
        if not match:
            continue
        date, time, size, key = match.groups()
        filename, asset = classify(key)
        rows.append({"timestamp": f"{date}T{time}", "size_bytes": size, "s3_key": key,
                     "filename": filename, "extension": Path(filename).suffix.lower(),
                     "candidate_sample_id": sample_from_key(key), "asset_type": asset})
    return rows

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="s3://1000genomes-dragen-v4-4-7/")
    ap.add_argument("--input", type=Path, help="Saved aws s3 ls output; otherwise invoke aws.")
    ap.add_argument("--raw-output", type=Path, default=Path("eda/data/raw_metadata/s3_inventory.txt"))
    ap.add_argument("--output", type=Path, default=Path("eda/data/interim/s3_inventory.tsv"))
    args = ap.parse_args()
    if args.input:
        raw = args.input.read_text().splitlines()
    else:
        result = subprocess.run(["aws", "s3", "ls", args.bucket, "--recursive", "--no-sign-request"], check=True, text=True, capture_output=True)
        raw = result.stdout.splitlines()
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    args.raw_output.write_text("\n".join(raw) + "\n")
    write_tsv(args.output, parse(raw), ["timestamp", "size_bytes", "s3_key", "filename", "extension", "candidate_sample_id", "asset_type"])
    print(f"inventory_rows={len(parse(raw))} output={args.output}")

if __name__ == "__main__": main()
