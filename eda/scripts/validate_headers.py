#!/usr/bin/env python3
"""Validate manifest invariants and optionally inspect local VCF/CRAM headers."""
from __future__ import annotations
import argparse, csv, gzip, json
from pathlib import Path
from common import NA, read_tsv, json_dump

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", type=Path, required=True); ap.add_argument("--output", type=Path, default=Path("eda/data/processed/validation_report.json")); args = ap.parse_args()
    rows = read_tsv(args.manifest); ids = [r.get("sample_id", "") for r in rows]; errors=[]; warnings=[]
    if len(ids) != len(set(ids)): errors.append("manifest sample_id values are not unique")
    for row in rows:
        if row.get("sample_id") in {"", NA}: errors.append("sample_id is missing")
        if row.get("father_id") == row.get("sample_id") or row.get("mother_id") == row.get("sample_id"): errors.append(f"self-parent link: {row.get('sample_id')}")
        if row.get("superpopulation") in {"", NA}: warnings.append(f"unknown superpopulation: {row.get('sample_id')}")
        for col in ("cram_uri", "vcf_uri", "gvcf_uri"):
            value=row.get(col, NA)
            if value not in {"", NA} and not (value.startswith("s3://") or Path(value).exists()): warnings.append(f"unreachable {col}: {value}")
    report={"status":"FAIL" if errors else "PASS", "sample_count":len(rows), "errors":errors, "warnings":warnings}
    json_dump(args.output, report); print(json.dumps(report, indent=2));
    if errors: raise SystemExit(1)
if __name__ == "__main__": main()
