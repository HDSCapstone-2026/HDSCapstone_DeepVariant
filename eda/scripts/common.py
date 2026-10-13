#!/usr/bin/env python3
"""Small, dependency-free helpers shared by the Cannon EDA scripts."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable

NA = "NA"


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as handle:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle, delimiter="\t")]


def write_tsv(path: Path, rows: Iterable[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, NA) if row.get(col, NA) not in (None, "") else NA for col in columns})


def norm(value: str | None) -> str:
    value = (value or "").strip()
    return NA if value in {"", ".", "NA", "N/A", "None", "null"} else value


def first(row: dict[str, str], *names: str, default: str = NA) -> str:
    for name in names:
        if row.get(name, "").strip():
            return norm(row[name])
    return default


def number(value: str) -> float | None:
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def json_dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sample_from_key(key: str) -> str:
    name = Path(key).name
    stem = re.sub(r"\.(cram|crai|vcf|g\.vcf|bed|csv|tsv|json)(\.gz|\.tbi|\.csi)?$", "", name, flags=re.I)
    match = re.search(r"(?:^|[_./-])(HG\d{3,}|NA\d{4,}|(?:ERR|SRR)\d+)(?:[_./-]|$)", stem, flags=re.I)
    return match.group(1) if match else NA
