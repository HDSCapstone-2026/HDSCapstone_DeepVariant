#!/usr/bin/env python3
"""Normalize hap.py summary rows while preserving raw outputs and provenance."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


FIELDS = ["model_id", "checkpoint_id", "checkpoint_sha256", "config_hash", "round_id", "sample_id", "region_id", "variant_type", "filter",
          "truth_total", "truth_tp", "truth_fn", "query_total", "query_fp", "query_unknown",
          "recall", "precision", "f1", "confident_bases", "summary_path", "extended_path", "roc_path", "plot_path"]
NUMERIC = {"TRUTH.TOTAL", "TRUTH.TP", "TRUTH.FN", "QUERY.TOTAL", "QUERY.FP", "QUERY.UNK",
           "METRIC.Recall", "METRIC.Precision", "METRIC.F1_Score"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(row: dict[str, str], key: str):
    value = row.get(key, "")
    if value in {"", "NA", "."}:
        return None
    parsed = float(value)
    return int(parsed) if key in {"TRUTH.TOTAL", "TRUTH.TP", "TRUTH.FN", "QUERY.TOTAL", "QUERY.FP", "QUERY.UNK"} else parsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, type=Path)
    ap.add_argument("--extended", required=True, type=Path)
    ap.add_argument("--roc", required=True, type=Path)
    ap.add_argument("--plot", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path, help="evaluation identity/settings/provenance JSON")
    ap.add_argument("--output-dir", required=True, type=Path)
    args = ap.parse_args()
    for path in (args.summary, args.extended, args.roc, args.plot):
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"required raw hap.py artifact is missing or empty: {path}")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    required = ("model_id", "checkpoint_id", "checkpoint_sha256", "config_hash", "round_id", "sample_id", "region_id", "confident_bases", "settings")
    if any(key not in metadata for key in required):
        raise SystemExit(f"metadata requires: {', '.join(required)}")
    opener = gzip.open if args.summary.suffix == ".gz" else open
    with opener(args.summary, "rt", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("hap.py summary contains no data rows")
    normalized = []
    for source in rows:
        variant_type, filter_value = source.get("Type", ""), source.get("Filter", "")
        if variant_type not in {"SNP", "INDEL"} or filter_value not in {"PASS", "ALL"}:
            continue
        normalized.append({
            "model_id": metadata["model_id"], "checkpoint_id": metadata["checkpoint_id"],
            "checkpoint_sha256": metadata["checkpoint_sha256"], "config_hash": metadata["config_hash"],
            "round_id": metadata["round_id"], "sample_id": metadata["sample_id"],
            "region_id": metadata["region_id"], "variant_type": variant_type, "filter": filter_value,
            "truth_total": number(source, "TRUTH.TOTAL"), "truth_tp": number(source, "TRUTH.TP"),
            "truth_fn": number(source, "TRUTH.FN"), "query_total": number(source, "QUERY.TOTAL"),
            "query_fp": number(source, "QUERY.FP"), "query_unknown": number(source, "QUERY.UNK"),
            "recall": number(source, "METRIC.Recall"), "precision": number(source, "METRIC.Precision"),
            "f1": number(source, "METRIC.F1_Score"), "confident_bases": metadata["confident_bases"],
            "summary_path": str(args.summary), "extended_path": str(args.extended),
            "roc_path": str(args.roc), "plot_path": str(args.plot),
        })
    if not normalized:
        raise SystemExit("summary has no SNP/INDEL PASS/ALL rows")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"evaluation_type": "server_happy", "metadata": metadata, "raw_artifacts": {
        str(path): {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        for path in (args.summary, args.extended, args.roc, args.plot)}, "rows": normalized}
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(normalized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
