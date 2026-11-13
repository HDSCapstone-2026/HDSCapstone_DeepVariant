#!/usr/bin/env python3
"""Create the two-client small-150 preparation plan from checked-in manifests."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


GIAB = {
    "HG001": "NA12878_HG001",
    "HG002": "AshkenazimTrio/HG002_NA24385_son",
    "HG003": "AshkenazimTrio/HG003_NA24149_father",
    "HG004": "AshkenazimTrio/HG004_NA24143_mother",
    "HG005": "ChineseTrio/HG005_NA24631_son",
    "HG006": "ChineseTrio/HG006_NA24694_father",
    "HG007": "ChineseTrio/HG007_NA24695_mother",
}
GIAB_BAM_BASE = (
    "https://storage.googleapis.com/brain-genomics-public/research/sequencing/"
    "grch38/bam/novaseq/wes_agilent/100x"
)
GIAB_BAM_SUFFIX = ".novaseq.wes-agilent.100x.dedup.grch38.bam"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        return [{k: (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f, delimiter=delimiter)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--centralized-wes-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    source = args.centralized_wes_dir
    train_rows = rows(source / "train_manifest_small.csv")
    split_rows = rows(source / "split_small_150.csv")
    test_rows = rows(source / "manifest_small_test_giab.csv")
    cram_rows = []
    with (source / "1kg_exome_crams.tsv").open(encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                sample, url = line.rstrip("\n").split("\t", 1)
                cram_rows.append({"sample": sample, "url": url})

    splits = {r["sample"]: (r["superpop"], r["split"]) for r in split_rows}
    crams = {r["sample"]: r["url"] for r in cram_rows}
    if len(splits) != 250 or len(train_rows) != 200 or len(test_rows) != 57:
        raise SystemExit(
            f"expected 250 split rows, 200 train/tune rows, and 57 test rows; "
            f"got {len(splits)}, {len(train_rows)}, {len(test_rows)}"
        )

    result: list[dict[str, str]] = []
    seen: set[str] = set()
    counts: Counter[tuple[str, str]] = Counter()
    for row in train_rows:
        sample = row["sample"]
        if sample in seen or sample not in splits or sample not in crams:
            raise SystemExit(f"duplicate or unmapped training sample: {sample}")
        population, split = splits[sample]
        if split != row["split"] or row["region"] != "exome":
            raise SystemExit(f"manifest/split disagreement or non-exome row: {sample}")
        if split not in {"train", "tune"}:
            raise SystemExit(f"unexpected training manifest role: {sample} {split}")
        client = "client_AFR" if population == "AFR" else "client_MIXED"
        result.append({
            "sample": sample, "role": split, "superpop": population,
            "client_id": client, "source_kind": "1kg_cram", "url": crams[sample],
        })
        counts[(client, split)] += 1
        seen.add(sample)

    test_1kg = 0
    for row in test_rows:
        sample = row["sample"]
        if sample in seen:
            raise SystemExit(f"sample appears in both train/tune and test: {sample}")
        if sample in GIAB:
            url = f"{GIAB_BAM_BASE}/{sample}{GIAB_BAM_SUFFIX}"
            kind, population = "giab_bam", "GIAB"
        else:
            if sample not in crams or splits.get(sample, (None, None))[1] != "test":
                raise SystemExit(f"test sample missing from 1KGP test split or CRAM map: {sample}")
            url = crams[sample]
            kind, population = "1kg_cram", splits[sample][0]
            test_1kg += 1
        result.append({
            "sample": sample, "role": "test", "superpop": population,
            "client_id": "SERVER_EVAL", "source_kind": kind, "url": url,
        })
        seen.add(sample)

    expected = {
        ("client_AFR", "train"): 74,
        ("client_AFR", "tune"): 25,
        ("client_MIXED", "train"): 76,
        ("client_MIXED", "tune"): 25,
    }
    if {k: counts[k] for k in expected} != expected:
        raise SystemExit(f"unexpected two-client allocation: {dict(counts)}")
    if len(seen) != 257 or test_1kg != 50:
        raise SystemExit(f"expected 257 distinct samples and 50 1KGP tests; got {len(seen)}, {test_1kg}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("sample", "role", "superpop", "client_id", "source_kind", "url"), delimiter="\t")
        writer.writeheader()
        writer.writerows(result)
    print("Plan verified: client_AFR 74 train/25 tune; client_MIXED 76 train/25 tune; SERVER_EVAL 50 1KGP + 7 GIAB tests.")
    print(f"Wrote {len(result)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
