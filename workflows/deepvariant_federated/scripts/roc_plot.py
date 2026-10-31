#!/usr/bin/env python3
"""Plot hap.py's overall precision-recall curves without requiring pandas."""

from __future__ import annotations

import csv
import gzip
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: roc_plot.py ROC_ALL.csv.gz OUTPUT.png")
    roc_file, output_png = sys.argv[1:]
    curves: dict[str, list[tuple[float, float, float]]] = {}
    with gzip.open(roc_file, "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            # Keep the overall (unstratified) curve by variant type.
            if (row.get("Filter") != "PASS" or row.get("Subtype") != "*"
                    or row.get("Subset") != "*"):
                continue
            try:
                qq = float(row["QQ"])
                recall = float(row["METRIC.Recall"])
                precision = float(row["METRIC.Precision"])
            except (KeyError, TypeError, ValueError):
                continue
            variant_type = row.get("Type", "")
            if variant_type:
                curves.setdefault(variant_type, []).append((qq, recall, precision))

    if not curves:
        raise SystemExit("ROC input contains no overall PASS SNP or INDEL points")

    fig, ax = plt.subplots(figsize=(6, 6))
    for variant_type, points in sorted(curves.items()):
        points.sort(key=lambda point: point[0])
        ax.plot([point[1] for point in points], [point[2] for point in points], label=variant_type)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("DeepVariant ROC (precision-recall)")
    ax.legend()
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
