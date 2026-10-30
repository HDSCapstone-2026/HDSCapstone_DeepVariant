"""Small BED utilities shared by training and evaluation controllers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path


def merge_bed_files(paths: list[Path], output: Path, fai: Path) -> None:
    """Merge intervals, retaining the contig order from the reference index."""
    contig_order = {
        line.split("\t", 1)[0]: index
        for index, line in enumerate(fai.read_text(encoding="utf-8").splitlines())
        if line.strip()
    }
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip() or line.startswith(("#", "track ", "browser ")):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 3:
                    raise ValueError(f"{path}:{line_no}: BED row requires at least three columns")
                try:
                    start, end = int(fields[1]), int(fields[2])
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: BED coordinates must be integers") from exc
                if start < 0 or end <= start:
                    raise ValueError(f"{path}:{line_no}: invalid BED interval {start}-{end}")
                intervals[fields[0]].append((start, end))

    if not intervals:
        raise ValueError(f"no intervals were provided for {output.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for contig in sorted(intervals, key=lambda name: (contig_order.get(name, len(contig_order)), name)):
            ordered = sorted(intervals[contig])
            start, end = ordered[0]
            for next_start, next_end in ordered[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    stream.write(f"{contig}\t{start}\t{end}\n")
                    start, end = next_start, next_end
            stream.write(f"{contig}\t{start}\t{end}\n")
