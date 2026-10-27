#!/usr/bin/env python3
"""Rewrite a shuffled dataset config to the staged task-local TFRecord path."""

from __future__ import annotations

import argparse
from pathlib import Path
import re


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tfrecord-pattern", required=True)
    args = parser.parse_args()
    text = args.input.read_text(encoding="utf-8")
    count = re.search(r"(?m)^\s*num_examples:\s*(\d+)\s*$", text)
    if not count or int(count.group(1)) <= 0:
        raise SystemExit(f"dataset config has no positive num_examples: {args.input}")
    if not re.search(r"(?m)^\s*tfrecord_path:\s*\"[^\"]+\"\s*$", text):
        raise SystemExit(f"dataset config has no tfrecord_path: {args.input}")
    args.output.write_text(
        f'name: "{args.name}"\ntfrecord_path: "{args.tfrecord_pattern}"\nnum_examples: {count.group(1)}\n',
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
