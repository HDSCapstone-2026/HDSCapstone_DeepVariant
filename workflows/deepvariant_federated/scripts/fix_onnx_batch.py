#!/usr/bin/env python3
"""Set the fixed Parabricks TensorRT input batch size used by the central flow."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    model = onnx.load(str(args.input))
    for value in list(model.graph.input) + list(model.graph.output):
        dimensions = value.type.tensor_type.shape.dim
        if not dimensions:
            raise SystemExit(f"ONNX tensor has no dimensions: {value.name}")
        dimensions[0].dim_value = args.batch_size
    onnx.save(model, str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
