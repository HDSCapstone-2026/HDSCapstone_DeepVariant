#!/usr/bin/env python3
"""Small explicit CUDA check for the isolated Brev smoke container."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot access CUDA; check Docker GPU access and the host driver")

    device = torch.device("cuda:0")
    torch.manual_seed(20261029)
    left = torch.randn((2048, 2048), device=device)
    right = torch.randn((2048, 2048), device=device)
    started = time.perf_counter()
    product = left @ right
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if not torch.isfinite(product).all().item():
        raise SystemExit("CUDA matrix multiplication returned a non-finite value")

    result = {
        "status": "passed",
        "check": "pytorch_cuda_matrix_multiply",
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "shape": list(product.shape),
        "elapsed_seconds": elapsed,
        "output_mean": float(product.mean().item()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
