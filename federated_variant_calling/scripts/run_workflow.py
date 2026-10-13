#!/usr/bin/env python3
"""Standalone, typed workflow adapter entrypoint.

This controller never turns workflow artifacts into model parameters.  It is
safe to use in dry-run mode on a login node; execution is explicit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from federated_variant_calling.adapters.deepvariant import DeepVariantAdapter
from federated_variant_calling.adapters.gatk import GatkVqsrAdapter
from federated_variant_calling.monitoring.events import EventLogger
from federated_variant_calling.schemas import ContractError, WorkflowRequest


def _parse_params(values: list[str]) -> dict[str, str]:
    params = {}
    for value in values:
        if "=" not in value:
            raise argparse.ArgumentTypeError("--param values must use KEY=VALUE")
        key, parsed = value.split("=", 1)
        if not key or key.startswith("-"):
            raise argparse.ArgumentTypeError("invalid workflow parameter name")
        params[key] = parsed
    return params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=("gatk_vqsr", "deepvariant"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--run-id", default="workflow_run")
    parser.add_argument("--silo-id", default="AFR")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--entrypoint", help="Explicit workflow entrypoint; otherwise use the checked-in one")
    parser.add_argument("--config-file", help="GATK config.sh consumed by the checked-in SLURM entrypoint")
    parser.add_argument("--input-root")
    parser.add_argument("--output-allowlist-root")
    parser.add_argument("--profile", choices=("slurm", "local"), default="slurm")
    parser.add_argument("--timeout-seconds", type=int, default=86_400)
    parser.add_argument("--param", action="append", default=[])
    parser.add_argument("--expected-output", action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Actually start the controller")
    mode.add_argument("--dry-run", action="store_true", help="Construct and validate only (the default)")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    if args.entrypoint:
        entrypoint = Path(args.entrypoint).expanduser().resolve()
    elif args.pipeline == "gatk_vqsr":
        entrypoint = repo_root / "workflows" / "gatk_joint_vqsr" / "scripts" / "submit_pipeline.sh"
    else:
        entrypoint = repo_root / "workflows" / "deepvariant_centralized" / "dv_central_pipeline.nf"
    params = _parse_params(args.param)
    if args.config_file:
        params["config_file"] = args.config_file
    if args.expected_output:
        params["expected_outputs"] = args.expected_output
    request = WorkflowRequest(
        run_id=args.run_id, pipeline=args.pipeline, silo_id=args.silo_id, round_id=args.round,
        manifest_path=args.manifest, reference_path=args.reference, output_root=args.output_root,
        params=params, input_root=args.input_root, output_allowlist_root=args.output_allowlist_root,
        profile=args.profile, dry_run=not args.execute, timeout_seconds=args.timeout_seconds,
    )
    logger = EventLogger(Path(request.output_root) / "events.jsonl", request.run_id, request.run_id)
    if args.pipeline == "gatk_vqsr":
        adapter = GatkVqsrAdapter(entrypoint)
    else:
        adapter = DeepVariantAdapter(entrypoint)
    try:
        result = adapter.run(request, event_logger=logger)
    except ContractError as exc:
        print(f"contract error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.__dict__, indent=2, sort_keys=True))
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
