#!/usr/bin/env python3
"""Probe one RUN1050 silo's exact Apptainer mount contract on the VM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mounts", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True,
                        help="already-installed pinned DeepVariant training image")
    parser.add_argument("--singularity", default="singularity")
    parser.add_argument("--forbidden-path", type=Path, action="append", default=[],
                        help="foreign silo, shared cache, or evaluator-only path; repeated")
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    mounts_path = args.mounts.expanduser().resolve(strict=True)
    image = args.image.expanduser().resolve(strict=True)
    payload = json.loads(mounts_path.read_text(encoding="utf-8"))
    records = payload.get("mounts")
    if payload.get("site_id") not in {"S1", "S2", "S3", "S4", "S5"} or not isinstance(records, list):
        raise ValueError("mount contract has an invalid site or mount list")
    required_roles = {"client_manifests", "site_local_audit", "cached_train_shards",
                      "cached_validation_shards", "base_checkpoint_index",
                      "base_checkpoint_data", "example_info", "checkpoint_schema",
                      "dv_config", "reference", "parabricks_reference", "reference_fai",
                      "federation_config"}
    observed_roles = set()
    binds = []
    for record in records:
        source = Path(record["source_path"]).expanduser().resolve(strict=True)
        target = record["target_path"]
        if record.get("read_only") is not True and record.get("read_only") != "true":
            raise ValueError(f"input mount is not marked read-only: {target}")
        if not target.startswith("/inputs/"):
            raise ValueError(f"input mount target escapes /inputs: {target}")
        if "/examples_run600" in str(source):
            raise ValueError("mount contract directly exposes the shared example cache")
        if record.get("role") in {"test_manifest", "test_strata", "test_hash", "server_eval_test"}:
            raise ValueError("mount contract includes evaluator-only test material")
        if record.get("mount_type") != "directory" or not source.is_dir():
            raise ValueError(f"RUN1050 inputs must use isolated read-only directory binds: {target}")
        observed_roles.add(record.get("role"))
        if source.is_dir():
            binds.extend(["--bind", f"{source}:{target}:ro"])
        elif source.is_file():
            binds.extend(["--bind", f"{source}:{target}:ro"])
        else:
            raise ValueError(f"mount source is not a file or directory: {source}")
    missing_roles = required_roles - observed_roles
    if missing_roles:
        raise ValueError(f"mount contract is missing required RUN1050 inputs: {sorted(missing_roles)}")
    if not image.is_file():
        raise ValueError(f"training image is missing: {image}")

    forbidden_checks = "\n".join(
        f"test ! -e {shlex.quote(str(path.expanduser().resolve(strict=False)))}"
        for path in args.forbidden_path
    )
    check_script = f"""
set -eu
test -s /inputs/manifests/train.tsv
test -s /inputs/manifests/validation.tsv
find /inputs/prepared_train_examples -type f -name '*.gz' -print -quit | grep -q .
find /inputs/prepared_validation_examples -type f -name '*.gz' -print -quit | grep -q .
test -r /inputs/shared/base_checkpoint_index/*/deepvariant.wes.ckpt.index
test -r /inputs/shared/base_checkpoint_data/*/deepvariant.wes.ckpt.data-00000-of-00001
test -s /inputs/shared/checkpoint_schema/*/deepvariant_1.10.0_wes.schema.json
test -s /inputs/shared/dv_config/*/dv_config.py
test -s /inputs/shared/reference/*/GRCh38_full.fa
test -s /inputs/shared/parabricks_reference/*/GRCh38_pb.fa
test -s /inputs/shared/reference_fai/*/GRCh38_full.fa.fai
test -s /inputs/shared/federation_config/*/*.yaml
{forbidden_checks}
if touch /inputs/manifests/.write_probe 2>/dev/null; then
  rm -f /inputs/manifests/.write_probe
  exit 31
fi
if touch /inputs/audit/.write_probe 2>/dev/null; then
  rm -f /inputs/audit/.write_probe
  exit 32
fi
printf '%s\\n' isolated > /run/site/probe.txt
test -s /run/site/probe.txt
"""
    result_root = args.result.expanduser().resolve(strict=False)
    result_root.parent.mkdir(parents=True, exist_ok=True)
    if result_root.exists():
        raise ValueError(f"probe result path already exists: {result_root}")
    result_root.mkdir(mode=0o700)
    try:
        command = [args.singularity, "exec", "--containall", "--no-home", "--cleanenv",
                   *binds, "--bind", f"{result_root}:/run/site:rw", str(image), "bash", "-lc", check_script]
        subprocess.run(command, check=True)
        (result_root / "result.json").write_text(json.dumps({
            "schema_version": 1,
            "site_id": payload["site_id"],
            "status": "PASS",
            "read_only_inputs": True,
            "private_output_writable": True,
            "foreign_cache_and_test_paths_hidden": True,
            "mount_contract_sha256": __import__("hashlib").sha256(mounts_path.read_bytes()).hexdigest(),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (result_root / "probe.txt").unlink(missing_ok=True)
    except Exception:
        raise
    print(json.dumps({"site_id": payload["site_id"], "status": "PASS",
                      "mounts": len(records), "test_and_shared_cache_paths_hidden": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
