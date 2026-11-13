#!/usr/bin/env python3
"""Require the independently validated checkpoint and FedProx gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import load_federated_config
from federated_variant_calling.schemas import ContractError, path_is_within


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--attempt-root", required=True, type=Path)
    parser.add_argument("--round-start-bundle", required=True, type=Path)
    parser.add_argument("--shared-checkpoint-root", required=True, type=Path)
    parser.add_argument("--checkpoint-schema", required=True, type=Path)
    args = parser.parse_args()

    config = load_federated_config(args.config)
    if config["checkpoint"]["gate_status"] != "validated":
        raise ContractError("checkpoint round-trip, restore, and inference gates are not validated")
    if config["training"]["fedprox_hook_status"] != "validated":
        raise ContractError("FedProx hook and optimizer-step validations are not complete")

    attempt_root = args.attempt_root.expanduser().resolve(strict=True)
    if not (attempt_root / "request.json").is_file():
        raise ContractError("attempt request.json is missing")
    shared_root = args.shared_checkpoint_root.expanduser().resolve(strict=True)
    bundle = args.round_start_bundle.expanduser().resolve(strict=True)
    if not path_is_within(bundle, shared_root) or not bundle.is_dir():
        raise ContractError("round-start checkpoint bundle escapes the shared-model allowlist")
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError("round-start checkpoint manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gate = manifest.get("compatibility_gate", {})
    proofs = ("round_trip", "restore_smoke", "inference_smoke")
    if (manifest.get("status") != "validated" or manifest.get("bundle_type") != "global_checkpoint"
            or gate.get("status") != "passed"
            or any(gate.get(name, {}).get("status") != "passed"
                   or len(gate.get(name, {}).get("evidence_sha256", "")) != 64 for name in proofs)):
        raise ContractError("round-start checkpoint is missing passed compatibility evidence")
    schema_path = args.checkpoint_schema.expanduser().resolve(strict=True)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_material = {key: value for key, value in schema.items()
                       if key not in {"schema_hash", "compatibility_gate"}}
    schema_hash = hashlib.sha256(json.dumps(schema_material, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    if schema.get("schema_hash") != schema_hash or manifest.get("schema_hash") != schema_hash:
        raise ContractError("round-start bundle differs from the configured checkpoint schema")
    payload = (bundle / manifest.get("payload_file", "")).resolve(strict=True)
    if not path_is_within(payload, bundle) or sha256(payload) != manifest.get("payload_sha256"):
        raise ContractError("round-start payload is missing, outside the bundle, or checksum-invalid")

    print(json.dumps({"status": "preflight_passed", "checkpoint_id": manifest.get("checkpoint_id"),
                      "schema_hash": manifest["schema_hash"], "payload_sha256": manifest["payload_sha256"]},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ContractError as exc:
        raise SystemExit(str(exc)) from exc
