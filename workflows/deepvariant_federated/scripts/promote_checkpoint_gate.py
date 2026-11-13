#!/usr/bin/env python3
"""Promote one draft schema and candidate bundle from recorded smoke evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import yaml

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workflows" / "deepvariant_federated" / "flower_app" / "src"))
from federated_variant_calling.deepvariant_federated.config import canonical_config_hash


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def schema_hash(schema: dict) -> str:
    material = {key: value for key, value in schema.items()
                if key not in {"schema_hash", "compatibility_gate"}}
    return hashlib.sha256(json.dumps(material, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema", required=True, type=Path)
    parser.add_argument("--candidate-bundle", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--federation-config", type=Path,
                        help="also promote checkpoint.gate_status after schema/bundle evidence passes")
    args = parser.parse_args()
    schema_path = args.schema.expanduser().resolve(strict=True)
    bundle = args.candidate_bundle.expanduser().resolve(strict=True)
    evidence_path = args.evidence.expanduser().resolve(strict=True)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    expected_hash = schema_hash(schema)
    config_path = None
    config_text = None
    config = None
    old_config_hash = None
    if args.federation_config:
        config_path = args.federation_config.expanduser().resolve(strict=True)
        config_text = config_path.read_text(encoding="utf-8")
        config = yaml.safe_load(config_text)
        if config.get("checkpoint", {}).get("schema_version") != schema.get("bundle_schema_version"):
            raise SystemExit("federation config schema version differs from the promoted checkpoint schema")
        if config.get("checkpoint", {}).get("gate_status") not in {"blocked", "validated"}:
            raise SystemExit("federation checkpoint gate status cannot be promoted")
        old_config_hash = canonical_config_hash(config)
    if schema.get("schema_hash") != expected_hash or manifest.get("schema_hash") != expected_hash:
        raise SystemExit("schema hash mismatch; candidate cannot be promoted")
    if (manifest.get("bundle_type") != "global_checkpoint"
            or manifest.get("status") not in {"candidate", "validated"}):
        raise SystemExit("promotion requires an initial global checkpoint candidate")
    payload = (bundle / manifest.get("payload_file", "")).resolve(strict=True)
    if bundle not in payload.parents or sha256(payload) != manifest.get("payload_sha256"):
        raise SystemExit("candidate payload checksum is invalid")
    if evidence.get("status") != "passed" or not isinstance(evidence.get("validated_at"), str):
        raise SystemExit("checkpoint validation evidence is not a passed record")
    if (evidence.get("schema_hash") != expected_hash
            or evidence.get("checkpoint_id") != (manifest.get("model_id") or manifest.get("checkpoint_id"))
            or evidence.get("payload_sha256") != manifest.get("payload_sha256")
            or not re.fullmatch(r"[a-f0-9]{64}", str(evidence.get("training_image_sha256", "")))
            or evidence.get("training_image_sha256") != schema.get("container_image_digest", "").removeprefix("sha256:")
            or evidence.get("dv_config_sha256") != schema.get("dv_config_sha256")
            or not re.fullmatch(r"[a-f0-9]{64}", str(evidence.get("base_checkpoint_index_sha256", "")))):
        raise SystemExit("checkpoint validation evidence is bound to a different schema, bundle, or runtime")
    if not re.fullmatch(r"[a-f0-9]{64}", str(evidence.get("base_checkpoint_data_sha256", ""))):
        raise SystemExit("checkpoint validation evidence does not bind the base checkpoint data shard")
    for name in ("round_trip", "restore_smoke", "inference_smoke"):
        proof = evidence.get(name)
        if (not isinstance(proof, dict) or proof.get("status") != "passed"
                or not re.fullmatch(r"[a-f0-9]{64}", str(proof.get("evidence_sha256", "")))):
            raise SystemExit(f"checkpoint validation evidence is missing a valid {name} proof")
    gate = {"status": "passed", "validated_at": evidence["validated_at"],
            **{name: evidence[name] for name in ("round_trip", "restore_smoke", "inference_smoke")}}
    if manifest.get("status") == "validated" and manifest.get("compatibility_gate") != gate:
        raise SystemExit("candidate was already promoted with different checkpoint evidence")
    if schema.get("compatibility_gate", {}).get("status") == "passed" and schema["compatibility_gate"] != gate:
        raise SystemExit("schema was already promoted with different checkpoint evidence")

    # Bundle becomes usable first. The schema remains blocked until the second
    # atomic write, so a process interruption cannot make only one side pass.
    if manifest.get("status") == "candidate":
        manifest["status"] = "validated"
        manifest["compatibility_gate"] = gate
        atomic_json(manifest_path, manifest)
    if schema.get("compatibility_gate") != gate:
        schema["compatibility_gate"] = gate
        atomic_json(schema_path, schema)
    if args.federation_config:
        if config["checkpoint"]["gate_status"] == "blocked":
            updated_text, count = re.subn(
                r"(?m)^(\s*gate_status:\s*)blocked(\s*(?:#.*)?)$",
                r"\1validated\2", config_text, count=1,
            )
            if count != 1:
                raise SystemExit("could not safely update checkpoint.gate_status")
            updated_config = yaml.safe_load(updated_text)
            if canonical_config_hash(updated_config) != old_config_hash:
                raise SystemExit("checkpoint gate promotion unexpectedly changed the experiment hash")
            fd, temp_name = tempfile.mkstemp(prefix=f".{config_path.name}.", suffix=".tmp", dir=config_path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(updated_text)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_name, config_path)
            except Exception:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass
                raise
    print(json.dumps({"status": "promoted", "schema_hash": expected_hash,
                      "checkpoint_id": manifest.get("checkpoint_id"),
                      "payload_sha256": manifest["payload_sha256"],
                      "federation_config_updated": args.federation_config is not None}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
