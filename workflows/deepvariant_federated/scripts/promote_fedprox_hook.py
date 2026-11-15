#!/usr/bin/env python3
"""Mark the FedProx hook validated only from pinned-source probe evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temp_path = Path(stream.name)
        stream.write(payload)
        stream.flush()
    temp_path.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--initial-bundle", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--patch-metadata", type=Path, required=True)
    parser.add_argument("--patched-train-py", type=Path, required=True)
    parser.add_argument("--objective-module", type=Path, required=True)
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve(strict=True)
    schema = json.loads(args.schema.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    bundle_dir = args.initial_bundle.expanduser().resolve(strict=True)
    bundle = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    evidence_path = args.evidence.expanduser().resolve(strict=True)
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    metadata = json.loads(args.patch_metadata.expanduser().resolve(strict=True).read_text(encoding="utf-8"))
    train_path = args.patched_train_py.expanduser().resolve(strict=True)
    objective_path = args.objective_module.expanduser().resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    objective_method = config["federation"].get("client_objective_method", "fedprox")

    schema_material = {key: value for key, value in schema.items()
                       if key not in {"schema_hash", "compatibility_gate"}}
    schema_hash = hashlib.sha256(json.dumps(schema_material, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    if (config["checkpoint"]["gate_status"] != "validated"
            or schema.get("schema_hash") != schema_hash
            or schema.get("compatibility_gate", {}).get("status") != "passed"):
        raise SystemExit("checkpoint compatibility gate must pass before FedProx hook promotion")
    if config["training"]["fedprox_hook_status"] not in {"implemented", "validated"}:
        raise SystemExit("FedProx hook status must be implemented before promotion")
    if bundle.get("status") != "validated" or bundle.get("schema_hash") != schema_hash:
        raise SystemExit("seed checkpoint bundle is not validated against the promoted schema")
    if (evidence.get("status") != "passed" or evidence.get("schema_hash") != schema_hash
            or evidence.get("checkpoint_id") != (bundle.get("model_id") or bundle.get("checkpoint_id"))
            or evidence.get("payload_sha256") != bundle.get("payload_sha256")
            or evidence.get("freeze_through") != config["training"]["freeze_through"]
            or evidence.get("resume_input_replay_policy") != "replay_dataset_prefix_only_when_optimizer_steps_remain"
            or evidence.get("freeze_policy") != "centralized_train_frozen_layer_flags_and_ema_clone_policy"
            or evidence.get("saved_model_export_policy") != "skip_when_federated_tensor_update_is_requested"
            or evidence.get("ema_finalization_policy") != "refresh_ema_model_from_final_raw_model_before_federated_update"
            or evidence.get("checkpoint_save_policy") != "preserve_verified_resume_checkpoint_until_first_completed_optimizer_step"
            or evidence.get("training_image_sha256") != schema.get("container_image_digest", "").removeprefix("sha256:")):
        raise SystemExit("FedProx objective evidence is bound to a different checkpoint, config, or image")
    if (not isinstance(evidence.get("mu"), (int, float)) or evidence["mu"] <= 0
            or (objective_method == "fedprox" and evidence["mu"] != config["federation"]["mu"])
            or (objective_method == "fedavg" and config["federation"]["mu"] is not None)
            or objective_method not in {"fedavg", "fedprox"}):
        raise SystemExit("objective probe mu does not match the configured FedAvg/FedProx contract")
    for name in ("optimizer_step", "positive_mu_gradient", "zero_mu_equivalence"):
        if evidence.get(name, {}).get("status") != "passed":
            raise SystemExit(f"FedProx evidence is missing the {name} proof")
    if (metadata.get("patched_train_py_sha256") != sha256(train_path)
            or metadata.get("proximal_objective_py_sha256") != sha256(objective_path)
            or evidence.get("patched_train_py_sha256") != sha256(train_path)
            or evidence.get("proximal_objective_py_sha256") != sha256(objective_path)):
        raise SystemExit("patched DeepVariant source hashes do not match the probe evidence")

    old_hash = canonical_config_hash(config)
    text = config_path.read_text(encoding="utf-8")
    updated, replacements = re.subn(
        r"(?m)^(\s*fedprox_hook_status:\s*)implemented(\s*(?:#.*)?)$",
        r"\1validated\2", text, count=1,
    )
    if config["training"]["fedprox_hook_status"] == "validated":
        updated = text
    elif replacements != 1:
        raise SystemExit("could not safely update training.fedprox_hook_status in the config")
    updated_config = yaml.safe_load(updated)
    if canonical_config_hash(updated_config) != old_hash:
        raise SystemExit("FedProx gate promotion unexpectedly changed the experiment hash")

    gate_record = {
        "status": "validated", "evidence_sha256": sha256(evidence_path),
        "schema_hash": schema_hash,
        "checkpoint_id": evidence["checkpoint_id"],
        "patched_train_py_sha256": sha256(train_path),
        "proximal_objective_py_sha256": sha256(objective_path),
        "freeze_through": config["training"]["freeze_through"],
    }
    # Keep prior gate evidence intact while allowing a validated hook upgrade
    # (such as adding the centralized freeze policy) to get its own record.
    sidecar = config_path.with_suffix(
        config_path.suffix + f".fedprox-evidence.{gate_record['patched_train_py_sha256'][:12]}"
        f".{gate_record['evidence_sha256'][:12]}.json"
    )
    if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) != gate_record:
        raise SystemExit("versioned FedProx evidence sidecar differs; refusing to overwrite")
    if not sidecar.exists():
        atomic_write(sidecar, json.dumps(gate_record, indent=2, sort_keys=True) + "\n")
    if updated != text:
        atomic_write(config_path, updated)
    print(json.dumps({"status": "validated", "config": str(config_path),
                      "evidence": str(evidence_path), "experiment_hash": old_hash}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
