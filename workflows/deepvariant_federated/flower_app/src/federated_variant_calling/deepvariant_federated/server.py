"""Server entry point for the five-site DeepVariant FedProx deployment.

Server-specific paths, Flower proxy registrations, TLS files, and validation/
evaluation commands stay in a private JSON file outside the repository. The
checkpoint validator must restore and run inference on each candidate before
the bundle is atomically published. The final evaluator must generate calls
from the committed model and run the locked server hap.py benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

import numpy as np

from .config import canonical_config_hash, load_federated_config
from ..schemas import ContractError, path_is_within
from .strategy import start_fedprox_server


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _schema_hash(schema: dict[str, Any]) -> str:
    material = {key: value for key, value in schema.items() if key not in {"schema_hash", "compatibility_gate"}}
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _proofs(result: dict[str, Any]) -> dict[str, Any]:
    gate = {"status": "passed"}
    for name in ("round_trip", "restore_smoke", "inference_smoke"):
        proof = result.get(name)
        if (not isinstance(proof, dict) or proof.get("status") != "passed"
                or not re.fullmatch(r"[a-f0-9]{64}", str(proof.get("evidence_sha256", "")))):
            raise ContractError(f"candidate checkpoint validator did not pass {name}")
        gate[name] = {"status": "passed", "evidence_sha256": proof["evidence_sha256"]}
    return gate


def _load_initial_bundle(bundle: Path, schema: dict[str, Any], schema_hash: str) -> tuple[list[np.ndarray], dict[str, Any]]:
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise ContractError("initial model bundle manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gate = manifest.get("compatibility_gate", {})
    if (manifest.get("bundle_type") != "global_checkpoint" or manifest.get("status") != "validated"
            or manifest.get("schema_hash") != schema_hash or gate.get("status") != "passed"
            or manifest.get("initial_checkpoint_files") != schema.get("initial_checkpoint_files")):
        raise ContractError("initial global model has not passed checkpoint compatibility validation")
    if any(gate.get(name, {}).get("status") != "passed"
           or not re.fullmatch(r"[a-f0-9]{64}", str(gate.get(name, {}).get("evidence_sha256", "")))
           for name in ("round_trip", "restore_smoke", "inference_smoke")):
        raise ContractError("initial global model is missing complete checkpoint smoke evidence")
    payload = (bundle / manifest.get("payload_file", "")).resolve(strict=False)
    if not path_is_within(payload, bundle) or not payload.is_file() or _sha(payload) != manifest.get("payload_sha256"):
        raise ContractError("initial model payload is missing, outside its bundle, or checksum-invalid")
    federated_classes = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    expected = [item for item in schema.get("variables", []) if item.get("variable_class") in federated_classes]
    variables = [item for item in manifest.get("variables", []) if item.get("variable_class") in federated_classes]
    variable_signature = lambda item: (
        item.get("name"), item.get("model_variable_name"), item.get("shape"),
        item.get("dtype"), item.get("variable_class"), item.get("paired_trainable_name"),
    )
    if [variable_signature(item) for item in expected] != [
            variable_signature(item) for item in variables]:
        raise ContractError("initial global model tensor order differs from the federated variable schema")
    archive = np.load(payload, allow_pickle=False)
    arrays = []
    for item in variables:
        value = np.asarray(archive[item["payload_key"]])
        if (list(value.shape) != item["shape"] or str(value.dtype) != item["dtype"]
                or value.dtype.kind != "f" or not np.isfinite(value).all()):
            raise ContractError(f"initial global variable is invalid: {item['name']}")
        tensor_hash = hashlib.sha256(value.tobytes(order="C")).hexdigest()
        if manifest.get("tensor_sha256", {}).get(item["name"]) != tensor_hash:
            raise ContractError(f"initial global variable checksum mismatch: {item['name']}")
        arrays.append(value)
    return arrays, manifest


def _load_latest_run_checkpoint(
    model_root: Path, fed_config: dict[str, Any], schema: dict[str, Any], schema_hash: str,
) -> tuple[list[np.ndarray], dict[str, Any], Path] | None:
    """Recover the highest atomically committed checkpoint for this matrix cell."""
    if not model_root.exists():
        return None
    objective = fed_config["federation"].get("client_objective_method")
    if objective not in {"fedavg", "fedprox"}:
        return None
    candidates = sorted(path for path in model_root.glob(f"{objective}-round-*") if path.is_dir())
    if not candidates:
        return None
    parsed = []
    for path in candidates:
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise ContractError(f"committed round directory lacks its manifest: {path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            round_id = int(manifest.get("round_id", -1))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ContractError(f"could not read committed checkpoint manifest: {manifest_path}") from exc
        if round_id < 1:
            raise ContractError(f"invalid federated checkpoint round in {manifest_path}")
        parsed.append((round_id, path, manifest))
    highest = max(round_id for round_id, _, _ in parsed)
    round_ids = {round_id for round_id, _, _ in parsed}
    if round_ids != set(range(1, highest + 1)):
        raise ContractError("committed federated checkpoints are not a contiguous round sequence")
    if any(sum(candidate_round == round_id for candidate_round, _, _ in parsed) != 1
           for round_id in round_ids):
        raise ContractError("multiple immutable global bundles claim the same federated round")
    for round_id, round_path, round_manifest in parsed:
        if int(round_manifest.get("round_id", -1)) != round_id:
            raise ContractError(f"checkpoint directory and manifest round differ: {round_path}")
        if round_id > 1:
            previous = next(manifest for prior_round, _, manifest in parsed if prior_round == round_id - 1)
            if round_manifest.get("source_global_model_id") != previous.get("checkpoint_id"):
                raise ContractError(f"round {round_id} is not descended from the committed round {round_id - 1} model")
    same_round = [(path, manifest) for round_id, path, manifest in parsed if round_id == highest]
    if len(same_round) != 1:
        raise ContractError(f"multiple committed global checkpoints claim RUN1050 round {highest}")
    path, manifest = same_round[0]
    if manifest.get("checkpoint_id") != path.name or manifest.get("model_id") != path.name:
        raise ContractError("latest checkpoint model ID does not match its immutable bundle directory")
    expected_cell = {
        "experiment_id": fed_config["experiment"]["id"],
        "config_hash": canonical_config_hash(fed_config),
        "client_objective_method": objective,
        "assignment_id": fed_config["federation"]["assignment_id"],
        "seed": fed_config["experiment"]["seed"],
        "schema_hash": schema_hash,
    }
    for key, expected in expected_cell.items():
        if manifest.get(key) != expected:
            raise ContractError(f"latest committed checkpoint differs from this run's {key}; refusing reset")
    if highest > int(fed_config["federation"]["rounds"]):
        raise ContractError("latest committed checkpoint is beyond the configured round count")
    arrays, validated_manifest = _load_initial_bundle(path, schema, schema_hash)
    return arrays, validated_manifest, path


def _is_official_round_zero_seed(manifest: dict[str, Any], fed_config: dict[str, Any]) -> bool:
    initialization_role = fed_config["checkpoint"]["initialization_role"]
    official_seed_ids = {initialization_role}
    if fed_config["experiment"]["id"] == "wes_deepvariant_fedprox_stage35_v1":
        official_seed_ids.add(f"{initialization_role}_stage35_seed")
    return (
        manifest.get("source_checkpoint_id") in official_seed_ids
        and manifest.get("checkpoint_id") in official_seed_ids
        and manifest.get("round_id") == 0
        and manifest.get("eligible_examples") == 0
        and manifest.get("site_id") is None
        and manifest.get("attempt_id") is None
    )


def _build_callbacks(server_config: dict[str, Any], fed_config: dict[str, Any], schema: dict[str, Any],
                     schema_hash: str):
    root = Path(server_config["model_root"]).expanduser().resolve(strict=False)
    validation_command = server_config.get("checkpoint_validation_command")
    evaluation_command = server_config.get("final_evaluation_command")
    defer_final_evaluation = server_config.get("defer_final_evaluation", False)
    if not isinstance(validation_command, list) or not validation_command or not all(isinstance(x, str) for x in validation_command):
        raise ContractError("server requires a checkpoint validation command that performs DeepVariant restore/inference")
    if not isinstance(defer_final_evaluation, bool):
        raise ContractError("defer_final_evaluation must be a boolean")
    if (not defer_final_evaluation and
            (not isinstance(evaluation_command, list) or not evaluation_command
             or not all(isinstance(x, str) for x in evaluation_command))):
        raise ContractError("server requires a final evaluator command that generates calls and runs hap.py")
    federated_classes = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    variables = [item for item in schema["variables"] if item.get("variable_class") in federated_classes]
    names = [item["name"] for item in variables]
    config_hash = canonical_config_hash(fed_config)

    def commit(round_id: int, arrays: list[np.ndarray], accepted_sites: list[str], counts: dict[str, int], metadata: dict[str, Any]):
        if len(arrays) != len(variables):
            raise ContractError("aggregate tensor count differs from the federated checkpoint schema")
        candidate_root = root / ".candidates"
        candidate_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"round-{round_id:04d}-", dir=candidate_root) as temp_name:
            temporary = Path(temp_name)
            tensor_arrays = {}
            tensor_hashes = {}
            for index, (item, array) in enumerate(zip(variables, arrays)):
                value = np.asarray(array)
                if (list(value.shape) != item["shape"] or str(value.dtype) != item["dtype"]
                        or value.dtype.kind != "f" or not np.isfinite(value).all()):
                    raise ContractError(f"aggregated tensor is invalid: {item['name']}")
                key = f"tensor_{index:05d}"
                tensor_arrays[key] = value
                tensor_hashes[item["name"]] = hashlib.sha256(value.tobytes(order="C")).hexdigest()
            payload = temporary / "tensors.npz"
            np.savez(payload, **tensor_arrays)
            payload_hash = _sha(payload)
            objective = metadata.get("client_objective_method", "fedprox")
            model_id = f"{objective}-round-{round_id:04d}-{payload_hash[:16]}"
            selected = [{**item, "payload_key": f"tensor_{index:05d}"} for index, item in enumerate(variables)]
            manifest = {
                "bundle_schema_version": schema["bundle_schema_version"],
                "bundle_type": "global_checkpoint", "status": "candidate",
                "schema_hash": schema_hash, "config_hash": metadata.get("config_hash"),
                "deepvariant_version": schema["deepvariant_version"],
                "container_image_digest": schema["container_image_digest"],
                "dv_config_sha256": schema["dv_config_sha256"],
                "reference_build": schema["reference_build"], "channel_list": schema["channel_list"],
                "example_info_sha256": schema["example_info_sha256"], "variables": selected,
                "initial_checkpoint_files": schema["initial_checkpoint_files"],
                "excluded_variable_classes": schema["excluded_variable_classes"],
                "payload_file": payload.name, "payload_sha256": payload_hash,
                "tensor_sha256": tensor_hashes,
                "source_global_model_id": metadata["round_start_checkpoint_id"],
                "checkpoint_id": model_id, "source_checkpoint_id": metadata["round_start_checkpoint_id"],
                "model_id": model_id, "experiment_id": fed_config["experiment"]["id"],
                "round_id": round_id, "site_id": None, "attempt_id": None,
                "eligible_examples": int(metadata.get("eligible_examples", sum(counts.values()))),
                "training_sample_counts": metadata.get("training_sample_counts"),
                "generated_example_counts": metadata.get("generated_example_counts"),
                "assignment_id": metadata.get("assignment_id"), "seed": metadata.get("seed"),
                "mu": metadata.get("mu"),
                "optimizer_state_policy": schema["optimizer_state_policy"],
                "ema_inference_policy": schema["ema_inference_policy"],
                "accepted_sites": accepted_sites,
                "aggregation_weights": metadata.get("aggregation_weights", counts),
                "aggregation_method": metadata.get("aggregation_method", "weighted_mean"),
                "aggregation": metadata.get("aggregation_method", "weighted_mean"),
                "client_objective_method": objective,
                "fedprox_loss_active": objective == "fedprox",
                "site_identity_policy": (
                    "untrusted_client_claims_single_host_cannon_smoke"
                    if server_config.get("allow_unisolated_cannon_smoke") is True
                    else "untrusted_client_claims_single_vm_containerized_pilot"
                    if server_config.get("allow_containerized_single_vm_claims") is True
                    else "untrusted_client_claims_single_host_brev_e2e"
                    if server_config.get("allow_untrusted_site_claims") is True
                    else "flower_proxy_allowlist"
                ),
                "client_metrics": metadata.get("client_metrics", []),
            }
            (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            validation = subprocess.run(
                [*validation_command, "--candidate-bundle", str(temporary), "--schema", str(server_config["checkpoint_schema"])],
                check=False, capture_output=True, text=True,
            )
            if validation.returncode != 0:
                raise ContractError(f"global checkpoint restore/inference validation failed: {validation.stderr[-2000:]}")
            try:
                validation_result = json.loads(validation.stdout.strip().splitlines()[-1])
            except (IndexError, json.JSONDecodeError) as exc:
                raise ContractError("checkpoint validator did not return a JSON evidence record") from exc
            gate = _proofs(validation_result)
            manifest["status"] = "validated"
            manifest["compatibility_gate"] = {
                "status": "passed", "validated_at": validation_result.get("validated_at"),
                **gate,
            }
            (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            final_path = root / model_id
            root.mkdir(parents=True, exist_ok=True)
            if final_path.exists():
                raise ContractError(f"immutable global model bundle already exists: {model_id}")
            os.rename(temporary, final_path)
            return {"checkpoint_id": model_id, "checkpoint_sha256": payload_hash,
                    "bundle_path": str(final_path)}

    def evaluate_final(round_id: int, committed: dict[str, Any]):
        if defer_final_evaluation:
            return
        if round_id != fed_config["federation"]["rounds"]:
            return
        bundle_path = Path(committed.get("bundle_path", "")).resolve(strict=True)
        if not path_is_within(bundle_path, root):
            raise ContractError("final checkpoint bundle escapes server model storage")
        result = subprocess.run(
            [*evaluation_command, "--checkpoint-bundle", str(bundle_path), "--round-id", str(round_id),
             "--model-id", str(committed["checkpoint_id"]), "--split", "server_eval_test",
             "--config-hash", config_hash],
            check=False, capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise ContractError(f"final server inference/hap.py evaluation failed: {result.stderr[-2000:]}")
        try:
            report = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise ContractError("final evaluator did not return a JSON completion record") from exc
        if report.get("status") != "completed" or not report.get("metrics_path"):
            raise ContractError("final evaluator did not report a completed hap.py benchmark")

    return commit, evaluate_final


def run(server_config_path: Path) -> Any:
    config_path = server_config_path.expanduser().resolve(strict=True)
    server_config = json.loads(config_path.read_text(encoding="utf-8"))
    required = {"federation_config", "checkpoint_schema", "initial_bundle", "model_root",
                "server_output_allowlist_root",
                "proxy_site_allowlist", "checkpoint_validation_command",
                "server_address", "input_allowlist_root", "tls"}
    optional = {"allow_untrusted_site_claims", "allow_unisolated_cannon_smoke",
                "allow_containerized_single_vm_claims", "defer_final_evaluation",
                "final_evaluation_command", "session_round_limit"}
    if not isinstance(server_config, dict) or set(server_config) - (required | optional) or required - set(server_config):
        raise ContractError(f"server config keys must be {sorted(required)} with optional {sorted(optional)}")
    allow_untrusted_site_claims = server_config.get("allow_untrusted_site_claims", False)
    if not isinstance(allow_untrusted_site_claims, bool):
        raise ContractError("allow_untrusted_site_claims must be a boolean")
    allow_unisolated_cannon_smoke = server_config.get("allow_unisolated_cannon_smoke", False)
    if not isinstance(allow_unisolated_cannon_smoke, bool):
        raise ContractError("allow_unisolated_cannon_smoke must be a boolean")
    allow_containerized_claims = server_config.get("allow_containerized_single_vm_claims", False)
    defer_final_evaluation = server_config.get("defer_final_evaluation", False)
    if not isinstance(allow_containerized_claims, bool) or not isinstance(defer_final_evaluation, bool):
        raise ContractError("containerized identity and deferred evaluation options must be booleans")
    session_round_limit = server_config.get("session_round_limit")
    if (session_round_limit is not None
            and (not isinstance(session_round_limit, int) or isinstance(session_round_limit, bool)
                 or session_round_limit < 1)):
        raise ContractError("session_round_limit must be a positive integer when provided")
    if not defer_final_evaluation and "final_evaluation_command" not in server_config:
        raise ContractError("final_evaluation_command is required unless final evaluation is deferred")
    if allow_containerized_claims and (allow_untrusted_site_claims or allow_unisolated_cannon_smoke):
        raise ContractError("containerized single-VM site claims cannot be combined with unisolated smoke modes")
    if allow_unisolated_cannon_smoke and not allow_untrusted_site_claims:
        raise ContractError("Cannon single-host smoke requires explicit untrusted site claims")
    input_root = Path(server_config["input_allowlist_root"]).expanduser().resolve(strict=True)
    for key in ("federation_config", "checkpoint_schema", "initial_bundle", "proxy_site_allowlist"):
        path = Path(server_config[key]).expanduser().resolve(strict=True)
        if not path_is_within(path, input_root):
            raise ContractError(f"server {key} escapes the server input allowlist")
        server_config[key] = str(path)
    schema_path = Path(server_config["checkpoint_schema"])
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    computed_schema_hash = _schema_hash(schema)
    if schema.get("schema_hash") not in (None, computed_schema_hash):
        raise ContractError("server checkpoint schema hash is not canonical")
    schema["schema_hash"] = computed_schema_hash
    fed_config = load_federated_config(server_config["federation_config"])
    configured_rounds = int(fed_config["federation"]["rounds"])
    if session_round_limit is not None and session_round_limit > configured_rounds:
        raise ContractError(
            f"session_round_limit ({session_round_limit}) exceeds configured rounds ({configured_rounds})"
        )
    if fed_config["checkpoint"]["gate_status"] != "validated":
        raise ContractError("checkpoint compatibility evidence must be validated before starting the server")
    if ("client_objective_method" in fed_config["federation"]
            and fed_config["training"]["fedprox_hook_status"] != "validated"):
        raise ContractError("shared RUN1050 federated training/recovery evidence must be validated before starting the server")
    initial_bundle = Path(server_config["initial_bundle"]).resolve(strict=True)
    if not path_is_within(initial_bundle, input_root):
        raise ContractError("initial global model bundle escapes server input allowlist")
    output_root = Path(server_config["server_output_allowlist_root"]).expanduser().resolve(strict=False)
    model_root = Path(server_config["model_root"]).expanduser().resolve(strict=False)
    if not path_is_within(model_root, output_root):
        raise ContractError("server model root escapes its dedicated output allowlist")
    if "deepvariant_centralized" in model_root.parts:
        raise ContractError("federated checkpoint storage cannot use centralized workflow paths")
    arrays, manifest = _load_initial_bundle(initial_bundle, schema, computed_schema_hash)
    expected_config_hash = canonical_config_hash(fed_config)
    # A stock seed bundle may have been exported before the explicit freeze
    # policy was added to the experiment config. Accept that predecessor hash
    # only for the official round-zero seed; every client update and aggregate
    # remains bound to the current hash and freeze attestation.
    legacy_seed_config = json.loads(json.dumps(fed_config))
    legacy_seed_config.get("training", {}).pop("freeze_through", None)
    legacy_seed_hash = canonical_config_hash(legacy_seed_config)
    is_official_round_zero_seed = _is_official_round_zero_seed(manifest, fed_config)
    accepted_config_hashes = {expected_config_hash}
    if is_official_round_zero_seed:
        accepted_config_hashes.add(legacy_seed_hash)
    if (manifest.get("experiment_id") != fed_config["experiment"]["id"]
            or manifest.get("config_hash") not in accepted_config_hashes):
        raise ContractError("initial WES checkpoint provenance does not match the validated pilot configuration")
    proxy_map = json.loads(Path(server_config["proxy_site_allowlist"]).read_text(encoding="utf-8"))
    if not isinstance(proxy_map, dict):
        raise ContractError("proxy_site_allowlist must be a JSON mapping")
    if allow_untrusted_site_claims:
        testing_profile = fed_config.get("execution", {}).get("profile") == "testing"
        brev_smoke = (
            testing_profile
            and os.environ.get("DVFED_BREV_UNISOLATED_E2E") == "1"
            and not proxy_map
        )
        cannon_smoke = (
            allow_unisolated_cannon_smoke
            and testing_profile
            and os.environ.get("DVFED_CANNON_UNISOLATED_SMOKE") == "1"
            and str(server_config.get("server_address", "")).startswith("127.0.0.1:")
            and not proxy_map
        )
        if not (brev_smoke or cannon_smoke):
            raise ContractError(
                "untrusted site claims require the testing profile, an explicit single-host smoke opt-in, "
                "a loopback server address for Cannon, and an empty proxy map"
            )
    containerized_identity_source = "brev_e2e"
    if allow_containerized_claims:
        if (os.environ.get("DVFED_RUN1050_CONTAINERIZED_PILOT") != "1"
                or fed_config["execution"]["profile"] != "production"
                or fed_config["experiment"]["id"] != "wes_deepvariant_run1050_v1"
                or not str(server_config["server_address"]).startswith("127.0.0.1:")
                or proxy_map):
            raise ContractError("containerized site claims require the explicit RUN1050 VM pilot marker, loopback, and an empty proxy map")
        allow_untrusted_site_claims = True
        containerized_identity_source = "containerized_single_vm_pilot"
    try:
        from flwr.common import ndarrays_to_parameters
    except ImportError as exc:
        raise ContractError("Flower is required to start the FedProx server") from exc
    committer, evaluator = _build_callbacks(server_config, fed_config, schema, computed_schema_hash)
    round_offset = 0
    restored = _load_latest_run_checkpoint(model_root, fed_config, schema, computed_schema_hash)
    if restored is not None:
        arrays, manifest, restored_path = restored
        round_offset = int(manifest["round_id"])
        if round_offset == configured_rounds:
            if not defer_final_evaluation:
                evaluator(round_offset, {
                    "checkpoint_id": manifest.get("checkpoint_id"),
                    "checkpoint_sha256": manifest.get("payload_sha256"),
                    "bundle_path": str(restored_path),
                })
            return {"status": "completed", "round_id": round_offset,
                    "checkpoint_id": manifest.get("checkpoint_id"), "resumed": True,
                    "evaluation_deferred": defer_final_evaluation}
        if session_round_limit is not None and round_offset >= session_round_limit:
            return {"status": "completed", "round_id": round_offset,
                    "checkpoint_id": manifest.get("checkpoint_id"), "resumed": True,
                    "session_round_limit": session_round_limit,
                    "evaluation_deferred": defer_final_evaluation}
    remaining_rounds = configured_rounds - round_offset
    round_limit = None
    if session_round_limit is not None:
        round_limit = session_round_limit - round_offset
    if round_limit is not None and round_limit < 1:
        raise ContractError(
            "session_round_limit must be greater than the latest committed round"
        )
    tls = server_config["tls"]
    if not isinstance(tls, dict) or set(tls) != {"root_certificate", "server_certificate", "server_private_key"}:
        raise ContractError("TLS must name the root certificate, server certificate, and private key")
    tls_paths = [Path(tls[name]).expanduser().resolve(strict=True) for name in
                 ("root_certificate", "server_certificate", "server_private_key")]
    if any(not path_is_within(path, input_root) for path in tls_paths):
        raise ContractError("server TLS material escapes the server input allowlist")
    certificates = tuple(path.read_bytes() for path in tls_paths)
    return start_fedprox_server(
        fed_config, server_address=server_config["server_address"],
        initial_parameters=ndarrays_to_parameters(arrays),
        initial_checkpoint_id=manifest.get("model_id") or manifest.get("checkpoint_id"),
        variable_schema=[item for item in schema["variables"]
                         if item.get("variable_class") in {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}],
        schema_hash=computed_schema_hash, proxy_site_allowlist=proxy_map,
        checkpoint_committer=committer, checkpoint_evaluator=evaluator,
        certificates=certificates, allow_untrusted_site_claims=allow_untrusted_site_claims,
        untrusted_identity_source=("cannon_smoke" if allow_unisolated_cannon_smoke
                                   else containerized_identity_source),
        round_offset=round_offset,
        round_limit=round_limit,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-config", required=True, type=Path)
    args = parser.parse_args()
    run(args.server_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
