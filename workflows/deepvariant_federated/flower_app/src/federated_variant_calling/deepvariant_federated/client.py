"""Site-local Flower dispatch for DeepVariant FedProx training.

All paths are read from a local site controller configuration. Flower fit
messages contain only ordered tensors and scalar training settings/metrics.
"""

from __future__ import annotations

import hashlib
import csv
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import time
import uuid
from typing import Any

import numpy as np
import yaml

from ..adapters.deepvariant_site_controller import DeepVariantSiteControllerAdapter
from ..monitoring.events import utc_now
from .config import (
    canonical_config_hash as _federated_config_hash,
    load_federated_config,
    workflow_job_timeout_seconds,
)
from .rounds import (canonical_hash, load_or_resume_attempt, sha256_file,
                     write_attempt_status, write_terminal_status)
from ..schemas import ContractError, WorkflowRequest, path_is_within, validate_client_id


def canonical_config_hash(config: dict[str, Any]) -> str:
    return _federated_config_hash(config)


class SiteTrainingExecutionError(RuntimeError):
    """A workflow task stopped and must retry through the same attempt state."""


def _safe_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        raise ContractError("checkpoint ID is not a safe identifier")
    return value


def _file(path: Any, label: str, root: Path) -> Path:
    if not isinstance(path, str) or not path:
        raise ContractError(f"site config is missing {label}")
    candidate = Path(path).expanduser().resolve(strict=False)
    if not candidate.is_file():
        raise ContractError(f"site {label} is not a file")
    if not _within(candidate, root):
        raise ContractError(f"site {label} escapes its data allowlist")
    return candidate


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


_CONTENT_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _cached_sha256(path: Path) -> str:
    stat_result = path.stat()
    key = (str(path.resolve(strict=True)), stat_result.st_size, stat_result.st_mtime_ns)
    if key not in _CONTENT_HASH_CACHE:
        _CONTENT_HASH_CACHE[key] = sha256_file(path)
    return _CONTENT_HASH_CACHE[key]


def _validate_client_storage_access(site_id: str, input_root: Path, runtime_root: Path,
                                    roots_map_path: str | Path,
                                    configured_sites: list[str] | tuple[str, ...] | None = None,
                                    allow_unmounted_server_eval: bool = False) -> dict[str, Any]:
    """Inspect storage isolation and return a report without discarding failures."""
    report: dict[str, Any] = {
        "status": "failed", "checked_at_unix": time.time(),
        "hostname": socket.gethostname(), "effective_uid": os.geteuid(),
        "foreign_roots": {}, "errors": [],
    }
    try:
        roots_file = _file(roots_map_path, "storage input roots map", runtime_root)
    except (ContractError, OSError) as exc:
        report["errors"].append(str(exc))
        return report
    report["roots_map_sha256"] = sha256_file(roots_file)
    try:
        mapping = json.loads(roots_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        report["errors"].append(f"storage input roots map is invalid or unreadable: {exc}")
        return report
    configured_sites = tuple(configured_sites or ("AFR", "AMR", "EAS", "EUR", "SAS"))
    required_owners = set(configured_sites) | {"SERVER_EVAL"}
    optional_owners = {"CENTRAL_BASELINE"}
    if (not isinstance(mapping, dict) or not required_owners.issubset(mapping)
            or set(mapping) - (required_owners | optional_owners)):
        report["errors"].append(
            "storage input roots map must list SERVER_EVAL and all five sites; CENTRAL_BASELINE is optional"
        )
        return report

    roots: dict[str, Path] = {}
    for owner, raw_root in mapping.items():
        if not isinstance(raw_root, str) or not raw_root or not Path(raw_root).is_absolute():
            report["errors"].append(f"{owner} storage input root must be an absolute path")
            continue
        roots[owner] = Path(raw_root).expanduser().resolve(strict=False)
    if report["errors"]:
        return report
    if roots[site_id] != input_root.resolve(strict=True):
        report["errors"].append("client input allowlist does not match its site entry in the storage roots map")

    names = list(roots)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            left, right = roots[left_name], roots[right_name]
            if _within(left, right) or _within(right, left):
                report["errors"].append(f"storage input roots overlap for {left_name} and {right_name}")

    for owner, root in roots.items():
        if owner == site_id:
            continue
        try:
            mode = root.stat().st_mode
        except FileNotFoundError:
            if owner == "SERVER_EVAL" and not allow_unmounted_server_eval:
                report["errors"].append(
                    "SERVER_EVAL input root must be provisioned before client startup "
                    "so its access boundary can be checked"
                )
            report["foreign_roots"][owner] = "not_visible"
            continue
        except PermissionError:
            report["foreign_roots"][owner] = "traversal_denied"
            continue
        if not stat.S_ISDIR(mode):
            report["errors"].append(f"foreign storage input root ({owner}) is not a directory")
            report["foreign_roots"][owner] = "invalid_root"
            continue
        if os.access(root, os.X_OK):
            report["errors"].append(
                f"client {site_id} can traverse another allocation's input root ({owner}); "
                "use filesystem ACLs or a contained client mount"
            )
            report["foreign_roots"][owner] = "traversable"
        else:
            report["foreign_roots"][owner] = "traversal_denied"

    report["status"] = "failed" if report["errors"] else "passed"
    return report


def _verify_containerized_site_mount(local_cfg: dict[str, Any], site_id: str) -> dict[str, Any]:
    """Validate the VM probe record bound into one RUN1050 silo container."""
    if os.environ.get("DVFED_RUN1050_CONTAINERIZED_PILOT") != "1":
        raise ContractError("RUN1050 containerized pilot environment marker is missing")
    contract_raw = local_cfg.get("mount_contract_path")
    proof_raw = local_cfg.get("isolation_probe_path")
    if not isinstance(contract_raw, str) or not isinstance(proof_raw, str):
        raise ContractError("containerized site config must name its mount contract and isolation proof")
    contract_path = Path(contract_raw).expanduser().resolve(strict=True)
    proof_path = Path(proof_raw).expanduser().resolve(strict=True)
    if not contract_path.is_file() or not proof_path.is_file():
        raise ContractError("containerized site mount contract or isolation proof is missing")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if (contract.get("site_id") != site_id or proof.get("site_id") != site_id
            or proof.get("status") != "PASS"
            or proof.get("mount_contract_sha256") != sha256_file(contract_path)
            or proof.get("read_only_inputs") is not True
            or proof.get("private_output_writable") is not True
            or proof.get("foreign_cache_and_test_paths_hidden") is not True):
        raise ContractError("containerized site mount proof does not match this silo and its frozen mount contract")
    mounts = contract.get("mounts")
    if not isinstance(mounts, list) or not mounts:
        raise ContractError("containerized site mount contract has no input mounts")
    seen_roles: set[str] = set()
    input_digests: dict[str, str] = {}
    for mount in mounts:
        if (not isinstance(mount, dict) or mount.get("read_only") not in {True, "true"}
                or mount.get("mount_type") != "directory"
                or not str(mount.get("target_path", "")).startswith("/inputs/")):
            raise ContractError("containerized site mount contract contains a writable or out-of-scope mount")
        target = Path(mount["target_path"])
        if not target.is_dir():
            raise ContractError(f"containerized site input mount is absent: {target}")
        seen_roles.add(str(mount.get("role", "")))
        role = str(mount.get("role", ""))
        if role in {"cached_train_shards", "cached_validation_shards"}:
            digest = mount.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ContractError(f"containerized {role} mount lacks its frozen SHA-256 digest")
            input_digests[role] = digest
    required_roles = {"client_manifests", "site_local_audit", "cached_train_shards",
                      "cached_validation_shards", "base_checkpoint_index", "base_checkpoint_data",
                      "example_info", "checkpoint_schema", "dv_config", "reference",
                      "parabricks_reference", "reference_fai", "federation_config"}
    if not required_roles.issubset(seen_roles):
        raise ContractError(f"containerized site mount contract lacks roles: {sorted(required_roles - seen_roles)}")
    return {"status": "passed", "site_id": site_id,
            "mount_contract_sha256": sha256_file(contract_path),
            "isolation_probe_sha256": sha256_file(proof_path),
            "cached_shard_digests": input_digests}


def _record_storage_preflight_failure(
    *, experiment_root: Path, output_site_root: Path, site_id: str, round_id: int,
    experiment_id: str, config_hash: str, round_start_checkpoint_id: str, mu: float,
    local_epochs: int, optimizer: str, learning_rate: float, report: dict[str, Any],
) -> Path:
    """Persist a failed storage check as an immutable attempt before rejecting it."""
    attempt_id = f"flower_preflight_{uuid.uuid4().hex}"
    attempt_root = create_attempt(
        experiment_root, site_id, round_id, attempt_id,
        site_allowlist_root=output_site_root,
        request={
            "experiment_id": experiment_id,
            "config_hash": config_hash,
            "round_start_checkpoint_id": round_start_checkpoint_id,
            "mu": mu,
            "preflight_only": True,
            "storage_access_check": report,
        },
    )
    error = "client storage input-root access preflight failed"
    request_record = json.loads((attempt_root / "request.json").read_text(encoding="utf-8"))
    write_terminal_status(attempt_root, {
        "status": "failed", "experiment_id": experiment_id, "site_id": site_id,
        "round_id": round_id, "attempt_id": attempt_id, "config_hash": config_hash,
        "started_at": request_record["created_at"], "finished_at": utc_now(),
        "input_hashes": ({"storage_roots_map": report["roots_map_sha256"]}
                         if report.get("roots_map_sha256") else {}),
        "workflow_id": None, "slurm_job_id": None, "exit_status": None,
        "round_start_checkpoint_id": round_start_checkpoint_id,
        "checkpoint_id": None, "checkpoint_sha256": None,
        "eligible_examples": 0, "mu": mu, "local_epochs": local_epochs,
        "local_steps": 0, "optimizer": optimizer, "learning_rate": learning_rate,
        "train_metrics": {}, "validation_metrics": {}, "update_norm": None,
        "error": error, "stage": "storage_access_preflight",
        "storage_access_check": report,
    })
    metrics_path = attempt_root / "metrics.json"
    temp_metrics = metrics_path.with_name(f".{metrics_path.name}.{attempt_id}.tmp")
    temp_metrics.write_text(json.dumps({
        "metric_type": "client_training", "status": "not_run",
        "experiment_id": experiment_id, "site_id": site_id, "round_id": round_id,
        "attempt_id": attempt_id, "config_hash": config_hash,
        "round_start_checkpoint_id": round_start_checkpoint_id, "mu": mu,
        "storage_access_check": report, "metrics": {}, "error": error,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp_metrics.replace(metrics_path)
    return attempt_root


def _load_schema(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    schema = json.loads(path.read_text(encoding="utf-8"))
    gate = schema.get("compatibility_gate", {})
    if gate.get("status") != "passed" or any(
            gate.get(name, {}).get("status") != "passed"
            or not re.fullmatch(r"[a-f0-9]{64}", str(gate.get(name, {}).get("evidence_sha256", "")))
            for name in ("round_trip", "restore_smoke", "inference_smoke")):
        raise ContractError("DeepVariant checkpoint schema has not passed round-trip, restore, and inference gates")
    material = {key: value for key, value in schema.items() if key not in {"schema_hash", "compatibility_gate"}}
    digest = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if schema.get("schema_hash") not in (None, digest):
        raise ContractError("checkpoint schema hash is not canonical")
    supported = {"trainable_weight", "ema_inference_weight", "non_trainable_model_state"}
    variables = [item for item in schema.get("variables", []) if item.get("variable_class") in supported]
    if not variables or len({item.get("name") for item in variables}) != len(variables):
        raise ContractError("checkpoint schema needs unique ordered federated variables")
    if not any(item.get("variable_class") == "trainable_weight" for item in variables):
        raise ContractError("checkpoint schema needs at least one proximal trainable weight")
    if any(not item.get("model_variable_name") for item in variables):
        raise ContractError("checkpoint schema does not map every tensor to a DeepVariant model variable")
    ema_pairs = {item.get("paired_trainable_name"): item.get("model_variable_name") for item in variables
                 if item.get("variable_class") == "ema_inference_weight"}
    trainable_names = {item.get("name"): item.get("model_variable_name") for item in variables
                       if item.get("variable_class") == "trainable_weight"}
    if not ema_pairs or ema_pairs != trainable_names:
        raise ContractError("EMA inference schema must pair every trainable weight exactly once")
    if schema.get("ema_inference_policy") != "weighted_mean_of_deepvariant_ema_model_variables_initialized_from_round_start_raw_weights":
        raise ContractError("checkpoint schema does not declare the supported EMA inference policy")
    return schema, variables, digest


def _training_person_count(manifest: Path) -> int:
    """Count unique people in the silo's audited training manifest."""
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(4096)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="\t,")
        except csv.Error:
            dialect = csv.excel_tab
        reader = csv.DictReader(stream, dialect=dialect)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise ContractError("training manifest must contain a sample_id column for person-count weighting")
        ids = {str(row.get("sample_id", "")).strip() for row in reader}
    ids.discard("")
    if not ids:
        raise ContractError("training manifest contains no sample IDs")
    return len(ids)


def _directory_hash(root: Path) -> str:
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ContractError(f"reused example view contains a symlink: {path}")
        if path.is_file():
            records.append((path.relative_to(root).as_posix(), sha256_file(path)))
    if not records:
        raise ContractError(f"reused example view contains no files: {root}")
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def _write_round_start_bundle(
    arrays: list[np.ndarray], *, schema: dict[str, Any], variables: list[dict[str, Any]], schema_hash: str,
    site_config: dict[str, Any], site_id: str, experiment_id: str, server_round: int,
    model_id: str, shared_root: Path,
) -> Path:
    model_id = _safe_id(model_id)
    if len(arrays) != len(variables):
        raise ContractError("Flower global tensor count differs from the checkpoint schema")
    payload_arrays: dict[str, np.ndarray] = {}
    bundled_variables = []
    tensor_hashes = {}
    for index, (array, item) in enumerate(zip(arrays, variables)):
        value = np.asarray(array)
        if (list(value.shape) != item.get("shape") or str(value.dtype) != item.get("dtype")
                or value.dtype.kind != "f" or not np.isfinite(value).all()):
            raise ContractError(f"Flower global tensor differs from schema: {item.get('name')}")
        key = f"tensor_{index:05d}"
        payload_arrays[key] = value
        bundled_variables.append({**item, "payload_key": key})
        tensor_hashes[item["name"]] = hashlib.sha256(value.tobytes(order="C")).hexdigest()

    model_digest = hashlib.sha256(model_id.encode()).hexdigest()[:16]
    bundle = (shared_root / "flower_received" / f"round_{server_round:04d}" / f"model_{model_digest}").resolve(strict=False)
    if not _within(bundle, shared_root):
        raise ContractError("received checkpoint bundle escapes the site-local shared model root")
    payload_path = bundle / "tensors.npz"
    if bundle.exists():
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("model_id") != model_id or manifest.get("schema_hash") != schema_hash:
            raise ContractError("immutable received global bundle path conflicts with existing metadata")
        if sha256_file(payload_path) != manifest.get("payload_sha256"):
            raise ContractError("existing received global bundle checksum mismatch")
        return bundle
    bundle.mkdir(parents=True, exist_ok=False)
    np.savez(payload_path, **payload_arrays)
    manifest = {
        "bundle_schema_version": schema.get("bundle_schema_version"),
        "bundle_type": "global_checkpoint", "status": "validated", "schema_hash": schema_hash,
        "config_hash": canonical_config_hash(load_federated_config(site_config["federation_config"])),
        "deepvariant_version": schema["deepvariant_version"],
        "container_image_digest": schema["container_image_digest"],
        "dv_config_sha256": schema["dv_config_sha256"], "reference_build": schema["reference_build"],
        "channel_list": schema["channel_list"], "example_info_sha256": schema["example_info_sha256"],
        "initial_checkpoint_files": schema["initial_checkpoint_files"],
        "variables": bundled_variables, "excluded_variable_classes": schema["excluded_variable_classes"],
        "payload_file": payload_path.name, "payload_sha256": sha256_file(payload_path),
        "tensor_sha256": tensor_hashes, "source_global_model_id": model_id,
        "checkpoint_id": model_id, "model_id": model_id, "source_checkpoint_id": model_id,
        "experiment_id": experiment_id, "round_id": server_round - 1,
        "site_id": None, "attempt_id": None, "eligible_examples": 0, "mu": None,
        "optimizer_state_policy": schema["optimizer_state_policy"],
        "ema_inference_policy": schema["ema_inference_policy"],
        "compatibility_gate": schema["compatibility_gate"],
    }
    temp = bundle / ".manifest.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, bundle / "manifest.json")
    return bundle


def run_deepvariant_fedprox_client(
    arrays: list[np.ndarray],
    fit_config: dict[str, Any],
    *,
    trusted_site_id: str,
    site_config_path: str | Path,
) -> tuple[list[np.ndarray], int, dict[str, Any]]:
    """Run one immutable site attempt and return its validated tensor update."""
    validate_client_id(trusted_site_id, "trusted Flower site identity")
    local_path = Path(site_config_path).expanduser().resolve(strict=True)
    local_cfg = yaml.safe_load(local_path.read_text(encoding="utf-8"))
    if not isinstance(local_cfg, dict) or local_cfg.get("site_id") != trusted_site_id:
        raise ContractError("site controller config identity does not match the trusted Flower node identity")

    fed_config_path = Path(local_cfg["federation_config"]).expanduser().resolve(strict=True)
    fed_config = load_federated_config(fed_config_path)
    objective = fed_config["federation"].get("client_objective_method", "fedprox")
    if trusted_site_id not in fed_config["federation"]["sites"]:
        raise ContractError("trusted site is not in the configured federation")
    if fed_config["checkpoint"]["gate_status"] != "validated":
        raise ContractError("DeepVariant checkpoint compatibility gate must be validated before Flower clients can train")
    if objective == "fedprox" and fed_config["training"]["fedprox_hook_status"] != "validated":
        raise ContractError("FedProx compatibility gate must be validated before FedProx clients can train")
    expected_hash = canonical_config_hash(fed_config)
    if fit_config.get("config_hash") != expected_hash:
        raise ContractError("server and client federation configuration hashes differ")
    freeze_through = fed_config["training"]["freeze_through"]
    if fit_config.get("freeze_through") != freeze_through:
        raise ContractError("server and client DeepVariant freeze policies differ")
    tune_every_steps = int(fed_config["training"].get("tune_every_steps", 5000))
    if fit_config.get("tune_every_steps") != tune_every_steps:
        raise ContractError("server and client DeepVariant tune intervals differ")
    nextflow_profile = local_cfg.get("nextflow_profile", "slurm")
    if nextflow_profile not in {"slurm", "local"}:
        raise ContractError("site nextflow_profile must be slurm or local")
    containerized_site_execution = local_cfg.get("containerized_site_execution", False)
    if not isinstance(containerized_site_execution, bool):
        raise ContractError("containerized_site_execution must be a boolean")
    if nextflow_profile == "local" and not (
        local_cfg.get("allow_unisolated_brev_e2e") is True
        and fed_config.get("execution", {}).get("profile") == "testing"
        and os.environ.get("DVFED_BREV_UNISOLATED_E2E") == "1"
    ) and not (
        containerized_site_execution
        and os.environ.get("DVFED_RUN1050_CONTAINERIZED_PILOT") == "1"
    ):
        raise ContractError("local Nextflow execution requires an explicit testing smoke or verified RUN1050 silo container")
    nextflow_threads = local_cfg.get("nextflow_threads", 2)
    if (not isinstance(nextflow_threads, int) or isinstance(nextflow_threads, bool)
            or nextflow_threads < 1 or nextflow_threads > 8):
        raise ContractError("nextflow_threads must be an integer from 1 through 8")
    skip_tfrecord_shuffle = local_cfg.get("skip_tfrecord_shuffle", False)
    if not isinstance(skip_tfrecord_shuffle, bool):
        raise ContractError("skip_tfrecord_shuffle must be true or false")
    requested_method = fit_config.get("client_objective_method", "fedprox")
    if requested_method != objective:
        raise ContractError("server and client local objective methods differ")
    if objective == "fedprox":
        if fit_config.get("fedprox_loss_active") is not True:
            raise ContractError("server did not request an active FedProx client objective")
        try:
            mu = float(fit_config["fedprox_mu"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("server fit config is missing FedProx mu") from exc
        if not math.isfinite(mu) or mu <= 0:
            raise ContractError("FedProx requires mu > 0")
    else:
        if fit_config.get("fedprox_loss_active") is not False or fit_config.get("fedprox_mu") is not None:
            raise ContractError("FedAvg server config must not activate or parameterize a proximal loss")
        mu = None
    try:
        round_id = int(fit_config["server_round"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("server fit config is missing round settings") from exc
    if round_id < 1:
        raise ContractError("invalid Flower server round")

    input_root = Path(local_cfg["input_allowlist_root"]).expanduser().resolve(strict=True)
    reuse_train_examples_dir = None
    reuse_train_examples_raw = local_cfg.get("reuse_train_examples_dir")
    if reuse_train_examples_raw is not None:
        reuse_train_examples_dir = Path(reuse_train_examples_raw).expanduser().resolve(strict=True)
        if (not reuse_train_examples_dir.is_dir()
                or not _within(reuse_train_examples_dir, input_root)):
            raise ContractError("reused train examples must be a directory inside the site input allowlist")
        if not skip_tfrecord_shuffle:
            raise ContractError("reusing train examples requires skip_tfrecord_shuffle=true")
    reuse_validation_examples_dir = None
    reuse_validation_examples_raw = local_cfg.get("reuse_validation_examples_dir")
    if reuse_validation_examples_raw is not None:
        reuse_validation_examples_dir = Path(reuse_validation_examples_raw).expanduser().resolve(strict=True)
        if (not reuse_validation_examples_dir.is_dir()
                or not _within(reuse_validation_examples_dir, input_root)):
            raise ContractError("reused validation examples must be a directory inside the site input allowlist")
        if not skip_tfrecord_shuffle:
            raise ContractError("reusing validation examples requires skip_tfrecord_shuffle=true")
    run1050_cached_examples_only = "client_objective_method" in fed_config["federation"]
    if run1050_cached_examples_only and (
            reuse_train_examples_dir is None or reuse_validation_examples_dir is None
            or not skip_tfrecord_shuffle):
        raise ContractError(
            "RUN1050 clients must use both silo-local cached-shard views without shuffling or regeneration"
        )
    if containerized_site_execution and not run1050_cached_examples_only:
        raise ContractError("containerized site execution is enabled only for the cached RUN1050 design")
    runtime_root = Path(local_cfg["runtime_allowlist_root"]).expanduser().resolve(strict=True)
    if containerized_site_execution:
        if input_root != Path("/inputs") or runtime_root != Path("/runtime"):
            raise ContractError("containerized RUN1050 clients must use the narrow /inputs and /runtime roots")
        for field in ("mount_contract_path", "isolation_probe_path"):
            path = Path(local_cfg.get(field, "")).expanduser().resolve(strict=True)
            if not path_is_within(path, runtime_root):
                raise ContractError(f"containerized site {field} escapes its runtime allowlist")
        local_cfg["containerized_isolation_check"] = _verify_containerized_site_mount(
            local_cfg, trusted_site_id,
        )
    gpu_slot_gate_enabled = local_cfg.get("gpu_slot_gate_enabled", False)
    if (not isinstance(gpu_slot_gate_enabled, bool)
            or (gpu_slot_gate_enabled and trusted_site_id != "S5")):
        raise ContractError("the RUN1050 GPU slot gate may be enabled only for S5")
    shared_root = Path(local_cfg["shared_checkpoint_root"]).expanduser().resolve(strict=False)
    output_site_root = Path(local_cfg["output_allowlist_root"]).expanduser().resolve(strict=False)
    experiment_root = Path(local_cfg["experiment_root"]).expanduser().resolve(strict=False)
    if output_site_root != (experiment_root / "sites" / trusted_site_id).resolve(strict=False):
        raise ContractError("site output allowlist must equal experiment_root/sites/<trusted site>")
    model_id = _safe_id(fit_config.get("round_start_checkpoint_id"))
    experiment_id = fed_config["experiment"]["id"]
    storage_access_check = _validate_client_storage_access(
        trusted_site_id, input_root, runtime_root, local_cfg.get("storage_input_roots_file"),
        configured_sites=fed_config["federation"]["sites"],
        allow_unmounted_server_eval=containerized_site_execution,
    )
    waived_brev_access = (
        storage_access_check["status"] == "failed"
        and local_cfg.get("allow_unisolated_brev_e2e") is True
        and fed_config.get("execution", {}).get("profile") == "testing"
        and os.environ.get("DVFED_BREV_UNISOLATED_E2E") == "1"
    )
    if waived_brev_access:
        # One Brev VM cannot provide the Cannon per-silo access boundary. Keep
        # the failed check in the attempt record and label the explicit waiver.
        storage_access_check["status"] = "waived_single_host_unisolated"
        storage_access_check["waiver"] = (
            "explicit Brev single-host stage-35 E2E; all five site roots are "
            "visible to one account, so this does not establish silo isolation"
        )
    cannon_errors = storage_access_check.get("errors", [])
    waived_cannon_access = (
        storage_access_check["status"] == "failed"
        and local_cfg.get("allow_unisolated_cannon_smoke") is True
        and fed_config.get("execution", {}).get("profile") == "testing"
        and os.environ.get("DVFED_CANNON_UNISOLATED_SMOKE") == "1"
        and bool(cannon_errors)
        and all("can traverse another allocation's input root (" in error for error in cannon_errors)
    )
    if waived_cannon_access:
        # A Cannon single-account smoke may exercise the training code, but its
        # logical clients can read one another's roots. Record that limitation
        # explicitly and waive only those expected traversal errors.
        storage_access_check["status"] = "waived_single_host_unisolated"
        storage_access_check["waiver"] = (
            "explicit Cannon single-host smoke; all five site roots are visible "
            "to one account, so this does not establish silo isolation"
        )
    if storage_access_check["status"] not in {"passed", "waived_single_host_unisolated"}:
        failed_attempt_root = _record_storage_preflight_failure(
            experiment_root=experiment_root, output_site_root=output_site_root,
            site_id=trusted_site_id, round_id=round_id, experiment_id=experiment_id,
            config_hash=expected_hash, round_start_checkpoint_id=model_id, mu=mu,
            local_epochs=int(fit_config["local_epochs"]),
            optimizer=str(fit_config["optimizer"]),
            learning_rate=float(fit_config["learning_rate"]),
            report=storage_access_check,
        )
        raise ContractError(
            "client storage access preflight failed; failure report persisted at "
            f"{failed_attempt_root / 'request.json'}"
        )
    schema_path = _file(local_cfg.get("checkpoint_schema"), "checkpoint schema", input_root)
    schema, variables, schema_hash = _load_schema(schema_path)
    dv_config = _file(local_cfg.get("dv_config"), "dv_config.py", input_root)
    if sha256_file(dv_config) != schema.get("dv_config_sha256"):
        raise ContractError("site dv_config.py hash differs from the checkpoint schema")
    if schema.get("reference_build") != fed_config["data"]["reference_build"]:
        raise ContractError("checkpoint schema reference build differs from the federation config")
    if fit_config.get("federated_schema_hash") != schema_hash:
        raise ContractError("server and client checkpoint schema hashes differ")
    expected_names = [item["name"] for item in variables]
    if fit_config.get("variable_names_json") != json.dumps(expected_names, separators=(",", ":")):
        raise ContractError("Flower requested variable names differ from the checkpoint schema")
    round_bundle = _write_round_start_bundle(arrays, schema=schema, variables=variables,
                                             schema_hash=schema_hash, site_config=local_cfg,
                                             site_id=trusted_site_id, experiment_id=experiment_id,
                                             server_round=round_id, model_id=model_id,
                                             shared_root=shared_root)

    train_manifest = _file(local_cfg.get("train_manifest"), "train manifest", input_root)
    training_sample_count = _training_person_count(train_manifest)
    expected_person_count = fed_config["federation"].get("expected_training_sample_counts", {}).get(trusted_site_id)
    if expected_person_count is not None and training_sample_count != expected_person_count:
        raise ContractError("local training manifest person count differs from the frozen assignment")
    validation_manifest = _file(local_cfg.get("validation_manifest"), "validation manifest", input_root)
    reference = _file(local_cfg.get("reference"), "reference", input_root)
    parabricks_reference = _file(local_cfg.get("parabricks_reference"), "Parabricks reference", input_root)
    reference_fai = _file(local_cfg.get("reference_fai"), "reference FAI", input_root)
    example_info = _file(local_cfg.get("example_info"), "example_info.json", input_root)
    if sha256_file(example_info) != schema.get("example_info_sha256"):
        raise ContractError("site example_info.json hash differs from the checkpoint schema")
    base_index = _file(local_cfg.get("base_checkpoint_index"), "initial checkpoint index", input_root)
    base_data = _file(local_cfg.get("base_checkpoint_data"), "initial checkpoint data", input_root)
    expected_initial_files = {item.get("name"): item.get("sha256")
                              for item in schema.get("initial_checkpoint_files", [])}
    if set(expected_initial_files) != {base_index.name, base_data.name}:
        raise ContractError("site checkpoint shard set differs from the approved initial model schema")
    for path in (base_index, base_data):
        if expected_initial_files.get(path.name) != sha256_file(path):
            raise ContractError(f"site initial checkpoint file does not match the approved schema: {path.name}")
    audit_paths = {name: _file(local_cfg.get(name), name, input_root) for name in
                   ("silo_assignments", "relatedness_audit", "silo_diagnostics")}
    runtime = local_cfg.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ContractError("site runtime settings must be a mapping")
    runtime_paths = {}
    for name in ("make_examples_image", "training_image", "samtools_executable", "singularity_executable",
                 "shuffle_python", "shuffle_script"):
        raw = runtime.get(name)
        if not isinstance(raw, str) or not raw:
            raise ContractError(f"site runtime is missing {name}")
        resolved = Path(raw).expanduser().resolve(strict=False)
        if not _within(resolved, runtime_root) or not resolved.is_file():
            raise ContractError(f"site runtime {name} is missing or escapes its runtime allowlist")
        runtime_paths[name] = str(resolved)

    input_hashes = {"train_manifest": _cached_sha256(train_manifest),
                    "validation_manifest": _cached_sha256(validation_manifest),
                    "reference": _cached_sha256(reference),
                    "parabricks_reference": _cached_sha256(parabricks_reference),
                    "checkpoint_schema": _cached_sha256(schema_path),
                    "dv_config": _cached_sha256(dv_config),
                    "example_info": _cached_sha256(example_info)}
    input_hashes["base_checkpoint_index"] = _cached_sha256(base_index)
    input_hashes["base_checkpoint_data"] = _cached_sha256(base_data)
    for runtime_name, runtime_path in runtime_paths.items():
        input_hashes[f"runtime_{runtime_name}"] = _cached_sha256(Path(runtime_path))
    for audit_name, audit_path in audit_paths.items():
        input_hashes[audit_name] = sha256_file(audit_path)
    cached_shard_digests = local_cfg.get("containerized_isolation_check", {}).get(
        "cached_shard_digests", {})
    if reuse_train_examples_dir is not None:
        if containerized_site_execution:
            digest = cached_shard_digests.get("cached_train_shards")
            if not isinstance(digest, str):
                raise ContractError("containerized site mount lacks its audited training-shard digest")
            input_hashes["reuse_train_examples"] = digest
        else:
            input_hashes["reuse_train_examples"] = _directory_hash(reuse_train_examples_dir)
    if reuse_validation_examples_dir is not None:
        if containerized_site_execution:
            digest = cached_shard_digests.get("cached_validation_shards")
            if not isinstance(digest, str):
                raise ContractError("containerized site mount lacks its audited tune-shard digest")
            input_hashes["reuse_validation_examples"] = digest
        else:
            input_hashes["reuse_validation_examples"] = _directory_hash(reuse_validation_examples_dir)
    if reuse_validation_examples_dir is not None:
        reuse_validation_manifest = reuse_validation_examples_dir / "validation_examples_manifest.json"
        if not reuse_validation_manifest.is_file():
            raise ContractError("reused validation examples lack validation_examples_manifest.json")
        try:
            reuse_validation_provenance = json.loads(reuse_validation_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractError(f"could not read validation example provenance: {exc}") from exc
        for provenance_key, input_key in (("validation_manifest_sha256", "validation_manifest"),
                                          ("reference_sha256", "reference"),
                                          ("parabricks_reference_sha256", "parabricks_reference"),
                                          ("example_info_sha256", "example_info")):
            if reuse_validation_provenance.get(provenance_key) != input_hashes[input_key]:
                raise ContractError(f"reused validation examples do not match current {input_key}")
        if (reuse_validation_provenance.get("site_id") != trusted_site_id
                or reuse_validation_provenance.get("reference_build") != fed_config["data"]["reference_build"]):
            raise ContractError("reused validation examples have a different site or reference build")
        input_hashes["reuse_validation_examples_manifest"] = _cached_sha256(reuse_validation_manifest)
    resume_material = {
        "experiment_id": experiment_id, "site_id": trusted_site_id, "round_id": round_id,
        "config_hash": expected_hash, "round_start_checkpoint_id": model_id,
        "client_objective_method": objective, "assignment_id": fit_config.get("assignment_id"),
        "seed": fit_config.get("seed"), "input_hashes": input_hashes,
        "local_epochs": int(fit_config["local_epochs"]), "freeze_through": freeze_through,
        "optimizer": str(fit_config["optimizer"]), "batch_size": int(fit_config["batch_size"]),
        "learning_rate": float(fit_config["learning_rate"]),
        "momentum": float(fit_config["momentum"]), "use_ema": bool(fit_config["use_ema"]),
        "ema_momentum": float(fit_config["ema_momentum"]), "tune_every_steps": tune_every_steps,
    }
    resume_fingerprint = canonical_hash(resume_material)
    attempt_id = f"flower_{resume_fingerprint[:32]}"
    attempt_request = {
                                      "experiment_id": experiment_id, "config_hash": expected_hash,
                                      "round_start_checkpoint_id": model_id, "mu": mu,
                                      "client_objective_method": objective,
                                      "assignment_id": fit_config.get("assignment_id"),
                                      "seed": fit_config.get("seed"),
                                      "resume_fingerprint": resume_fingerprint,
                                      "resume_material": resume_material,
                                      "storage_access_check": storage_access_check,
                                      "local_epochs": int(fit_config["local_epochs"]),
                                      "freeze_through": freeze_through,
                                      "optimizer": str(fit_config["optimizer"]),
                                      "learning_rate": float(fit_config["learning_rate"]),
                                      "input_hashes": input_hashes,
                                      "inputs": [{"role": "train_manifest", "path": str(train_manifest)},
                                                 {"role": "validation_manifest", "path": str(validation_manifest)},
                                                 {"role": "reference", "path": str(reference)},
                                                 {"role": "parabricks_reference", "path": str(parabricks_reference)},
                                                 {"role": "round_start_bundle", "path": str(round_bundle)},
                                                 *([{"role": "reused_validation_examples_manifest",
                                                    "path": str(reuse_validation_manifest)}]
                                                   if reuse_validation_examples_dir is not None else [])],
                                  }
    attempt_root, attempt_state = load_or_resume_attempt(
        experiment_root, trusted_site_id, round_id, attempt_id,
        site_allowlist_root=output_site_root,
        request=attempt_request,
    )
    resume_attempt = (attempt_state not in {"created", "completed"}
                      or (attempt_root / "nextflow" / "work" / "command.json").exists())
    params: dict[str, Any] = {
        "attempt_id": attempt_id, "round_start_bundle": str(round_bundle),
        "resume_attempt": resume_attempt,
        "shared_checkpoint_root": str(shared_root), "train_manifest": str(train_manifest),
        "validation_manifest": str(validation_manifest), "reference": str(reference),
        "parabricks_reference": str(parabricks_reference),
        "reference_fai": str(reference_fai), "example_info": str(example_info), "dv_config": str(dv_config),
        "checkpoint_schema": str(schema_path),
        "input_allowlist_root": str(input_root), "runtime_allowlist_root": str(runtime_root),
        "base_checkpoint_index": str(base_index), "base_checkpoint_data": str(base_data),
        "silo_assignments": str(audit_paths["silo_assignments"]),
        "relatedness_audit": str(audit_paths["relatedness_audit"]),
        "silo_diagnostics": str(audit_paths["silo_diagnostics"]),
        "site_id": trusted_site_id, "round_id": round_id, "experiment_id": experiment_id,
        "config_hash": expected_hash, "round_start_checkpoint_id": model_id,
        "schema_hash": schema_hash, "mu": mu,
        "client_objective_method": objective,
        "resume_fingerprint": resume_fingerprint,
        "federated_seed": int(fit_config.get("seed", 0)),
        "assignment_id": str(fit_config.get("assignment_id", "")),
        "training_sample_count": training_sample_count,
        "round_start_checkpoint_id": model_id,
        "local_epochs": int(fit_config["local_epochs"]), "batch_size": int(fit_config["batch_size"]),
        "learning_rate": float(fit_config["learning_rate"]), "optimizer": str(fit_config["optimizer"]),
        "momentum": float(fit_config["momentum"]), "use_ema": bool(fit_config["use_ema"]),
        "ema_momentum": float(fit_config["ema_momentum"]),
        "freeze_through": freeze_through,
        "tune_every_steps": tune_every_steps,
        "make_examples_image": runtime_paths["make_examples_image"],
        "training_image": runtime_paths["training_image"],
        "samtools_executable": runtime_paths["samtools_executable"],
        "singularity_executable": runtime_paths["singularity_executable"],
        "shuffle_python": runtime_paths["shuffle_python"],
        "shuffle_script": runtime_paths["shuffle_script"],
        "skip_tfrecord_shuffle": skip_tfrecord_shuffle,
        "reuse_train_examples_dir": (str(reuse_train_examples_dir)
                                      if reuse_train_examples_dir is not None else None),
        "reuse_validation_examples_dir": (str(reuse_validation_examples_dir)
                                           if reuse_validation_examples_dir is not None else None),
        "run1050_cached_examples_only": run1050_cached_examples_only,
        "assignment_id": str(fit_config.get("assignment_id", "")),
        "reuse_train_examples_digest": input_hashes.get("reuse_train_examples"),
        "reuse_validation_examples_digest": input_hashes.get("reuse_validation_examples"),
        "cached_counts_cache": str(
            output_site_root / "cache_attestations" /
            f"{_safe_id(str(fit_config.get('assignment_id', '')))}.json"
        ) if run1050_cached_examples_only else None,
        "reference_build": fed_config["data"]["reference_build"],
        "nextflow_threads": nextflow_threads,
    }
    if trusted_site_id == "S5" and gpu_slot_gate_enabled:
        params["gpu_slot_gate_dir"] = str(output_site_root / "gpu_slot_gate")
    # Keep the adapter-level identifier inside the shared 64-character ID
    # contract. The full experiment/site/round/attempt identity is persisted
    # separately in the request and attempt metadata.
    experiment_tag = hashlib.sha256(experiment_id.encode("utf-8")).hexdigest()[:8]
    workflow_run_id = f"dv_{experiment_tag}_{trusted_site_id}_r{round_id}_{attempt_id}"
    request = WorkflowRequest(
        run_id=workflow_run_id, pipeline="deepvariant",
        silo_id=trusted_site_id, round_id=round_id, manifest_path=str(train_manifest),
        reference_path=str(reference), output_root=str(attempt_root), initial_checkpoint_path=str(base_index),
        params=params, input_root=str(input_root), output_allowlist_root=str(output_site_root),
        profile=("local" if nextflow_profile == "local" else "slurm"),
        dry_run=False, timeout_seconds=workflow_job_timeout_seconds(fed_config),
    )
    adapter = DeepVariantSiteControllerAdapter(
        local_cfg["workflow_entrypoint"], fed_config_path,
        runner=None,
    )
    try:
        result = None if attempt_state == "completed" else adapter.run(request)
    except Exception as exc:
        attempt_request = json.loads((attempt_root / "request.json").read_text(encoding="utf-8"))
        terminal = {
            "status": "recoverable_failure",
            "experiment_id": experiment_id, "site_id": trusted_site_id,
            "round_id": round_id, "attempt_id": attempt_id,
            "started_at": attempt_request.get("created_at"),
            "finished_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z"),
            "config_hash": expected_hash, "input_hashes": attempt_request.get("input_hashes", {}),
            "workflow_id": request.run_id, "slurm_job_id": None, "exit_status": None,
            "round_start_checkpoint_id": model_id, "checkpoint_id": None,
            "checkpoint_sha256": None, "eligible_examples": 0, "mu": mu,
            "local_epochs": int(fit_config.get("local_epochs", 0)), "local_steps": 0,
            "optimizer": str(fit_config.get("optimizer", "")),
            "freeze_through": freeze_through,
            "learning_rate": float(fit_config.get("learning_rate", 0.0)),
            "train_metrics": {}, "validation_metrics": {}, "update_norm": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
        status_path = attempt_root / "status.json"
        prior_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        if prior_status.get("status") not in {"completed", "failed", "cancelled", "timed_out"}:
            write_attempt_status(attempt_root, terminal)
        metrics_path = attempt_root / "metrics.json"
        temp_metrics = metrics_path.with_name(f".{metrics_path.name}.{attempt_id}.tmp")
        temp_metrics.write_text(json.dumps({
            "metric_type": "client_training", "status": "not_run",
            "experiment_id": experiment_id, "site_id": trusted_site_id,
            "round_id": round_id, "attempt_id": attempt_id, "config_hash": expected_hash,
            "round_start_checkpoint_id": model_id, "mu": mu, "metrics": {},
            "error": f"{type(exc).__name__}: {exc}",
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp_metrics.replace(metrics_path)
        raise
    if result is not None and result.status != "completed":
        raise SiteTrainingExecutionError(
            result.error or f"site training stopped with status {result.status}; retry the same attempt"
        )

    update_dir = attempt_root / "update.bundle"
    update_manifest = json.loads((update_dir / "manifest.json").read_text(encoding="utf-8"))
    payload = (update_dir / update_manifest.get("payload_file", "")).resolve(strict=True)
    if not _within(payload, update_dir) or sha256_file(payload) != update_manifest.get("payload_sha256"):
        raise ContractError("site update payload is missing or checksum-invalid")
    if (update_manifest.get("bundle_type") != "client_update"
            or update_manifest.get("status") != "validated"
            or update_manifest.get("client_objective_method") != objective
            or update_manifest.get("fedprox_loss_active") is not (objective == "fedprox")
            or update_manifest.get("experiment_id") != experiment_id
            or update_manifest.get("site_id") != trusted_site_id
            or int(update_manifest.get("round_id", -1)) != round_id
            or update_manifest.get("attempt_id") != attempt_id
            or update_manifest.get("schema_hash") != schema_hash
            or update_manifest.get("source_global_model_id") != model_id
            or update_manifest.get("round_start_checkpoint_id") != model_id
            or update_manifest.get("resume_fingerprint") != resume_fingerprint
            or update_manifest.get("assignment_id") != fit_config.get("assignment_id")
            or int(update_manifest.get("seed", -1)) != int(fit_config.get("seed", -2))
            or int(update_manifest.get("training_sample_count", -1)) != training_sample_count
            or update_manifest.get("aggregation_method") != "person_count_weighted_fedavg"
            or update_manifest.get("mu") != mu
            or update_manifest.get("freeze_through") != freeze_through):
        raise ContractError("site update metadata differs from the Flower round contract")
    update_archive = np.load(payload, allow_pickle=False)
    update_arrays = [np.asarray(update_archive[f"tensor_{index:05d}"]) for index in range(len(variables))]
    for array, item in zip(update_arrays, variables):
        if (list(array.shape) != item["shape"] or str(array.dtype) != item["dtype"]
                or array.dtype.kind != "f" or not np.isfinite(array).all()):
            raise ContractError(f"validated local update tensor is incompatible: {item['name']}")
    update_metrics = update_manifest["metrics"]
    response_metrics = {
        "site_id": trusted_site_id, "strategy": objective, "client_objective_method": objective,
        "experiment_id": experiment_id, "server_round": round_id,
        "fedprox_loss_active": objective == "fedprox", "fedprox_mu": mu,
        "assignment_id": fit_config.get("assignment_id"), "seed": int(fit_config.get("seed", -1)),
        "aggregation_method": fit_config.get("aggregation_method"),
        "training_sample_count": int(update_manifest["training_sample_count"]),
        "round_start_checkpoint_id": model_id,
        "federated_schema_hash": schema_hash,
        "variable_names_json": json.dumps(expected_names, separators=(",", ":")),
        "eligible_examples": int(update_manifest["eligible_examples"]),
        "local_epochs": int(update_metrics["local_epochs"]), "local_steps": int(update_metrics["local_steps"]),
        "local_epochs_completed": float(update_metrics["local_epochs_completed"]),
        "optimizer": update_metrics["optimizer"], "momentum": float(update_metrics["momentum"]),
        "use_ema": bool(update_metrics["use_ema"]), "ema_momentum": float(update_metrics["ema_momentum"]),
        "freeze_through": str(update_metrics["freeze_through"]),
        "trainable_layer_count": int(update_metrics["trainable_layer_count"]),
        "trainable_layer_names_json": json.dumps(update_metrics["trainable_layer_names"], separators=(",", ":")),
        "trainable_variable_count": int(update_metrics["trainable_variable_count"]),
        "trainable_variable_names_json": json.dumps(update_metrics["trainable_variable_names"], separators=(",", ":")),
        "learning_rate": float(update_metrics["learning_rate"]), "batch_size": int(update_metrics["batch_size"]),
        "training_metric_status": str(update_metrics.get("training_metric_status", "observed_during_training")),
        "proximal_penalty_status": str(update_metrics.get("proximal_penalty_status", "not_applicable")),
        "validation_loss": float(update_metrics["validation_loss"]),
        "update_norm": float(update_metrics["update_norm"]),
    }
    if update_metrics.get("train_loss") is not None:
        response_metrics["train_loss"] = float(update_metrics["train_loss"])
    if objective == "fedprox":
        if update_metrics.get("proximal_penalty_last_step") is not None:
            response_metrics["proximal_penalty_last_step"] = float(update_metrics["proximal_penalty_last_step"])
    attempt_request = json.loads((attempt_root / "request.json").read_text(encoding="utf-8"))
    terminal_status = {
        "status": "completed", "experiment_id": experiment_id, "site_id": trusted_site_id,
        "round_id": round_id, "attempt_id": attempt_id,
        "started_at": attempt_request.get("created_at"),
        "finished_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z"),
        "config_hash": expected_hash, "input_hashes": attempt_request.get("input_hashes", {}),
        "workflow_id": request.run_id, "slurm_job_id": None, "exit_status": 0,
        "round_start_checkpoint_id": model_id,
        "checkpoint_id": update_manifest.get("checkpoint_id"),
        "checkpoint_sha256": update_manifest.get("payload_sha256"),
        "eligible_examples": int(update_manifest["eligible_examples"]), "mu": mu,
        "local_epochs": int(update_metrics["local_epochs"]), "local_steps": int(update_metrics["local_steps"]),
        "optimizer": update_metrics["optimizer"], "learning_rate": float(update_metrics["learning_rate"]),
        "train_metrics": {
            "loss": (float(update_metrics["train_loss"]) if update_metrics.get("train_loss") is not None else None),
            "status": response_metrics["training_metric_status"],
        },
        "validation_metrics": {"loss": float(update_metrics["validation_loss"])},
        "update_norm": float(update_metrics["update_norm"]),
    }
    status_path = attempt_root / "status.json"
    prior_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    if prior_status.get("status") == "completed":
        # Replaying a previously completed attempt after a server recovery must
        # return its durable update without rewriting its immutable terminal record.
        immutable_fields = tuple(key for key in terminal_status if key != "finished_at")
        mismatched = [key for key in immutable_fields
                      if prior_status.get(key) != terminal_status[key]]
        if mismatched:
            raise ContractError(
                "completed attempt status differs from its durable update: "
                + ", ".join(mismatched)
            )
    else:
        write_terminal_status(attempt_root, terminal_status)
    return update_arrays, response_metrics["eligible_examples"], response_metrics
