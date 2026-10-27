"""Strict loader for the DeepVariant federation YAML contract."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
from typing import Any

import yaml

from .proximal import validate_mu
from ..schemas import ContractError, SILO_IDS


EXPECTED_KEYS = {
    "experiment": {"id", "seed"},
    "federation": {"sites", "rounds", "min_clients", "strategy", "aggregation", "mu", "quorum_policy"},
    "execution": {"profile", "orchestrator_timeout_seconds", "job_timeout_seconds"},
    "training": {"local_epochs", "batch_size", "learning_rate", "optimizer", "momentum", "use_ema", "ema_momentum", "fedprox_hook_status"},
    "runtime": {"make_examples_image", "training_image", "calling_image"},
    "data": {"manifest_version", "reference_build", "capture_kit"},
    "cohort": {
        "source", "development_fraction", "test_fraction", "central_fraction", "federated_fraction", "central_roles",
        "client_roles", "cross_population_mix_fraction", "chromosomes",
    },
    "checkpoint": {"schema_version", "gate_status"},
    "evaluation": {"validation_manifest", "test_manifest", "eval_every_round", "happy_version", "engine"},
    "storage": {"experiment_root", "scratch_root"},
}


def validate_federated_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or set(config) != set(EXPECTED_KEYS):
        raise ContractError(f"top-level config keys must be exactly {sorted(EXPECTED_KEYS)}")
    for section, expected in EXPECTED_KEYS.items():
        value = config[section]
        if not isinstance(value, dict):
            raise ContractError(f"config section {section} must be a mapping")
        if set(value) != expected:
            raise ContractError(f"{section} keys must be exactly {sorted(expected)}")

    exp, fed, execution, training = (config[name] for name in ("experiment", "federation", "execution", "training"))
    if not isinstance(exp["id"], str) or not exp["id"].strip():
        raise ContractError("experiment.id must be a non-empty string")
    if not isinstance(exp["seed"], int) or isinstance(exp["seed"], bool):
        raise ContractError("experiment.seed must be an integer")
    sites = fed["sites"]
    if not isinstance(sites, list) or not sites or len(sites) != len(set(sites)):
        raise ContractError("federation.sites must be a non-empty unique list")
    if any(site not in SILO_IDS for site in sites):
        raise ContractError(f"federation.sites must be drawn from {list(SILO_IDS)}")
    for key in ("rounds", "min_clients"):
        if not isinstance(fed[key], int) or isinstance(fed[key], bool) or fed[key] < 1:
            raise ContractError(f"federation.{key} must be a positive integer")
    if fed["min_clients"] > len(sites):
        raise ContractError("federation.min_clients cannot exceed configured site count")
    if fed["strategy"] != "fedprox" or fed["aggregation"] != "weighted_mean":
        raise ContractError("strategy must be fedprox with weighted_mean aggregation")
    if fed["quorum_policy"] not in {"fail_round", "minimum_quorum"}:
        raise ContractError("federation.quorum_policy must be fail_round or minimum_quorum")
    validate_mu(fed["mu"])

    profile = execution["profile"]
    if profile not in {"testing", "production"}:
        raise ContractError("execution.profile must be testing or production")
    for key in ("orchestrator_timeout_seconds", "job_timeout_seconds"):
        timeout = execution[key]
        if timeout is not None and (not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0):
            raise ContractError(f"execution.{key} must be a positive integer or null")
        if profile == "testing" and timeout is not None:
            raise ContractError(f"execution.{key} must be null in testing profile")
        if profile == "production" and timeout is None:
            raise ContractError(f"execution.{key} must be finite in production profile")

    for key in ("local_epochs", "batch_size"):
        if not isinstance(training[key], int) or isinstance(training[key], bool) or training[key] < 1:
            raise ContractError(f"training.{key} must be a positive integer")
    if isinstance(training["learning_rate"], bool):
        raise ContractError("training.learning_rate must be finite and positive")
    try:
        learning_rate = float(training["learning_rate"])
    except (TypeError, ValueError) as exc:
        raise ContractError("training.learning_rate must be finite and positive") from exc
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ContractError("training.learning_rate must be finite and positive")
    if training["optimizer"] not in {"adam", "sgd", "rmsprop"}:
        raise ContractError("training.optimizer is unsupported")
    for key in ("momentum", "ema_momentum"):
        value = training[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or not 0 <= float(value) < 1):
            raise ContractError(f"training.{key} must be finite and in [0, 1)")
    if not isinstance(training["use_ema"], bool):
        raise ContractError("training.use_ema must be boolean")
    if training["fedprox_hook_status"] not in {"blocked", "implemented", "validated"}:
        raise ContractError("training.fedprox_hook_status must be blocked, implemented, or validated")
    if training["fedprox_hook_status"] == "validated" and config["checkpoint"]["gate_status"] != "validated":
        raise ContractError("FedProx hook cannot be validated before the checkpoint gate")

    data = config["data"]
    if any(not isinstance(data[key], str) or not data[key].strip() for key in data):
        raise ContractError("data fields must be non-empty strings")
    cohort = config["cohort"]
    if cohort["source"] != "1kgp_wes_matched_wgs":
        raise ContractError("cohort.source must be 1kgp_wes_matched_wgs")

    def fraction(value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ContractError(f"{label} must be a number in [0, 1]")
        result = float(value)
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ContractError(f"{label} must be a number in [0, 1]")
        return result

    development_fraction = fraction(cohort["development_fraction"], "cohort.development_fraction")
    test_fraction = fraction(cohort["test_fraction"], "cohort.test_fraction")
    if not math.isclose(development_fraction + test_fraction, 1.0, abs_tol=1e-9):
        raise ContractError("cohort development_fraction and test_fraction must sum to 1")
    central_fraction = fraction(cohort["central_fraction"], "cohort.central_fraction")
    federated_fraction = fraction(cohort["federated_fraction"], "cohort.federated_fraction")
    if not math.isclose(central_fraction + federated_fraction, 1.0, abs_tol=1e-9):
        raise ContractError("cohort central_fraction and federated_fraction must sum to 1")
    for section in ("central_roles", "client_roles"):
        roles = cohort[section]
        expected_roles = {"train", "validation"}
        if not isinstance(roles, dict) or set(roles) != expected_roles:
            raise ContractError(f"cohort.{section} keys must be exactly {sorted(expected_roles)}")
        values = [fraction(roles[key], f"cohort.{section}.{key}") for key in expected_roles]
        if not math.isclose(sum(values), 1.0, abs_tol=1e-9) or any(value == 0 for value in values):
            raise ContractError(f"cohort.{section} fractions must be positive and sum to 1")
    fraction(cohort["cross_population_mix_fraction"], "cohort.cross_population_mix_fraction")
    if not isinstance(cohort["chromosomes"], list) or cohort["chromosomes"] != list(range(1, 20)):
        raise ContractError("cohort.chromosomes must be the ordered autosome list 1 through 19")
    checkpoint = config["checkpoint"]
    if checkpoint["gate_status"] not in {"blocked", "validated"}:
        raise ContractError("checkpoint.gate_status must be blocked or validated")
    if not isinstance(checkpoint["schema_version"], str) or not checkpoint["schema_version"].strip():
        raise ContractError("checkpoint.schema_version must be a non-empty string")
    if checkpoint["gate_status"] == "validated" and checkpoint["schema_version"].startswith("draft"):
        raise ContractError("a validated checkpoint gate requires a non-draft schema version")
    runtime = config["runtime"]
    expected_images = {
        "make_examples_image": "nvcr.io/nvidia/clara/deepvariant_train:4.3.2-1",
        "training_image": "google/deepvariant:1.10.0-gpu",
        "calling_image": "nvcr.io/nvidia/clara/clara-parabricks:4.7.1-1",
    }
    if runtime != expected_images:
        raise ContractError("runtime image pins must match the centrally configured DeepVariant/Parabricks versions")
    evaluation = config["evaluation"]
    if not isinstance(evaluation["eval_every_round"], bool):
        raise ContractError("evaluation.eval_every_round must be boolean")
    if evaluation["happy_version"] != "0.3.14" or evaluation["engine"] != "vcfeval":
        raise ContractError("evaluation must pin hap.py 0.3.14 and the vcfeval engine")
    for section, keys in (("evaluation", ("validation_manifest", "test_manifest")),
                          ("storage", ("experiment_root", "scratch_root"))):
        if any(not isinstance(config[section][key], str) or not config[section][key].strip() for key in keys):
            raise ContractError(f"{section} paths must be non-empty strings")
    if config["evaluation"]["validation_manifest"] == config["evaluation"]["test_manifest"]:
        raise ContractError("server validation and locked test manifests must be different files")
    return config


def load_federated_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return validate_federated_config(yaml.safe_load(handle))


def canonical_config_hash(config: dict[str, Any]) -> str:
    """Hash experiment settings, excluding evidence-driven gate state.

    Promoting checkpoint/FedProx validation must not change the experiment
    identity. All algorithm, data, and execution settings remain hash-bound.
    """
    material = json.loads(json.dumps(config))
    material.get("checkpoint", {}).pop("gate_status", None)
    material.get("training", {}).pop("fedprox_hook_status", None)
    payload = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def flower_round_timeout_seconds(config: dict[str, Any]) -> int | None:
    """Return Flower's round timeout from validated profile settings."""
    return validate_federated_config(config)["execution"]["orchestrator_timeout_seconds"]


def workflow_job_timeout_seconds(config: dict[str, Any]) -> int | None:
    """Return the site controller's SLURM/Nextflow terminal wait deadline."""
    return validate_federated_config(config)["execution"]["job_timeout_seconds"]
