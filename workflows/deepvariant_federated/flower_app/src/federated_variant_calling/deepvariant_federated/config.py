"""Strict loader for the DeepVariant federation YAML contract."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
from typing import Any

import yaml

from .proximal import validate_mu
from ..schemas import ContractError, SILO_IDS, validate_client_id


EXPECTED_KEYS = {
    "experiment": {"id", "seed"},
    "federation": {"sites", "rounds", "min_clients", "strategy", "aggregation", "mu", "quorum_policy"},
    "execution": {"profile", "orchestrator_timeout_seconds", "job_timeout_seconds"},
    "training": {"local_epochs", "batch_size", "learning_rate", "optimizer", "momentum", "use_ema", "ema_momentum", "freeze_through", "fedprox_hook_status"},
    "runtime": {"make_examples_image", "training_image", "calling_image"},
    "data": {"manifest_version", "reference_build", "capture_kit"},
    "cohort": {
        "source", "roster_size", "role_counts", "hg001_policy", "supported_contigs",
        "sex_chromosome_policy", "validation_policy", "family_audit_policy",
    },
    "checkpoint": {"schema_version", "gate_status", "initialization_role"},
    "evaluation": {"validation_manifest", "test_manifest", "eval_every_round", "happy_version", "engine"},
    "storage": {"experiment_root", "scratch_root"},
}

COHORT_DESIGNS = {
    (70, (30, 20, 20)): ("1kgp_wes_matched_wgs_30_20_20_v1", "wes_deepvariant_fedprox_v1"),
    (35, (25, 5, 5)): ("1kgp_wes_matched_wgs_stage35_v1", "wes_deepvariant_fedprox_stage35_v1"),
    (257, (150, 50, 57)): ("1kgp_wes_matched_wgs_small150_v1", "wes_deepvariant_fedprox_small150_v1"),
    (1100, (1000, 50, 50)): ("1kgp_wes_matched_wgs_run1050_v1", "wes_deepvariant_run1050_v1"),
}

RUN1050_FEDERATION_KEYS = {
    "sites", "rounds", "min_clients", "strategy", "aggregation", "mu", "quorum_policy",
    "client_objective_method", "aggregation_method", "aggregation_weight_source",
    "assignment_id", "expected_training_sample_counts",
}
RUN1050_EVALUATION_KEYS = {"validation_manifest", "eval_every_round", "happy_version", "engine"}


def validate_federated_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict) or set(config) != set(EXPECTED_KEYS):
        raise ContractError(f"top-level config keys must be exactly {sorted(EXPECTED_KEYS)}")
    for section, expected in EXPECTED_KEYS.items():
        value = config[section]
        if not isinstance(value, dict):
            raise ContractError(f"config section {section} must be a mapping")
        allowed = {frozenset(expected)}
        if section == "training":
            allowed.add(frozenset(expected | {"tune_every_steps"}))
        if section == "federation":
            allowed.add(frozenset(RUN1050_FEDERATION_KEYS))
        if section == "evaluation":
            allowed.add(frozenset(RUN1050_EVALUATION_KEYS))
        if frozenset(value) not in allowed:
            raise ContractError(f"{section} keys must be exactly {sorted(expected)}")

    exp, fed, execution, training = (config[name] for name in ("experiment", "federation", "execution", "training"))
    if not isinstance(exp["id"], str) or not exp["id"].strip():
        raise ContractError("experiment.id must be a non-empty string")
    if not isinstance(exp["seed"], int) or isinstance(exp["seed"], bool):
        raise ContractError("experiment.seed must be an integer")
    sites = fed["sites"]
    if not isinstance(sites, list) or not sites or len(sites) != len(set(sites)):
        raise ContractError("federation.sites must be a non-empty unique list")
    for site in sites:
        validate_client_id(site, "federation.sites entry")
    for key in ("rounds", "min_clients"):
        if not isinstance(fed[key], int) or isinstance(fed[key], bool) or fed[key] < 1:
            raise ContractError(f"federation.{key} must be a positive integer")
    if fed["min_clients"] > len(sites):
        raise ContractError("federation.min_clients cannot exceed configured site count")
    if fed.get("client_objective_method") is None:
        if fed["strategy"] != "fedprox" or fed["aggregation"] != "weighted_mean":
            raise ContractError("legacy strategy must be fedprox with weighted_mean aggregation")
        if any(site not in SILO_IDS for site in sites):
            raise ContractError(f"legacy federation sites must be drawn from {list(SILO_IDS)}")
        validate_mu(fed["mu"])
    else:
        if fed.get("client_objective_method") not in {"fedavg", "fedprox"}:
            raise ContractError("client_objective_method must be fedavg or fedprox")
        if fed["strategy"] != fed["client_objective_method"]:
            raise ContractError("strategy and client_objective_method must agree")
        if (fed.get("aggregation") != "person_count_weighted_fedavg"
                or fed.get("aggregation_method") != "person_count_weighted_fedavg"
                or fed.get("aggregation_weight_source") != "training_sample_count"):
            raise ContractError("run1050 must use person-count-weighted FedAvg aggregation")
        if fed.get("assignment_id") not in {"balanced_mixed", "imbalanced_mixed"}:
            raise ContractError("run1050 assignment_id must be balanced_mixed or imbalanced_mixed")
        if sites != ["S1", "S2", "S3", "S4", "S5"]:
            raise ContractError("run1050 requires configured client IDs S1 through S5 in order")
        expected_counts = fed.get("expected_training_sample_counts")
        balanced = {site: 200 for site in sites}
        imbalanced = dict(zip(sites, (100, 100, 200, 300, 300)))
        selected_counts = balanced if fed["assignment_id"] == "balanced_mixed" else imbalanced
        if expected_counts != selected_counts:
            raise ContractError("per-client training sample counts differ from the frozen run1050 assignment design")
        if sum(expected_counts.values()) != 1000:
            raise ContractError("run1050 expected training sample counts must sum to 1,000")
        if fed["client_objective_method"] == "fedprox":
            validate_mu(fed["mu"])
        elif fed["mu"] is not None:
            raise ContractError("FedAvg configuration must not set a FedProx mu")
    if fed["quorum_policy"] not in {"fail_round", "minimum_quorum"}:
        raise ContractError("federation.quorum_policy must be fail_round or minimum_quorum")
    if fed.get("client_objective_method") != "fedavg":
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
    if "tune_every_steps" in training:
        if (not isinstance(training["tune_every_steps"], int)
                or isinstance(training["tune_every_steps"], bool)
                or training["tune_every_steps"] < 1):
            raise ContractError("training.tune_every_steps must be a positive integer")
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
    if training["freeze_through"] not in {"none", "mixed8", "mixed10"}:
        raise ContractError("training.freeze_through must be one of none, mixed8, or mixed10")
    hook_statuses = {"blocked", "implemented", "validated"}
    if fed.get("client_objective_method") == "fedavg":
        hook_statuses.add("not_required")
    if training["fedprox_hook_status"] not in hook_statuses:
        raise ContractError("training.fedprox_hook_status is invalid for the selected objective")
    if ("client_objective_method" in fed
            and training["fedprox_hook_status"] == "not_required"):
        raise ContractError("RUN1050 uses the shared federated trainer/recovery hook for both objectives")
    if (fed.get("client_objective_method") == "fedprox"
            and training["fedprox_hook_status"] == "validated"
            and config["checkpoint"]["gate_status"] != "validated"):
        raise ContractError("FedProx hook cannot be validated before the checkpoint gate")

    data = config["data"]
    if any(not isinstance(data[key], str) or not data[key].strip() for key in data):
        raise ContractError("data fields must be non-empty strings")
    cohort = config["cohort"]
    if cohort["source"] != "1kgp_wes_matched_wgs":
        raise ContractError("cohort.source must be 1kgp_wes_matched_wgs")

    role_counts = cohort["role_counts"]
    roles = ("train", "validation", "server_eval_test")
    if (not isinstance(role_counts, dict) or set(role_counts) != set(roles)
            or any(not isinstance(role_counts[role], int) or isinstance(role_counts[role], bool)
                   or role_counts[role] < 1 for role in roles)):
        raise ContractError("cohort.role_counts must contain positive integer train, validation, and server_eval_test counts")
    design = (cohort["roster_size"], tuple(role_counts[role] for role in roles))
    if design not in COHORT_DESIGNS:
        raise ContractError("unsupported cohort design; expected 70-person, stage-35, small-150, or run1050 protocol")
    expected_manifest, expected_experiment_id = COHORT_DESIGNS[design]
    if config["data"]["manifest_version"] != expected_manifest:
        raise ContractError("data.manifest_version does not match the selected cohort design")
    if exp["id"] != expected_experiment_id:
        raise ContractError("experiment.id does not match the selected cohort design")
    if sum(role_counts.values()) != cohort["roster_size"]:
        raise ContractError("cohort role counts must equal the frozen roster size")
    family_audit_policy = cohort["family_audit_policy"]
    if design in {(35, (25, 5, 5)), (257, (150, 50, 57)), (1100, (1000, 50, 50))}:
        if family_audit_policy not in {"required", "waived_unverified"}:
            raise ContractError("pilot cohort.family_audit_policy must be required or waived_unverified")
    elif family_audit_policy != "required":
        raise ContractError("family audit may only be waived for pilot protocols")
    required_hg001_policy = (
        "not_verified_family_audit_waived"
        if design in {(35, (25, 5, 5)), (257, (150, 50, 57)), (1100, (1000, 50, 50))}
        and family_audit_policy == "waived_unverified"
        else "reserve_relatedness_component_in_test_or_exclude_before_roster_freeze"
    )
    if cohort["hg001_policy"] != required_hg001_policy:
        raise ContractError(f"cohort.hg001_policy must be {required_hg001_policy!r} for the selected family-audit policy")
    if cohort["sex_chromosome_policy"] != "exclude_unless_sample_specific_support_is_validated":
        raise ContractError("unsupported sex chromosome policy")
    if cohort["validation_policy"] not in {
        "fixed_final_checkpoint_monitoring_only", "global_checkpoint_pooled_sufficient_statistics"
    }:
        raise ContractError("unsupported validation policy")
    contigs = cohort["supported_contigs"]
    expected_autosomes = [f"chr{value}" for value in range(1, 23)]
    if (not isinstance(contigs, list) or contigs != expected_autosomes):
        raise ContractError("cohort.supported_contigs must explicitly list chr1 through chr22 in order")
    checkpoint = config["checkpoint"]
    if checkpoint["gate_status"] not in {"blocked", "validated"}:
        raise ContractError("checkpoint.gate_status must be blocked or validated")
    if checkpoint["initialization_role"] != "official_deepvariant_1.10.0_wes":
        raise ContractError("checkpoint initialization must be official_deepvariant_1.10.0_wes")
    if not isinstance(checkpoint["schema_version"], str) or not checkpoint["schema_version"].strip():
        raise ContractError("checkpoint.schema_version must be a non-empty string")
    if checkpoint["gate_status"] == "validated" and checkpoint["schema_version"].startswith("draft"):
        raise ContractError("a validated checkpoint gate requires a non-draft schema version")
    if design == (257, (150, 50, 57)):
        if sites != ["AFR", "AMR"] or fed["rounds"] != 1 or fed["min_clients"] != 2:
            raise ContractError("small-150 protocol requires AFR and AMR clients with one complete round")
        if training.get("tune_every_steps") != 500:
            raise ContractError("small-150 protocol requires centralized WES tune_every_steps=500")
    if design == (1100, (1000, 50, 50)):
        if "client_objective_method" not in fed:
            raise ContractError("run1050 requires explicit objective and person-count aggregation fields")
        if fed["rounds"] != 5 or fed["min_clients"] != 5 or training["local_epochs"] != 1:
            raise ContractError("run1050 requires five clients, five rounds, and one local epoch per round")
        if sites != ["S1", "S2", "S3", "S4", "S5"]:
            raise ContractError("run1050 site names must be S1 through S5")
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
    evaluation_paths = ("validation_manifest",) + (("test_manifest",) if "test_manifest" in evaluation else ())
    for section, keys in (("evaluation", evaluation_paths),
                          ("storage", ("experiment_root", "scratch_root"))):
        if any(not isinstance(config[section][key], str) or not config[section][key].strip() for key in keys):
            raise ContractError(f"{section} paths must be non-empty strings")
    if "test_manifest" in config["evaluation"] and (
            config["evaluation"]["validation_manifest"] == config["evaluation"]["test_manifest"]):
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
