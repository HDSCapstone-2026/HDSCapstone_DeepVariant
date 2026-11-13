"""Configured runtime dispatch for silo-local DeepVariant Flower rounds."""

from __future__ import annotations

import json
import os
from pathlib import Path
import csv
import re
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np

from .adapters.deepvariant_federated import (
    DeepVariantFederatedAdapter,
    DeepVariantLocalUpdate,
    DeepVariantRoundData,
    DeepVariantRoundRuntime,
)
from .deepvariant_checkpoint import (
    load_tensor_policy,
    ordered_tensor_names,
    read_parameter_bundle,
    write_parameter_bundle,
)
from .monitoring.events import utc_now
from .nextflow_cache import persistent_nextflow_work_dir
from .runners.nextflow import NextflowRunner
from .schemas import ContractError, WorkflowRequest


_deepvariant_session_factory: Callable[..., tuple[DeepVariantFederatedAdapter, Any, Mapping[str, Any]]] | None = None


class ConfiguredNextflowDeepVariantRuntime(DeepVariantRoundRuntime):
    """Run the separate federated Nextflow workflow and validate its artifacts."""

    def __init__(self, config: Mapping[str, Any], site: Mapping[str, Any]):
        self.config = dict(config)
        self.site = dict(site)
        self.runner = NextflowRunner(
            executable=str(self.config.get("nextflow_executable", "nextflow")),
            controller_root=self.site.get("controller_root"),
        )

    def run_round(self, data, parameters, tensor_names, config) -> DeepVariantLocalUpdate:
        policy_path = Path(self.config["tensor_policy"]).expanduser().resolve()
        policy = load_tensor_policy(policy_path)
        if list(tensor_names) != ordered_tensor_names(policy):
            raise ContractError("configured Flower tensor order differs from checkpoint policy")
        with Path(data.train_manifest).open(newline="", encoding="utf-8") as handle:
            manifest_rows = list(csv.DictReader(handle))
        if not manifest_rows:
            raise ContractError("silo training manifest is empty")
        manifest_silos = {row.get("silo_id", row.get("silo", "")) for row in manifest_rows}
        manifest_splits = {row.get("split", "") for row in manifest_rows}
        if manifest_silos != {data.silo_id}:
            raise ContractError("client manifest contains rows outside its configured silo")
        if not {"train", "validation"}.issubset(manifest_splits):
            raise ContractError("silo manifest must contain both train and validation rows")
        if manifest_splits - {"train", "validation", "tune"}:
            raise ContractError("training manifest contains a test or unsupported split")
        output_root = Path(data.output_root).expanduser().resolve()
        attempt_root = output_root / "sites" / data.silo_id / "rounds" / str(data.round_id) / data.attempt_id
        reuse_attempts = self.config.get("reuse_completed_update_attempts", {})
        if not isinstance(reuse_attempts, Mapping):
            raise ContractError("reuse_completed_update_attempts must map silo IDs to attempt IDs")
        configured_reuse_attempt = reuse_attempts.get(data.silo_id)
        if configured_reuse_attempt is not None:
            if str(configured_reuse_attempt) != data.attempt_id:
                raise ContractError("configured completed-update attempt differs from the requested attempt")
            return self._load_completed_update(
                data=data,
                attempt_root=attempt_root,
                parameters=parameters,
                tensor_names=tensor_names,
                policy=policy,
            )
        if attempt_root.exists() and any(attempt_root.iterdir()):
            raise ContractError(f"round attempt output already exists: {attempt_root}")
        attempt_root.mkdir(parents=True, exist_ok=True)
        parent_bundle = attempt_root / "input_global_bundle"
        write_parameter_bundle(
            parent_bundle,
            tensor_names,
            parameters,
            metadata={
                **{key: value for key, value in policy.items() if key != "shared_tensors"},
                "checkpoint_id": data.parent_checkpoint_id,
                "round_id": data.round_id - 1,
                "status": "committed_parent",
            },
        )

        request_config = {**self.config, **dict(config)}
        nf_params: dict[str, Any] = {
            "training_samples": data.train_manifest,
            "training_only": True,
            "checkpoint_index": request_config["checkpoint_index"],
            "checkpoint_data": request_config["checkpoint_data"],
            "global_parameter_bundle": str(parent_bundle),
            "tensor_policy": str(policy_path),
            "checkpoint_codec_script": request_config["checkpoint_codec_script"],
            "round_id": data.round_id,
            "attempt_id": data.attempt_id,
            "parent_checkpoint_id": data.parent_checkpoint_id,
            "output_root": str(output_root),
            "scratch": str(output_root),
            "ref_path": data.reference_path,
            "ref_fai_path": request_config["ref_fai_path"],
            "training_confident_bed": request_config["training_confident_bed"],
            "giab_truth_dir": request_config["giab_truth_dir"],
            "cram_base": request_config["cram_base"],
            "giab_cram_base": request_config["giab_cram_base"],
            "training_label_policy": request_config.get(
                "training_label_policy",
                request_config.get("training", {}).get("label_policy", "cohort_vcf_pseudolabel"),
            ),
            "learning_rate": request_config.get("training", {}).get("learning_rate", 0.0001),
            "batch_size": request_config.get("training", {}).get("batch_size", 1024),
            "tensor_policy_sha256": request_config.get("tensor_policy_sha256", "configured"),
        }
        nf_config = dict(request_config.get("nextflow_params", {}))
        nf_config_path = request_config.get("nextflow_config", "")
        if nf_config_path:
            nf_config["_config_file"] = nf_config_path
        cache_version = str(request_config.get("preparation_cache_version", "v1"))
        work_dir = persistent_nextflow_work_dir(
            output_root,
            data.silo_id,
            cache_version=cache_version,
        )
        stdout_path = attempt_root / "nextflow.stdout.log"
        stderr_path = attempt_root / "nextflow.stderr.log"
        expected_bundle = attempt_root / "update_bundle"
        expected_result = attempt_root / "result.json"
        request = WorkflowRequest(
            run_id=f"{data.silo_id}_r{data.round_id}_{data.attempt_id}",
            pipeline="deepvariant",
            silo_id=data.silo_id,
            round_id=data.round_id,
            manifest_path=data.train_manifest,
            reference_path=data.reference_path,
            output_root=str(output_root),
            initial_checkpoint_path=request_config["checkpoint_index"],
            params={
                "attempt_id": data.attempt_id,
                "resume": True,
                "reuse_workdir_cache": True,
                "preparation_cache_version": cache_version,
            },
            input_root=request_config.get("input_root"),
            output_allowlist_root=str(output_root),
            profile=str(request_config.get("profile", "slurm")),
            dry_run=False,
            timeout_seconds=int(request_config.get("timeout_seconds", 86400)),
        )
        params = {**nf_params, **nf_config}
        command = self.runner.build_command(
            request,
            str(request_config["entrypoint"]),
            params,
            work_dir=work_dir,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
        published = output_root / "sites" / data.silo_id / "rounds" / str(data.round_id) / data.attempt_id
        expected_bundle = published / "update_bundle"
        expected_result = published / "result.json"
        expected_status = published / "status.json"
        expected_metrics = published / "metrics.json"
        result = self.runner.run(
            request,
            command,
            expected_outputs=(
                expected_bundle / "manifest.json",
                expected_bundle / "parameters.npz",
                expected_result,
                expected_status,
                expected_metrics,
            ),
        )
        if result.status != "completed":
            raise ContractError(f"DeepVariant Nextflow round {result.status}: {result.error}")
        metadata = json.loads(expected_result.read_text(encoding="utf-8"))
        status = json.loads(expected_status.read_text(encoding="utf-8"))
        metrics_record = json.loads(expected_metrics.read_text(encoding="utf-8"))
        expected = {
            "silo_id": data.silo_id,
            "round_id": data.round_id,
            "attempt_id": data.attempt_id,
            "parent_checkpoint_id": data.parent_checkpoint_id,
            "status": "completed",
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ContractError(f"workflow result {key} mismatch: expected {value!r}")
            if status.get(key) != value:
                raise ContractError(f"workflow status {key} mismatch: expected {value!r}")
        if int(metrics_record.get("num_train_examples", 0)) != int(metadata["num_train_examples"]):
            raise ContractError("metrics and result disagree on actual training-example count")
        arrays, bundle_manifest = read_parameter_bundle(
            expected_bundle,
            expected_tensor_names=tensor_names,
            expected_architecture_hash=policy["architecture_hash"],
        )
        if bundle_manifest.get("parent_checkpoint_id") != data.parent_checkpoint_id:
            raise ContractError("local update bundle was produced from a different parent checkpoint")
        metrics = {
            str(key): float(value)
            for key, value in metadata.get("metrics", {}).items()
            if key in {"train_loss", "validation_loss", "accuracy", "precision", "recall", "f1"}
        }
        return DeepVariantLocalUpdate(
            parameters=arrays,
            tensor_names=tensor_names,
            num_examples=int(metadata["num_train_examples"]),
            metrics=metrics,
            result_path=str(expected_result),
            checkpoint_bundle=str(expected_bundle),
            parent_checkpoint_id=data.parent_checkpoint_id,
            round_id=data.round_id,
            silo_id=data.silo_id,
        )

    def _load_completed_update(
        self,
        *,
        data,
        attempt_root: Path,
        parameters: Sequence[Any],
        tensor_names: Sequence[str],
        policy: Mapping[str, Any],
    ) -> DeepVariantLocalUpdate:
        """Replay an explicitly selected, validated local update without retraining."""
        required = (
            attempt_root / "input_global_bundle" / "manifest.json",
            attempt_root / "input_global_bundle" / "parameters.npz",
            attempt_root / "result.json",
            attempt_root / "status.json",
            attempt_root / "metrics.json",
            attempt_root / "update_bundle" / "manifest.json",
            attempt_root / "update_bundle" / "parameters.npz",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise ContractError(
                "configured completed update is incomplete; missing: " + ", ".join(missing)
            )

        try:
            result = json.loads((attempt_root / "result.json").read_text(encoding="utf-8"))
            status = json.loads((attempt_root / "status.json").read_text(encoding="utf-8"))
            metrics_record = json.loads((attempt_root / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractError(f"configured completed update has invalid JSON: {exc}") from exc
        if not all(isinstance(record, Mapping) for record in (result, status, metrics_record)):
            raise ContractError("configured completed update JSON records must be mappings")

        expected = {
            "silo_id": data.silo_id,
            "round_id": data.round_id,
            "attempt_id": data.attempt_id,
            "parent_checkpoint_id": data.parent_checkpoint_id,
            "status": "completed",
        }
        for label, record in (("result", result), ("status", status)):
            for key, value in expected.items():
                if record.get(key) != value:
                    raise ContractError(
                        f"reused {label} {key} mismatch: expected {value!r}, got {record.get(key)!r}"
                    )
        if metrics_record.get("silo_id") != data.silo_id or int(metrics_record.get("round_id", -1)) != data.round_id:
            raise ContractError("reused metrics identity does not match the requested silo and round")
        num_examples = int(result.get("num_train_examples", 0))
        if num_examples <= 0 or int(metrics_record.get("num_train_examples", 0)) != num_examples:
            raise ContractError("reused update has an invalid or inconsistent training-example count")

        parent_arrays, parent_manifest = read_parameter_bundle(
            attempt_root / "input_global_bundle",
            expected_tensor_names=tensor_names,
            expected_architecture_hash=policy["architecture_hash"],
        )
        if parent_manifest.get("checkpoint_id") != data.parent_checkpoint_id:
            raise ContractError("reused update was initialized from a different parent checkpoint")
        if len(parent_arrays) != len(parameters) or any(
            left.dtype != np.asarray(right).dtype or not np.array_equal(left, right)
            for left, right in zip(parent_arrays, parameters)
        ):
            raise ContractError("reused update parent tensors differ from the current Flower parameters")

        bundle_dir = attempt_root / "update_bundle"
        arrays, bundle_manifest = read_parameter_bundle(
            bundle_dir,
            expected_tensor_names=tensor_names,
            expected_architecture_hash=policy["architecture_hash"],
        )
        for key, value in expected.items():
            if bundle_manifest.get(key) != value:
                raise ContractError(f"reused update bundle {key} does not match the requested round")
        if int(bundle_manifest.get("num_train_examples", 0)) != num_examples:
            raise ContractError("reused update bundle has a different training-example count")
        if result.get("bundle_schema_hash") != bundle_manifest.get("schema_hash"):
            raise ContractError("reused update result schema hash does not match its bundle")
        if result.get("bundle_sha256") != bundle_manifest.get("parameters_sha256"):
            raise ContractError("reused update result checksum does not match its bundle")
        metrics = {
            str(key): float(value)
            for key, value in result.get("metrics", {}).items()
            if key in {"train_loss", "validation_loss", "accuracy", "precision", "recall", "f1"}
        }
        return DeepVariantLocalUpdate(
            parameters=arrays,
            tensor_names=tensor_names,
            num_examples=num_examples,
            metrics=metrics,
            result_path=str(attempt_root / "result.json"),
            checkpoint_bundle=str(bundle_dir),
            parent_checkpoint_id=data.parent_checkpoint_id,
            round_id=data.round_id,
            silo_id=data.silo_id,
        )


def _load_config() -> dict[str, Any]:
    config_path = os.environ.get("DEEPVARIANT_FEDERATED_CONFIG")
    if not config_path:
        raise ContractError("DEEPVARIANT_FEDERATED_CONFIG must point to the Cannon client YAML")
    try:
        import yaml
    except ImportError as exc:
        raise ContractError("PyYAML is required to load the DeepVariant client config") from exc
    path = Path(config_path).expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(config, dict):
        raise ContractError("DeepVariant client config must be a YAML mapping")
    config["_config_path"] = str(path)
    return config


def configured_deepvariant_session_factory(*, site_id, round_id, node_config, run_config):
    config = _load_config()
    federation = config.get("federation", {})
    sites = config.get("silo_sites", [])
    site_by_id = {
        int(value["site_id"]): (str(value["silo_id"]), value)
        for value in sites
    }
    if int(site_id) not in site_by_id:
        raise ContractError(f"no silo config is registered for trusted site-id {site_id}")
    silo_id, site = site_by_id[int(site_id)]
    if str(node_config.get("silo-id", silo_id)) != silo_id:
        raise ContractError("Flower node silo-id differs from its registered site-id")
    round_config = dict(run_config)
    parent_checkpoint_id = str(
        round_config.get("parent-checkpoint-id", f"global_round_{int(round_id) - 1:04d}")
    )
    manifest = str(site["training_manifest"])
    output_root = str(site["output_root"])
    reuse_attempts = config.get("reuse_completed_update_attempts", {})
    if not isinstance(reuse_attempts, Mapping):
        raise ContractError("reuse_completed_update_attempts must map silo IDs to attempt IDs")
    unknown_reuse_silos = set(reuse_attempts) - set(site_by_id[sid][0] for sid in site_by_id)
    if unknown_reuse_silos:
        raise ContractError(
            "reuse_completed_update_attempts contains unconfigured silos: "
            + ", ".join(sorted(str(value) for value in unknown_reuse_silos))
        )
    reused_attempt = reuse_attempts.get(silo_id)
    if reused_attempt is not None:
        if not isinstance(reused_attempt, str) or not re.fullmatch(r"attempt_[0-9a-f]{12}", reused_attempt):
            raise ContractError(f"invalid reused attempt ID for {silo_id}: {reused_attempt!r}")
        attempt_id = reused_attempt
    else:
        attempt_id = f"attempt_{uuid.uuid4().hex[:12]}"
    policy = load_tensor_policy(config["tensor_policy"])
    runtime = ConfiguredNextflowDeepVariantRuntime(config, site)
    adapter = DeepVariantFederatedAdapter(runtime, ordered_tensor_names(policy))
    round_data = DeepVariantRoundData(
        silo_id=silo_id,
        round_id=int(round_id),
        attempt_id=attempt_id,
        train_manifest=manifest,
        validation_manifest=manifest,
        reference_path=str(config["ref_path"]),
        parent_checkpoint_id=parent_checkpoint_id,
        parent_checkpoint_bundle="flower_payload",
        output_root=output_root,
    )
    train_config = {**config.get("training", {}), **round_config}
    return adapter, round_data, train_config


def configure_deepvariant_session_factory(factory):
    """Override the environment-backed runtime in controlled deployments."""
    global _deepvariant_session_factory
    _deepvariant_session_factory = factory


def train_deepvariant_client(*, site_id, parameters, round_id, node_config, run_config):
    factory = _deepvariant_session_factory or configured_deepvariant_session_factory
    adapter, round_data, training_config = factory(
        site_id=site_id, round_id=round_id, node_config=node_config, run_config=run_config
    )
    if not isinstance(adapter, DeepVariantFederatedAdapter):
        raise ContractError("DeepVariant runtime factory returned the wrong adapter type")
    adapter.set_parameters(list(parameters))
    metrics = dict(adapter.train(round_data, training_config))
    update = adapter.last_update
    if update is None:
        raise ContractError("DeepVariant adapter completed without a local update")
    return adapter.get_parameters(), int(update.num_examples), {
        **metrics,
        "silo_id": update.silo_id,
        "round_id": update.round_id,
        "parent_checkpoint_id": update.parent_checkpoint_id,
        "checkpoint_bundle": update.checkpoint_bundle,
    }
