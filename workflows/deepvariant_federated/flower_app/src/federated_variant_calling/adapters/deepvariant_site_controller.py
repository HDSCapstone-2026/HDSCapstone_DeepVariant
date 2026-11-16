"""Site-local controller adapter for isolated federated DeepVariant training."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

from ..deepvariant_federated.config import load_federated_config, workflow_job_timeout_seconds
from ..monitoring.events import EventLogger
from ..deepvariant_federated.rounds import sha256_file, write_attempt_status
from ..runners.nextflow import NextflowCommand, NextflowRunner
from ..schemas import ContractError, WorkflowRequest, WorkflowResult, path_is_within
from .base import WorkflowAdapter


class DeepVariantSiteControllerAdapter(WorkflowAdapter):
    """Run only the separate federated Nextflow workflow from site-local paths."""

    allowed_params = {
        "attempt_id", "round_start_bundle", "shared_checkpoint_root", "train_manifest",
        "validation_manifest", "reference", "parabricks_reference", "reference_fai", "example_info", "dv_config", "checkpoint_schema", "input_allowlist_root",
        "runtime_allowlist_root", "base_checkpoint_index", "base_checkpoint_data",
        "silo_assignments", "relatedness_audit", "silo_diagnostics", "site_id", "round_id",
        "experiment_id", "config_hash", "round_start_checkpoint_id", "schema_hash", "mu",
        "resume_fingerprint", "federated_seed",
        "assignment_id", "training_sample_count",
        "client_objective_method",
        "local_epochs", "batch_size", "learning_rate", "optimizer", "momentum", "use_ema",
        "ema_momentum", "freeze_through", "make_examples_image", "training_image", "samtools_executable",
        "tune_every_steps",
        "singularity_executable", "shuffle_python", "shuffle_script", "reference_build",
        "nextflow_threads", "skip_tfrecord_shuffle", "reuse_train_examples_dir",
        "reuse_validation_examples_dir", "run1050_cached_examples_only",
        "resume_attempt",
        "assignment_id", "reuse_train_examples_digest", "reuse_validation_examples_digest",
        "cached_counts_cache", "gpu_slot_gate_dir",
    }

    def __init__(self, entrypoint: str | Path, config: str | Path, runner: NextflowRunner | None = None):
        self.entrypoint = Path(entrypoint).expanduser().resolve(strict=False)
        self.config_path = Path(config).expanduser().resolve(strict=False)
        self.runner = runner or NextflowRunner()

    def run(self, request: WorkflowRequest, *, event_logger: EventLogger | None = None) -> WorkflowResult:
        if request.pipeline != "deepvariant":
            raise ContractError("DeepVariantFederatedAdapter received a non-DeepVariant request")
        unknown = set(request.params) - self.allowed_params
        if unknown:
            raise ContractError(f"unsupported federated DeepVariant parameters: {sorted(unknown)}")
        if request.round_id < 1:
            raise ContractError("federated DeepVariant training rounds start at 1")
        attempt_id = request.params.get("attempt_id")
        if (not isinstance(attempt_id, str) or Path(attempt_id).name != attempt_id
                or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for ch in attempt_id)):
            raise ContractError("attempt_id must be a safe path component")
        if not request.output_allowlist_root:
            raise ContractError("site output allowlist root is required")
        attempt_root = Path(request.output_root).resolve(strict=False)
        if not path_is_within(attempt_root, request.output_allowlist_root):
            raise ContractError("attempt root escapes the site's output allowlist")
        expected_attempt = (Path(request.output_allowlist_root).resolve(strict=False) / "rounds"
                            / str(request.round_id) / "attempts" / attempt_id).resolve(strict=False)
        if attempt_root != expected_attempt:
            raise ContractError("output root must be sites/<site>/rounds/<round>/attempts/<attempt>")
        request.validate_paths(require_inputs=not request.dry_run)
        if not self.config_path.is_file() or not self.entrypoint.is_file():
            raise ContractError("federated Nextflow entrypoint or config is missing")
        config = load_federated_config(self.config_path)
        configured_objective = config["federation"].get("client_objective_method", "fedprox")
        requested_objective = request.params.get("client_objective_method", "fedprox")
        if requested_objective != configured_objective:
            raise ContractError("workflow local objective differs from the frozen federation config")
        if requested_objective == "fedprox":
            if request.params.get("mu") != config["federation"].get("mu"):
                raise ContractError("workflow FedProx mu differs from the frozen federation config")
        elif request.params.get("mu") is not None:
            raise ContractError("FedAvg workflow must not carry a FedProx mu")
        if config["checkpoint"]["gate_status"] != "validated":
            raise ContractError("DeepVariant checkpoint compatibility gate must be validated")
        if ("client_objective_method" in config["federation"]
                and config["training"]["fedprox_hook_status"] != "validated"):
            raise ContractError("RUN1050 federated trainer/recovery gate must be validated")
        if ("client_objective_method" not in config["federation"]
                and requested_objective == "fedprox"
                and config["training"]["fedprox_hook_status"] != "validated"):
            raise ContractError("DeepVariant FedProx compatibility gate must be validated")
        expected_timeout = workflow_job_timeout_seconds(config)
        if request.timeout_seconds != expected_timeout:
            raise ContractError("WorkflowRequest timeout must match the validated federated execution profile")

        shared_bundle = request.params.get("round_start_bundle")
        shared_root = request.params.get("shared_checkpoint_root")
        if not shared_bundle or not shared_root:
            raise ContractError("round_start_bundle and shared_checkpoint_root are required")
        bundle_path = Path(shared_bundle).expanduser().resolve(strict=False)
        if not path_is_within(bundle_path, shared_root) or not bundle_path.is_dir():
            raise ContractError("round-start bundle escapes the allowlisted shared model root")

        input_root = request.params.get("input_allowlist_root")
        runtime_root = request.params.get("runtime_allowlist_root")
        if not input_root or not runtime_root:
            raise ContractError("site input and runtime allowlist roots are required")
        for name in ("train_manifest", "validation_manifest", "reference", "parabricks_reference", "reference_fai", "example_info", "dv_config", "checkpoint_schema",
                     "base_checkpoint_index", "base_checkpoint_data", "silo_assignments",
                     "relatedness_audit", "silo_diagnostics"):
            value = request.params.get(name)
            if not value or not path_is_within(value, input_root) or not Path(value).is_file():
                raise ContractError(f"site input {name} is missing or escapes its allowlist")
        for name in ("make_examples_image", "training_image", "samtools_executable", "singularity_executable",
                     "shuffle_python", "shuffle_script"):
            value = request.params.get(name)
            if not value or not path_is_within(value, runtime_root) or not Path(value).is_file():
                raise ContractError(f"site runtime {name} is missing or escapes its runtime allowlist")
        skip_shuffle = request.params.get("skip_tfrecord_shuffle", False)
        if not isinstance(skip_shuffle, bool):
            raise ContractError("skip_tfrecord_shuffle must be true or false")
        reuse_examples = request.params.get("reuse_train_examples_dir")
        if reuse_examples is not None:
            if (not skip_shuffle or not path_is_within(reuse_examples, input_root)
                    or not Path(reuse_examples).is_dir()):
                raise ContractError("reused train examples must be inside the site input allowlist and use direct TFRecords")
        reuse_validation_examples = request.params.get("reuse_validation_examples_dir")
        if reuse_validation_examples is not None:
            if (not skip_shuffle or not path_is_within(reuse_validation_examples, input_root)
                    or not Path(reuse_validation_examples).is_dir()):
                raise ContractError("reused validation examples must be inside the site input allowlist and use direct TFRecords")
        run1050_cached_only = request.params.get("run1050_cached_examples_only", False)
        if not isinstance(run1050_cached_only, bool):
            raise ContractError("run1050_cached_examples_only must be a boolean")
        if run1050_cached_only != ("client_objective_method" in config["federation"]):
            raise ContractError("cached-shards-only execution mode must match the RUN1050 run config")
        if run1050_cached_only and (reuse_examples is None or reuse_validation_examples is None or not skip_shuffle):
            raise ContractError("RUN1050 requires assigned train/tune shard views and direct TFRecord use")
        if request.params.get("site_id") != request.silo_id or int(request.params.get("round_id", -1)) != request.round_id:
            raise ContractError("site/round parameters do not match the immutable workflow request")
        if not isinstance(request.params.get("resume_attempt", False), bool):
            raise ContractError("resume_attempt must be a boolean")
        cached_counts_cache = request.params.get("cached_counts_cache")
        if cached_counts_cache is not None:
            cache_path = Path(cached_counts_cache).expanduser().resolve(strict=False)
            if (not path_is_within(cache_path, request.output_allowlist_root)
                    or not re.fullmatch(r"[A-Za-z0-9_.-]+", str(request.params.get("assignment_id", "")))
                    or not re.fullmatch(r"[0-9a-f]{64}", str(request.params.get("reuse_train_examples_digest", "")))
                    or not re.fullmatch(r"[0-9a-f]{64}", str(request.params.get("reuse_validation_examples_digest", "")))):
                raise ContractError("cached example-count attestation path or input digests are invalid")
        gate_dir = request.params.get("gpu_slot_gate_dir")
        if gate_dir is not None:
            gate_path = Path(gate_dir).expanduser().resolve(strict=False)
            if request.silo_id != "S5" or not path_is_within(gate_path, request.output_allowlist_root):
                raise ContractError("GPU slot gates are allowed only in S5's private output root")

        work_dir = attempt_root / "nextflow" / "work"
        logs_dir = attempt_root / "nextflow" / "logs"
        if (work_dir / "command.json").exists() and not request.params.get("resume_attempt", False):
            raise ContractError("attempt already ran; retries require a fresh attempt ID")
        argv = [self.runner.executable, "run", str(self.entrypoint), "-c",
                str(self.entrypoint.parent / "nextflow.config")]
        if request.profile == "slurm":
            argv.extend(["-profile", "slurm"])
        elif request.profile == "local":
            brev_config = self.entrypoint.parent / "brev" / "nextflow.config"
            if not brev_config.is_file():
                raise ContractError(f"Brev local resource config is missing: {brev_config}")
            argv.extend(["-c", str(brev_config)])
        argv.extend(["-work-dir", str(work_dir), "--action", "train",
                     "--federation_config", str(self.config_path), "--output_root", str(attempt_root),
                     "--attempt_root", str(attempt_root), "--attempt_id", attempt_id,
                     "--round_start_bundle", str(bundle_path),
                     "--shared_checkpoint_root", str(Path(shared_root).expanduser().resolve(strict=False))])
        argv.append("-resume")
        for name in sorted(self.allowed_params - {"attempt_id", "round_start_bundle", "shared_checkpoint_root",
                                                  "nextflow_threads", "gpu_slot_gate_dir"}):
            value = request.params.get(name)
            if value is None:
                continue
            argv.extend([f"--{name}", str(value).lower() if isinstance(value, bool) else str(value)])
        if request.profile == "local":
            threads = request.params.get("nextflow_threads", 2)
            argv.extend(["--prep_threads", str(threads), "--train_threads", str(threads)])
        command = NextflowCommand(
            argv=tuple(argv), work_dir=str(work_dir), stdout_path=str(logs_dir / "controller.stdout.log"),
            stderr_path=str(logs_dir / "controller.stderr.log"),
        )
        update_manifest = attempt_root / "update.bundle" / "manifest.json"
        prior_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
        prior_apptainer_cuda = os.environ.get("APPTAINERENV_CUDA_VISIBLE_DEVICES")
        if gate_dir is not None:
            token = self._wait_for_gpu_slot(request, Path(gate_dir), bundle_path)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(token["gpu_id"])
            os.environ["APPTAINERENV_CUDA_VISIBLE_DEVICES"] = str(token["gpu_id"])
        try:
            result = self.runner.run(request, command, event_logger=event_logger,
                                     expected_outputs=(update_manifest,))
        finally:
            if gate_dir is not None:
                if prior_cuda is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prior_cuda
                if prior_apptainer_cuda is None:
                    os.environ.pop("APPTAINERENV_CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["APPTAINERENV_CUDA_VISIBLE_DEVICES"] = prior_apptainer_cuda
        request_record = json.loads((attempt_root / "request.json").read_text(encoding="utf-8"))
        finished = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        # The Nextflow child may have produced a bundle, but Flower has not
        # accepted its full metadata/tensor contract yet. Keep the same attempt
        # resumable until the client commits its final status.
        attempt_status = ("running" if result.status == "completed" else
                          "interrupted" if result.status == "timed_out" else "recoverable_failure")
        status: dict = {
            "status": attempt_status, "experiment_id": request.params.get("experiment_id"),
            "site_id": request.silo_id, "round_id": request.round_id, "attempt_id": attempt_id,
            "started_at": request_record.get("created_at"), "finished_at": finished,
            "config_hash": request.params.get("config_hash"),
            "input_hashes": request_record.get("input_hashes", {}), "workflow_id": request.run_id,
            "slurm_job_id": None, "exit_status": 0 if result.status == "completed" else None,
            "round_start_checkpoint_id": request.params.get("round_start_checkpoint_id"),
            "checkpoint_id": None, "checkpoint_sha256": None, "eligible_examples": 0,
            "mu": request.params.get("mu"), "local_epochs": request.params.get("local_epochs", 0),
            "local_steps": 0, "optimizer": request.params.get("optimizer", ""),
            "learning_rate": request.params.get("learning_rate", 0.0), "train_metrics": {},
            "validation_metrics": {}, "update_norm": None,
        }
        if result.status == "completed":
            if not update_manifest.is_file():
                raise ContractError("DeepVariant trainer completed without a validated update bundle")
            manifest = json.loads(update_manifest.read_text(encoding="utf-8"))
            payload = (update_manifest.parent / manifest.get("payload_file", "")).resolve(strict=False)
            if (not path_is_within(payload, update_manifest.parent) or not payload.is_file()
                    or sha256_file(payload) != manifest.get("payload_sha256")):
                raise ContractError("published FedProx update checksum validation failed")
            objective = request.params.get("client_objective_method", "fedprox")
            if (manifest.get("bundle_type") != "client_update" or manifest.get("status") != "validated"
                    or manifest.get("client_objective_method") != objective
                    or manifest.get("fedprox_loss_active") is not (objective == "fedprox")):
                raise ContractError("published update objective differs from the configured local method")
            metrics = manifest.get("metrics", {})
            status.update({
                "checkpoint_id": f"{request.silo_id}-round-{request.round_id}-{attempt_id}",
                "checkpoint_sha256": manifest.get("payload_sha256"),
                "eligible_examples": manifest.get("eligible_examples", 0),
                "local_epochs": metrics.get("local_epochs", 0), "local_steps": metrics.get("local_steps", 0),
                "optimizer": metrics.get("optimizer", ""), "learning_rate": metrics.get("learning_rate", 0.0),
                "train_metrics": {"loss": metrics.get("train_loss", 0.0)},
                "validation_metrics": {"loss": metrics.get("validation_loss", 0.0)},
                "update_norm": metrics.get("update_norm"),
            })
            metrics_record = {
                "metric_type": "client_training", "status": "completed",
                "experiment_id": manifest.get("experiment_id"), "site_id": manifest.get("site_id"),
                "round_id": manifest.get("round_id"), "attempt_id": manifest.get("attempt_id"),
                "config_hash": request.params.get("config_hash"),
                "round_start_checkpoint_id": manifest.get("source_global_model_id"),
                "schema_hash": manifest.get("schema_hash"), "mu": manifest.get("mu"),
                "eligible_examples": manifest.get("eligible_examples"), "metrics": metrics,
                "update_payload_sha256": manifest.get("payload_sha256"),
            }
            metrics_path = attempt_root / "metrics.json"
            temp_metrics = metrics_path.with_name(f".{metrics_path.name}.{attempt_id}.tmp")
            temp_metrics.write_text(json.dumps(metrics_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            temp_metrics.replace(metrics_path)
        else:
            status["error"] = result.error or "DeepVariant client workflow failed"
        write_attempt_status(attempt_root, status)
        return result

    @staticmethod
    def _wait_for_gpu_slot(request: WorkflowRequest, gate_dir: Path, round_bundle: Path) -> dict:
        round_name = f"round_{request.round_id:04d}.json"
        requests = gate_dir / "requests"
        grants = gate_dir / "grants"
        request_path = requests / round_name
        grant_path = grants / round_name
        requests.mkdir(parents=True, exist_ok=True)
        if not grants.is_dir():
            raise ContractError("host GPU scheduler grant directory is not mounted")
        expected = {
            "schema_version": 1, "site_id": "S5", "round_id": request.round_id,
            "assignment_id": request.params.get("assignment_id"),
            "round_start_checkpoint_id": request.params.get("round_start_checkpoint_id"),
            "round_start_bundle": str(round_bundle), "config_hash": request.params.get("config_hash"),
        }
        temporary = request_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({**expected, "status": "waiting",
                                         "requested_at": datetime.now(timezone.utc).isoformat()},
                                        sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(request_path)
        try:
            timeout = max(60, int(os.environ.get("DVFED_GPU_SLOT_TIMEOUT_SECONDS", "43200")))
        except ValueError:
            timeout = 43200
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if grant_path.is_file():
                try:
                    grant = json.loads(grant_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ContractError(f"GPU slot grant is unreadable: {exc}") from exc
                if any(grant.get(key) != value for key, value in expected.items()):
                    raise ContractError("GPU slot grant does not match this S5 round and global checkpoint")
                if (grant.get("status") != "granted"
                        or grant.get("released_by_site") not in {"S1", "S2", "S3", "S4"}
                        or grant.get("source_round_id") != request.round_id
                        or not isinstance(grant.get("gpu_id"), int) or grant["gpu_id"] not in range(4)):
                    raise ContractError("GPU slot grant lacks a valid completed-silo device reservation")
                consumed = {**grant, "status": "consumed",
                            "consumed_at": datetime.now(timezone.utc).isoformat()}
                (requests / f"{grant_path.stem}.consumed.json").write_text(
                    json.dumps(consumed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                return grant
            time.sleep(2)
        raise ContractError(f"timed out waiting for an S1-S4 GPU slot grant for round {request.round_id}")
