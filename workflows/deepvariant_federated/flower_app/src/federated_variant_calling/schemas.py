"""Validated contracts shared by Flower and workflow execution paths.

The workflow contract deliberately does not contain a model-update field.  A
VCF, GVCF, or GATK result is an execution artifact, not a FedAvg parameter
update.  A future DeepVariant TensorFlow checkpoint bridge will be a separate
adapter with its own schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol
import math
import os
import re


Pipeline = Literal["gatk_vqsr", "deepvariant"]
WorkflowStatus = Literal["completed", "failed", "cancelled", "timed_out"]
SILO_IDS = ("AFR", "AMR", "EAS", "EUR", "SAS")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


class ContractError(ValueError):
    """Raised when a request or result violates an integration contract."""


def _validate_id(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value or not _ID_RE.fullmatch(value):
        raise ContractError(f"{field_name} must be a non-empty safe identifier")
    return value


def validate_client_id(value: str, field_name: str = "client_id", *,
                       allowed_ids: tuple[str, ...] | list[str] | set[str] | None = None) -> str:
    """Validate a logical client ID and, when supplied, its run allowlist.

    Client IDs label federation participants; population identity is carried by
    sample metadata and must not be inferred from the silo name.
    """
    if not isinstance(value, str) or not _CLIENT_ID_RE.fullmatch(value):
        raise ContractError(f"{field_name} must match [A-Za-z0-9][A-Za-z0-9_-]{{0,31}}")
    if allowed_ids is not None and value not in allowed_ids:
        raise ContractError(f"{field_name} is not in the configured client allowlist")
    return value


def _normalized(path: str | os.PathLike[str], field_name: str) -> str:
    if not isinstance(path, (str, os.PathLike)) or not str(path):
        raise ContractError(f"{field_name} must be a non-empty path")
    return str(Path(path).expanduser().resolve(strict=False))


def path_is_within(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    """Resolve symlinks where possible and test a path against an allowlist."""
    candidate = Path(path).expanduser().resolve(strict=False)
    allowed = Path(root).expanduser().resolve(strict=False)
    try:
        candidate.relative_to(allowed)
    except ValueError:
        return False
    return True


def require_within(path: str, root: str, field_name: str) -> None:
    if not path_is_within(path, root):
        raise ContractError(f"{field_name} escapes its allowed root")


def _finite_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str):
            raise ContractError("metric names must be strings")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"metric {key!r} is not numeric") from exc
        if not math.isfinite(number):
            raise ContractError(f"metric {key!r} is not finite")
        clean[key] = number
    return clean


@dataclass(frozen=True)
class WorkflowRequest:
    run_id: str
    pipeline: Pipeline
    silo_id: str
    round_id: int
    manifest_path: str
    reference_path: str
    output_root: str
    initial_checkpoint_path: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    input_root: str | None = None
    output_allowlist_root: str | None = None
    profile: str = "slurm"
    dry_run: bool = True
    timeout_seconds: int | None = 86_400

    def __post_init__(self) -> None:
        _validate_id(self.run_id, "run_id")
        validate_client_id(self.silo_id, "silo_id")
        if self.pipeline not in ("gatk_vqsr", "deepvariant"):
            raise ContractError(f"unregistered pipeline: {self.pipeline}")
        if not isinstance(self.round_id, int) or self.round_id < 0:
            raise ContractError("round_id must be a non-negative integer")
        if not isinstance(self.params, dict):
            raise ContractError("params must be a dictionary")
        if not isinstance(self.profile, str) or self.profile not in {"slurm", "local"}:
            raise ContractError("profile must be 'slurm' or 'local'")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ContractError("timeout_seconds must be positive or null")

        manifest = _normalized(self.manifest_path, "manifest_path")
        reference = _normalized(self.reference_path, "reference_path")
        output = _normalized(self.output_root, "output_root")
        object.__setattr__(self, "manifest_path", manifest)
        object.__setattr__(self, "reference_path", reference)
        object.__setattr__(self, "output_root", output)
        if self.initial_checkpoint_path is not None:
            object.__setattr__(
                self,
                "initial_checkpoint_path",
                _normalized(self.initial_checkpoint_path, "initial_checkpoint_path"),
            )
        if self.input_root is not None:
            object.__setattr__(self, "input_root", _normalized(self.input_root, "input_root"))
        if self.output_allowlist_root is not None:
            object.__setattr__(
                self,
                "output_allowlist_root",
                _normalized(self.output_allowlist_root, "output_allowlist_root"),
            )

    def validate_paths(self, require_inputs: bool = True) -> None:
        """Apply allowlists and existence checks immediately before execution."""
        if self.input_root:
            require_within(self.manifest_path, self.input_root, "manifest_path")
            require_within(self.reference_path, self.input_root, "reference_path")
            if self.initial_checkpoint_path:
                require_within(self.initial_checkpoint_path, self.input_root, "initial_checkpoint_path")
        if self.output_allowlist_root:
            require_within(self.output_root, self.output_allowlist_root, "output_root")
        if require_inputs:
            for name, value in (("manifest_path", self.manifest_path), ("reference_path", self.reference_path)):
                if not Path(value).is_file():
                    raise ContractError(f"{name} does not exist as a file: {value}")
            if self.initial_checkpoint_path and not Path(self.initial_checkpoint_path).is_file():
                raise ContractError(f"initial_checkpoint_path does not exist: {self.initial_checkpoint_path}")


@dataclass(frozen=True)
class WorkflowResult:
    run_id: str
    pipeline: Pipeline
    silo_id: str
    round_id: int
    status: WorkflowStatus
    output_paths: dict[str, str]
    metrics: dict[str, float]
    num_examples: int | None = None
    checkpoint_path: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        _validate_id(self.run_id, "run_id")
        validate_client_id(self.silo_id, "silo_id")
        if self.pipeline not in ("gatk_vqsr", "deepvariant"):
            raise ContractError(f"unregistered pipeline: {self.pipeline}")
        if self.status not in ("completed", "failed", "cancelled", "timed_out"):
            raise ContractError(f"invalid workflow status: {self.status}")
        if self.round_id < 0:
            raise ContractError("round_id must be non-negative")
        if self.num_examples is not None and self.num_examples <= 0:
            raise ContractError("num_examples must be positive when supplied")
        object.__setattr__(self, "metrics", _finite_metrics(self.metrics))
        for key, path in self.output_paths.items():
            if not isinstance(key, str) or not isinstance(path, str):
                raise ContractError("output_paths must map strings to strings")
        if self.checkpoint_path is not None:
            object.__setattr__(self, "checkpoint_path", _normalized(self.checkpoint_path, "checkpoint_path"))
        if self.status == "completed" and self.error:
            raise ContractError("completed results cannot contain an error")
        if self.status != "completed" and not self.error:
            raise ContractError("failed, cancelled, and timed_out results require an error")


class WorkflowAdapter(Protocol):
    def run(self, request: WorkflowRequest) -> WorkflowResult: ...


@dataclass(frozen=True)
class RoundMetadata:
    experiment_id: str
    run_id: str
    round_id: int
    participant_ids: tuple[str, ...]
    example_counts: dict[str, int]
    started_at: str
    committed_at: str
    schema_hash: str
    checkpoint_sha256: str

