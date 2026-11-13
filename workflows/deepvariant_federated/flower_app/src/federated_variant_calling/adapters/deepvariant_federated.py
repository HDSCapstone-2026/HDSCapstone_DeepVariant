"""Federated model-update adapter for silo-local DeepVariant rounds.

This adapter is deliberately separate from ``deepvariant.DeepVariantAdapter``,
whose contract is workflow execution and VCF outputs. The round runner and
checkpoint codec are injected so TensorFlow checkpoint policy stays explicit
and testable rather than being guessed by the Flower boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from ..schemas import ContractError
from .base import FederatedModelAdapter


@dataclass(frozen=True)
class DeepVariantRoundData:
    silo_id: str
    round_id: int
    attempt_id: str
    train_manifest: str
    validation_manifest: str
    reference_path: str
    parent_checkpoint_id: str
    parent_checkpoint_bundle: str
    output_root: str


@dataclass(frozen=True)
class DeepVariantLocalUpdate:
    parameters: Sequence[np.ndarray]
    tensor_names: Sequence[str]
    num_examples: int
    metrics: Mapping[str, float]
    result_path: str
    checkpoint_bundle: str
    parent_checkpoint_id: str
    round_id: int
    silo_id: str


class DeepVariantRoundRuntime(Protocol):
    """Client-local implementation that stages, runs, and validates one round."""

    def run_round(
        self,
        data: DeepVariantRoundData,
        parameters: Sequence[np.ndarray],
        tensor_names: Sequence[str],
        config: Mapping[str, Any],
    ) -> DeepVariantLocalUpdate: ...


class DeepVariantFederatedAdapter(FederatedModelAdapter):
    """Validate and run one silo-local update from Flower-supplied weights."""

    def __init__(self, runtime: DeepVariantRoundRuntime, tensor_names: Sequence[str]):
        names = tuple(str(name) for name in tensor_names)
        if not names or any(not name for name in names) or len(names) != len(set(names)):
            raise ContractError("DeepVariant tensor_names must be nonempty, unique names")
        self.runtime = runtime
        self.tensor_names = names
        self._parameters: list[np.ndarray] = []
        self._schema: tuple[tuple[tuple[int, ...], str], ...] | None = None
        self.last_update: DeepVariantLocalUpdate | None = None

    def get_parameters(self) -> list[np.ndarray]:
        if not self._parameters:
            raise ContractError("DeepVariant parameters have not been initialized")
        return [value.copy() for value in self._parameters]

    def set_parameters(self, parameters: list[Any]) -> None:
        arrays = self._validate_arrays(parameters)
        schema = tuple((array.shape, array.dtype.str) for array in arrays)
        if self._schema is not None and schema != self._schema:
            raise ContractError("DeepVariant parameter shape/dtype schema changed")
        self._schema = schema
        self._parameters = arrays

    def train(self, data: DeepVariantRoundData, config: Mapping[str, Any]) -> Mapping[str, float]:
        if not self._parameters:
            raise ContractError("set_parameters must be called before DeepVariant training")
        if data.silo_id == "" or data.round_id < 1 or not data.attempt_id:
            raise ContractError("DeepVariant round identity is incomplete")
        if not data.parent_checkpoint_id or not data.parent_checkpoint_bundle:
            raise ContractError("DeepVariant round requires its parent global checkpoint")
        update = self.runtime.run_round(data, self._parameters, self.tensor_names, config)
        if update.silo_id != data.silo_id or update.round_id != data.round_id:
            raise ContractError("DeepVariant update identity does not match the requested round")
        if update.parent_checkpoint_id != data.parent_checkpoint_id:
            raise ContractError("DeepVariant update was trained from a stale parent checkpoint")
        if update.tensor_names and tuple(update.tensor_names) != self.tensor_names:
            raise ContractError("DeepVariant update tensor names/order differ from the configured schema")
        if update.num_examples <= 0:
            raise ContractError("DeepVariant update has no generated training examples")
        arrays = self._validate_arrays(update.parameters)
        schema = tuple((array.shape, array.dtype.str) for array in arrays)
        if schema != self._schema:
            raise ContractError("DeepVariant update tensor shape/dtype differs from the global model")
        metrics = {str(key): float(value) for key, value in update.metrics.items()}
        if any(not np.isfinite(value) for value in metrics.values()):
            raise ContractError("DeepVariant update contains non-finite metrics")
        self._parameters = arrays
        self.last_update = update
        return metrics

    def evaluate(self, data: Any) -> Mapping[str, float]:
        # Validation is run inside DeepVariant's local training job. Held-out
        # test evaluation is a separate post-training workflow.
        if self.last_update is None:
            raise ContractError("no completed DeepVariant update is available to evaluate")
        return dict(self.last_update.metrics)

    def _validate_arrays(self, parameters: Sequence[Any]) -> list[np.ndarray]:
        arrays = [np.asarray(value).copy() for value in parameters]
        if len(arrays) != len(self.tensor_names):
            raise ContractError(
                f"expected {len(self.tensor_names)} DeepVariant tensors, received {len(arrays)}"
            )
        for name, array in zip(self.tensor_names, arrays):
            if array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ContractError(f"DeepVariant shared tensor {name} must be finite floating point")
        return arrays
