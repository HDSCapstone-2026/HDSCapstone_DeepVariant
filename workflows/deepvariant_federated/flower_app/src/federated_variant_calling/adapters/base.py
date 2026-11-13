from abc import ABC, abstractmethod
from typing import Any, Mapping

from ..schemas import WorkflowRequest, WorkflowResult


class FederatedModelAdapter(ABC):
    """Small adapter boundary shared by Flower and a future DeepVariant adapter."""

    @abstractmethod
    def get_parameters(self) -> list[Any]: ...

    @abstractmethod
    def set_parameters(self, parameters: list[Any]) -> None: ...

    @abstractmethod
    def train(self, data: Any, config: Mapping[str, Any]) -> Mapping[str, float]: ...

    @abstractmethod
    def evaluate(self, data: Any) -> Mapping[str, float]: ...


class WorkflowAdapter(ABC):
    """Execution adapter; its result is never implicitly a model update."""

    @abstractmethod
    def run(self, request: WorkflowRequest) -> WorkflowResult: ...
