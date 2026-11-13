"""Small deterministic PyTorch model used only for offline Flower smoke tests."""

from __future__ import annotations

from typing import Iterable
import numpy as np

from ..adapters.toy_model import ToyModelAdapter


def initial_parameters(num_features: int = 20, seed: int = 42) -> list[np.ndarray]:
    return ToyModelAdapter(num_features=num_features, seed=seed).get_parameters()


def validate_parameter_list(parameters: Iterable[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(parameter).copy() for parameter in parameters]

