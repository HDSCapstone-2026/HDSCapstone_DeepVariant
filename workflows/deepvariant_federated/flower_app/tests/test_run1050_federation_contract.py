from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from federated_variant_calling.schemas import ContractError
from federated_variant_calling.deepvariant_federated.config import validate_federated_config
from federated_variant_calling.deepvariant_federated.strategy import person_count_weighted_mean
import numpy as np


CONFIG_PATH = (Path(__file__).resolve().parents[2] / "config" / "federation.run1050.example.yaml")


def base_config():
    return yaml.safe_load(CONFIG_PATH.read_text())


def test_run1050_fedavg_contract_accepts_silo_ids_and_person_weights():
    config = validate_federated_config(base_config())
    assert config["federation"]["client_objective_method"] == "fedavg"
    assert config["federation"]["aggregation_weight_source"] == "training_sample_count"
    assert config["cohort"]["role_counts"] == {"train": 1000, "validation": 50, "server_eval_test": 50}


def test_run1050_fedprox_requires_positive_mu():
    config = base_config()
    config["federation"].update({"strategy": "fedprox", "client_objective_method": "fedprox", "mu": 0.01})
    config["training"]["fedprox_hook_status"] = "implemented"
    assert validate_federated_config(config)["federation"]["mu"] == 0.01
    invalid = deepcopy(config)
    invalid["federation"]["mu"] = None
    with pytest.raises(ContractError):
        validate_federated_config(invalid)


def test_run1050_rejects_example_count_weights_or_wrong_site_sizes():
    config = base_config()
    invalid_weights = deepcopy(config)
    invalid_weights["federation"]["aggregation_weight_source"] = "eligible_examples"
    with pytest.raises(ContractError):
        validate_federated_config(invalid_weights)
    invalid_sizes = deepcopy(config)
    invalid_sizes["federation"]["expected_training_sample_counts"]["S1"] = 199
    with pytest.raises(ContractError):
        validate_federated_config(invalid_sizes)


def test_run1050_fedavg_rejects_fedprox_mu():
    config = base_config()
    config["federation"]["mu"] = 0.01
    with pytest.raises(ContractError):
        validate_federated_config(config)


def test_run1050_fedavg_still_requires_shared_resume_hook_gate():
    config = base_config()
    config["training"]["fedprox_hook_status"] = "not_required"
    with pytest.raises(ContractError):
        validate_federated_config(config)


def test_person_count_weights_are_independent_of_generated_example_counts():
    updates = [
        ("S1", 1, [np.array([1.0], dtype=np.float32)]),
        ("S2", 3, [np.array([5.0], dtype=np.float32)]),
    ]
    aggregate, weights = person_count_weighted_mean(updates)
    np.testing.assert_allclose(aggregate[0], [4.0])
    assert weights == {"S1": 0.25, "S2": 0.75}
