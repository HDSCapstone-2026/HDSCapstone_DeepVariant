import numpy as np
from federated_variant_calling.data import generate_synthetic_data
from federated_variant_calling.train import client_update

def test_parameters_change(tmp_path):
    generate_synthetic_data(samples_per_site=30, data_root=tmp_path)
    initial, _, _ = client_update(0, None, {"local_epochs": 1, "batch_size": 8, "learning_rate": .01}, 1, tmp_path)
    updated, _, metrics = client_update(0, initial, {"local_epochs": 1, "batch_size": 8, "learning_rate": .01}, 1, tmp_path)
    assert any(not np.array_equal(a, b) for a, b in zip(initial, updated))
    assert {"accuracy", "precision", "recall", "f1"} <= metrics.keys()
