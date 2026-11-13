import numpy as np
import pytest

from federated_variant_calling.checkpoint import CheckpointStore
from federated_variant_calling.train import weighted_fedavg


def test_unequal_example_counts_are_weighted():
    updates = [([np.array([1.0], dtype=np.float32)], 1, {}),
               ([np.array([3.0], dtype=np.float32)], 3, {})]
    np.testing.assert_allclose(weighted_fedavg(updates)[0], [2.5])


def test_invalid_update_is_rejected():
    with pytest.raises(ValueError):
        weighted_fedavg([([np.array([np.nan])], 1, {})])
    with pytest.raises(ValueError):
        weighted_fedavg([([np.array([1.0])], 0, {})])


def test_checkpoint_recovery_ignores_partial_payload(tmp_path):
    store = CheckpointStore(tmp_path, "exp")
    store.commit(0, [np.array([1.0], dtype=np.float32)], [], {}, run_id="run", started_at="now", committed_at="now")
    (tmp_path / "checkpoints" / "global_round_001.pt").write_bytes(b"partial")
    assert store.load_latest().round_id == 0
