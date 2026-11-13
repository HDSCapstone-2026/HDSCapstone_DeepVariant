import numpy as np
from federated_variant_calling.train import weighted_fedavg

def test_weighted_fedavg():
    updates = [([np.array([1.0])], 1, {}), ([np.array([3.0])], 2, {}), ([np.array([9.0])], 1, {})]
    np.testing.assert_allclose(weighted_fedavg(updates)[0], [4.0])
