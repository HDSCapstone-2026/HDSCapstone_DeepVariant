import numpy as np
from federated_variant_calling.data import generate_synthetic_data, load_site_data, site_path

def test_site_mapping(tmp_path):
    generate_synthetic_data(samples_per_site=12, data_root=tmp_path)
    for site in range(3):
        data = load_site_data(site, tmp_path)
        assert site_path(site, tmp_path).name == f"site_{site}"
        assert data["train"][0].shape[0] == 9
    assert not (site_path(0, tmp_path) / "site_1").exists()
