import yaml
from pathlib import Path
from federated_variant_calling.data import generate_synthetic_data
from federated_variant_calling.server_app import run_federated

def test_multiple_rounds_and_artifacts(tmp_path):
    generate_synthetic_data(samples_per_site=30, data_root=tmp_path / "data")
    config = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "test.yaml")); config["federation"]["num_rounds"] = 2; config["data"]["samples_per_site"] = 30
    run_federated(config, tmp_path / "data", tmp_path / "outputs")
    assert len(list((tmp_path / "outputs" / "clients").glob("*.csv"))) == 3
    assert len(open(tmp_path / "outputs" / "rounds" / "global_metrics.csv").readlines()) == 3
