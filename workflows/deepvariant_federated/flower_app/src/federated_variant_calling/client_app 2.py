"""Flower client boundary. The orchestration talks to an adapter, never raw data."""
from .train import client_update
try:
    from flwr.client import NumPyClient
    class FederatedNumPyClient(NumPyClient):
        def __init__(self, site_id, data_root=None, output_dir=None, train_config=None):
            self.site_id, self.data_root, self.output_dir, self.train_config = site_id, data_root, output_dir, train_config or {}
        def get_parameters(self, config):
            from .adapters import ToyModelAdapter
            return ToyModelAdapter(self.train_config.get("num_features", 20)).get_parameters()
        def fit(self, parameters, config):
            return client_update(self.site_id, parameters, self.train_config, config.get("server_round", 0), self.data_root, self.output_dir)
        def evaluate(self, parameters, config):
            _, _, metrics = client_update(self.site_id, parameters, {**self.train_config, "local_epochs": 0}, config.get("server_round", 0), self.data_root, self.output_dir)
            return metrics["validation_loss"], 1, metrics
except ImportError:
    FederatedNumPyClient = None

# Flower's modern application entry point is exposed when available. The
# NumPyClient remains useful for local adapters and older Flower runtimes.
try:
    from flwr.clientapp import ClientApp
    app = ClientApp()
except ImportError:
    app = None
