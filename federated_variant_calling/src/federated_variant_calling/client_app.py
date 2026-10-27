"""Flower ClientApp entry point for the legacy synthetic demo.

The DeepVariant-specific client implementation lives in
``deepvariant_federated.flower_client`` and is dispatched only when the
server explicitly selects that mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .schemas import ContractError, SILO_IDS
from .train import client_update


def _trusted_site_id(context: Any) -> int:
    """Read identity from local node configuration, never from a message path."""
    node_config = getattr(context, "node_config", {}) or {}
    value = node_config.get("site-id", node_config.get("partition-id"))
    if value is None:
        raise ContractError("client node has no trusted site-id")
    site_id = int(value)
    if site_id < 0 or site_id >= len(SILO_IDS):
        raise ContractError("site-id must identify one of the configured clients")
    return site_id


def _trusted_site_name(context: Any) -> str:
    node_config = getattr(context, "node_config", {}) or {}
    name = node_config.get("site-name")
    if name is not None:
        if name not in SILO_IDS:
            raise ContractError("site-name is not one of the configured silos")
        return str(name)
    return SILO_IDS[_trusted_site_id(context)]


try:
    from flwr.client import NumPyClient

    class FederatedNumPyClient(NumPyClient):
        """Compatibility wrapper retained for older synthetic Flower callers."""

        def __init__(self, site_id, data_root=None, output_dir=None, train_config=None):
            self.site_id, self.data_root, self.output_dir, self.train_config = (
                site_id, data_root, output_dir, train_config or {}
            )

        def get_parameters(self, config):
            from .adapters import ToyModelAdapter
            return ToyModelAdapter(self.train_config.get("num_features", 20)).get_parameters()

        def fit(self, parameters, config):
            return client_update(self.site_id, parameters, self.train_config, config.get("server_round", 0),
                                 self.data_root, self.output_dir)

        def evaluate(self, parameters, config):
            _, _, metrics = client_update(self.site_id, parameters, {**self.train_config, "local_epochs": 0},
                                          config.get("server_round", 0), self.data_root, self.output_dir)
            return metrics["validation_loss"], 1, metrics
except ImportError:
    FederatedNumPyClient = None


try:  # pragma: no cover - exercised only with a compatible Flower install
    from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp

    app = ClientApp()

    @app.train()
    def train(msg: Message, context: Context) -> Message:
        site_id = _trusted_site_id(context)
        node_config = getattr(context, "node_config", {}) or {}
        run_config = getattr(context, "run_config", {}) or {}
        config_record = msg.content.get("config", ConfigRecord({}))
        mode = str(config_record.get("mode", run_config.get("mode", "synthetic")))
        round_id = int(config_record.get("server-round", config_record.get("round", run_config.get("round", 0))))
        arrays = msg.content["arrays"].to_numpy_ndarrays()

        if mode == "synthetic":
            data_root = Path(node_config.get("data-root", run_config.get("data-root", "data"))).resolve()
            output_root = Path(node_config.get("output-root", run_config.get("output-root", "outputs"))).resolve()
            updated, num_examples, metrics = client_update(
                site_id, arrays, dict(run_config), round_id, data_root, output_root,
                int(run_config.get("seed", 42)),
            )
        elif mode == "deepvariant_fedprox":
            from .deepvariant_federated.client import run_deepvariant_fedprox_client

            site_config_path = node_config.get("deepvariant-site-config")
            if not site_config_path:
                raise ContractError("DeepVariant site controller configuration must be provided locally")
            updated, num_examples, metrics = run_deepvariant_fedprox_client(
                arrays, dict(config_record), trusted_site_id=_trusted_site_name(context),
                site_config_path=site_config_path,
            )
        else:
            raise ContractError(f"unsupported Flower client mode: {mode}")

        scalar_metrics = {key: value for key, value in metrics.items()
                          if isinstance(value, (str, bool, int, float))}
        scalar_metrics["num-examples"] = int(num_examples)
        metric_record = MetricRecord(scalar_metrics)
        return Message(content=RecordDict({"arrays": ArrayRecord(updated), "metrics": metric_record}), reply_to=msg)
except ImportError:
    app = None
