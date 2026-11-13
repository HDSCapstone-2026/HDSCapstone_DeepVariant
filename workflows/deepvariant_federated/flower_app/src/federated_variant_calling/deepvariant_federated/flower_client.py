"""Flower legacy NumPyClient transport for the DeepVariant domain client."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..schemas import ContractError
from .client import run_deepvariant_fedprox_client


try:  # pragma: no cover - requires the deployment Flower dependency
    from flwr.client import NumPyClient

    class DeepVariantFedProxNumPyClient(NumPyClient):
        """Site-local DeepVariant client for Flower's server/client API."""

        def __init__(self, trusted_site_id: str, site_config_path: str | Path):
            self.trusted_site_id = trusted_site_id
            self.site_config_path = str(Path(site_config_path).expanduser().resolve(strict=True))

        def get_parameters(self, config):
            raise ContractError("server must initialize from a validated global checkpoint bundle")

        def fit(self, parameters, config):
            return run_deepvariant_fedprox_client(
                [np.asarray(value) for value in parameters], dict(config),
                trusted_site_id=self.trusted_site_id, site_config_path=self.site_config_path,
            )

        def evaluate(self, parameters, config):
            raise ContractError("client-side Flower evaluation is disabled; global models use server hap.py")
except ImportError:
    DeepVariantFedProxNumPyClient = None


def start_deepvariant_fedprox_client(
    server_address: str,
    *,
    trusted_site_id: str,
    site_config_path: str | Path,
    root_certificates: bytes | None = None,
):
    """Start one site Flower client without disclosing local filesystem paths."""
    try:
        from flwr.client import start_client
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise ContractError("Flower is required to start a DeepVariant client") from exc
    if DeepVariantFedProxNumPyClient is None:
        raise ContractError("installed Flower does not provide its NumPyClient compatibility API")
    client = DeepVariantFedProxNumPyClient(trusted_site_id, site_config_path)
    options = {"server_address": server_address, "client": client.to_client()}
    if root_certificates is not None:
        options["root_certificates"] = root_certificates
    return start_client(**options)
