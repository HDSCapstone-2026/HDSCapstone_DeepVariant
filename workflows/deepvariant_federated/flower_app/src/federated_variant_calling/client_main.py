"""Command line entry point for one site-local Flower client."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from .deepvariant_federated.config import load_federated_config
from .deepvariant_federated.flower_client import start_deepvariant_fedprox_client
from .schemas import ContractError, validate_client_id


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address", required=True)
    parser.add_argument("--site-id", required=True)
    parser.add_argument("--site-config", required=True, type=Path)
    parser.add_argument("--root-certificates", type=Path)
    args = parser.parse_args()
    site_config = args.site_config.expanduser().resolve(strict=True)
    if not args.server_address.strip():
        raise ContractError("server-address must be non-empty")
    site_config_data = yaml.safe_load(site_config.read_text(encoding="utf-8"))
    if not isinstance(site_config_data, dict) or not isinstance(site_config_data.get("federation_config"), str):
        raise ContractError("site config must identify its federation config")
    federation_config_path = Path(site_config_data["federation_config"]).expanduser().resolve(strict=True)
    federation_config = load_federated_config(federation_config_path)
    configured_sites = federation_config["federation"]["sites"]
    validate_client_id(args.site_id, "site id", allowed_ids=configured_sites)
    if (isinstance(site_config_data, dict)
            and site_config_data.get("allow_unisolated_cannon_smoke") is True):
        if os.environ.get("DVFED_CANNON_UNISOLATED_SMOKE") != "1":
            raise ContractError("Cannon single-host smoke requires DVFED_CANNON_UNISOLATED_SMOKE=1")
        if not args.server_address.startswith("127.0.0.1:"):
            raise ContractError("Cannon single-host smoke clients must connect to a loopback Flower server")
    certs = None
    if args.root_certificates:
        certs = args.root_certificates.expanduser().resolve(strict=True).read_bytes()
    start_deepvariant_fedprox_client(
        args.server_address, trusted_site_id=args.site_id,
        site_config_path=site_config, root_certificates=certs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
