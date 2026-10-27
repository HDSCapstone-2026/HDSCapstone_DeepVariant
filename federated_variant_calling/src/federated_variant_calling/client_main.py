"""Command line entry point for one site-local Flower client."""

from __future__ import annotations

import argparse
from pathlib import Path

from .deepvariant_federated.flower_client import start_deepvariant_fedprox_client
from .schemas import SILO_IDS, ContractError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address", required=True)
    parser.add_argument("--site-id", required=True, choices=SILO_IDS)
    parser.add_argument("--site-config", required=True, type=Path)
    parser.add_argument("--root-certificates", type=Path)
    args = parser.parse_args()
    site_config = args.site_config.expanduser().resolve(strict=True)
    if not args.server_address.strip():
        raise ContractError("server-address must be non-empty")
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
