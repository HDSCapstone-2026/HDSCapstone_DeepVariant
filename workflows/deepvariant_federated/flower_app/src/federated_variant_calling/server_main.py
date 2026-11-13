"""Stable CLI wrapper for the DeepVariant FedProx server."""

from .deepvariant_federated.server import main


if __name__ == "__main__":
    raise SystemExit(main())
