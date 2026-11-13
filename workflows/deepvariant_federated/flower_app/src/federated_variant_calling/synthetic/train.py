"""Synthetic client training facade kept separate from workflow execution."""

from __future__ import annotations

from typing import Any

from ..train import client_update


def train_client(
    site_id: int,
    parameters: list[Any],
    train_config: dict[str, Any],
    round_id: int,
    data_root: str,
    output_dir: str | None = None,
    seed: int = 42,
):
    return client_update(site_id, parameters, train_config, round_id, data_root, output_dir, seed)

