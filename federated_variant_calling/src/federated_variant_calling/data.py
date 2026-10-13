from __future__ import annotations

from pathlib import Path
import json
import numpy as np


def _root() -> Path:
    # Package source is .../federated_variant_calling/src/...; data is project-local.
    return Path(__file__).resolve().parents[3]


def site_path(site_id: int, data_root: str | Path | None = None) -> Path:
    site_id = int(site_id)
    if site_id < 0:
        raise ValueError("site_id must be non-negative")
    return Path(data_root or _root() / "data") / f"site_{site_id}"


def generate_synthetic_data(num_clients=5, samples_per_site=1000, num_features=20,
                            seed=42, data_root=None) -> None:
    root = Path(data_root or _root() / "data")
    for site in range(num_clients):
        rng = np.random.default_rng(seed + site)
        balance = (0.5, 0.7, 0.3, 0.6, 0.4)[site % 5]
        y = (rng.random(samples_per_site) >= balance).astype(np.float32)
        shift = (site - 1) * 0.35
        X = rng.normal(shift, 1.0, (samples_per_site, num_features)).astype(np.float32)
        X += (2 * y - 1)[:, None] * rng.normal(0.25, 0.05, (samples_per_site, num_features)).astype(np.float32)
        split = int(samples_per_site * 0.8)
        path = root / f"site_{site}"
        path.mkdir(parents=True, exist_ok=True)
        np.savez(path / "train.npz", X=X[:split], y=y[:split])
        np.savez(path / "test.npz", X=X[split:], y=y[split:])
        (path / "metadata.json").write_text(json.dumps({"site_id": site, "num_features": num_features}))


def load_site_data(site_id: int, data_root=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load only the explicitly requested site's train/test files."""
    path = site_path(site_id, data_root)
    train_file, test_file = path / "train.npz", path / "test.npz"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(f"missing synthetic data for site {site_id}: {path}")
    with np.load(train_file) as train, np.load(test_file) as test:
        return {"train": (train["X"].copy(), train["y"].copy()),
                "test": (test["X"].copy(), test["y"].copy())}
