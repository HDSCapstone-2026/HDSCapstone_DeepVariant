from __future__ import annotations
import random, time
import numpy as np
import torch
from .adapters import ToyModelAdapter
from .data import load_site_data
from .metrics import CLIENT_FIELDS, append_csv, now

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def client_update(site_id, parameters, train_config, round_num, data_root=None, output_dir=None, seed=42):
    data = load_site_data(site_id, data_root)
    adapter = ToyModelAdapter(data["train"][0].shape[1], seed=seed + int(site_id))
    if parameters is not None: adapter.set_parameters(parameters)
    started = time.perf_counter()
    result = dict(adapter.train(data["train"], train_config)); result.update(adapter.evaluate(data["test"]))
    result.update({"timestamp": now(), "round": round_num, "site_id": int(site_id), "num_train_samples": len(data["train"][0]), "num_validation_samples": len(data["test"][0]), "training_time_seconds": time.perf_counter() - started})
    if output_dir: append_csv(output_dir / "clients" / f"site_{site_id}_metrics.csv", result, CLIENT_FIELDS)
    approved = {k: float(v) for k, v in result.items() if k in {"train_loss", "validation_loss", "accuracy", "precision", "recall", "f1"}}
    approved["site_id"] = int(site_id)
    return adapter.get_parameters(), len(data["train"][0]), approved

def weighted_fedavg(updates):
    if not updates: raise ValueError("at least one update is required")
    total = sum(int(n) for _, n, _ in updates)
    return [sum(np.asarray(params[i]) * int(n) for params, n, _ in updates) / total for i in range(len(updates[0][0]))]

def aggregate_metrics(updates):
    total = sum(int(n) for _, n, _ in updates)
    return {key: sum(float(m[key]) * int(n) for _, n, m in updates) / total for key in ("validation_loss", "accuracy", "precision", "recall", "f1")}
