from __future__ import annotations
import json, platform, time
from pathlib import Path
from .adapters import ToyModelAdapter
from .data import load_site_data
from .metrics import append_csv
from .train import aggregate_metrics, client_update, set_seed, weighted_fedavg

def build_fedavg_strategy(config):
    """Return Flower's production FedAvg strategy when Flower is installed."""
    from flwr.server.strategy import FedAvg
    fed = config["federation"]
    return FedAvg(fraction_fit=fed["fraction_fit"], fraction_evaluate=fed["fraction_evaluate"],
                  min_available_clients=fed["min_available_clients"])

def run_federated(config, data_root=None, output_dir=None):
    output_dir = Path(output_dir or config.get("output", {}).get("directory", "outputs")); fed, training, data_cfg = config["federation"], config["training"], config["data"]
    set_seed(config["experiment"]["seed"]); sample = load_site_data(0, data_root); adapter = ToyModelAdapter(sample["train"][0].shape[1], config["experiment"]["seed"]); parameters = adapter.get_parameters(); rows = []; started_all = time.perf_counter()
    print(f"Flower Federated Test\nClients: {fed['num_clients']}\nRounds: {fed['num_rounds']}\nStrategy: FedAvg")
    for round_num in range(1, fed["num_rounds"] + 1):
        started = time.perf_counter(); updates = []; print(f"\nRound {round_num}")
        for site_id in range(fed["num_clients"]):
            update = client_update(site_id, parameters, {**training, "num_features": data_cfg["num_features"]}, round_num, data_root, output_dir, config["experiment"]["seed"]); updates.append(update); print(f"  Site {site_id}: {update[1]} examples")
        parameters = weighted_fedavg(updates); metrics = aggregate_metrics(updates); row = {"round": round_num, "participating_clients": fed["num_clients"], "aggregated_loss": metrics["validation_loss"], "aggregated_accuracy": metrics["accuracy"], "aggregated_f1": metrics["f1"], "round_time_seconds": time.perf_counter()-started}; append_csv(output_dir / "rounds" / "global_metrics.csv", row, list(row)); rows.append(row); print(f"  Aggregating updates...\n  Global F1: {metrics['f1']:.3f}")
    final = rows[-1]; summary = {"experiment": config["experiment"]["name"], "clients": fed["num_clients"], "rounds": fed["num_rounds"], "strategy": "FedAvg", "completed": True, "final_metrics": {"accuracy": final["aggregated_accuracy"], "precision": metrics["precision"], "recall": metrics["recall"], "f1": final["aggregated_f1"]}, "total_runtime_seconds": time.perf_counter()-started_all, "flower_version": _version("flwr"), "pytorch_version": _version("torch"), "python_version": platform.python_version(), "random_seed": config["experiment"]["seed"]}
    (output_dir / "summary").mkdir(parents=True, exist_ok=True); (output_dir / "summary" / "experiment_summary.json").write_text(json.dumps(summary, indent=2)); print(f"\nFederated training completed.\nFinal global F1: {final['aggregated_f1']:.3f}\nRaw datasets exchanged: NO"); return summary

def _version(module):
    try: return __import__(module).__version__
    except Exception: return "not-installed"
