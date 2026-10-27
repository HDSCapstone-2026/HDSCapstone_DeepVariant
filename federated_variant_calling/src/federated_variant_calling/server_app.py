"""Flower server boundary and deterministic offline FedAvg acceptance runner."""

from __future__ import annotations

import json
import platform
from pathlib import Path
import time
from typing import Any

import numpy as np

from .adapters import ToyModelAdapter
from .checkpoint import CheckpointStore, parameter_delta_norm, validate_parameters
from .data import load_site_data
from .metrics import append_csv
from .monitoring.events import EventLogger, utc_now
from .train import aggregate_metrics, client_update, set_seed, weighted_fedavg


def build_fedavg_strategy(config):
    """Build the legacy strategy for callers that explicitly need it."""
    from flwr.server.strategy import FedAvg

    federation = config["federation"]
    minimum = federation.get("minimum_participants", federation.get("min_available_clients", 5))
    return FedAvg(
        fraction_fit=federation.get("fraction_fit", 1.0),
        fraction_evaluate=federation.get("fraction_evaluate", 1.0),
        min_available_clients=minimum,
    )


def _version(module: str) -> str:
    try:
        return __import__(module).__version__
    except Exception:
        return "not-installed"


def _settings(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
    experiment = config.get("experiment", {})
    federation = config.get("federation", {})
    data_cfg = config.get("data", {})
    silo_names = list(federation.get("silos", []))
    if not silo_names:
        silo_names = [f"SITE_{i}" for i in range(int(federation.get("num_clients", 5)))]
    federation = {**federation, "num_clients": len(silo_names),
                  "num_rounds": int(federation.get("num_rounds", federation.get("rounds", 3)))}
    experiment = {"name": experiment.get("name", experiment.get("experiment_id", "flower_synthetic_smoke")),
                  "experiment_id": experiment.get("experiment_id", experiment.get("name", "flower_synthetic_smoke")),
                  "seed": int(experiment.get("seed", 42))}
    return experiment, federation, data_cfg, silo_names


def run_federated(config, data_root=None, output_dir=None):
    """Run synthetic FedAvg with strict all-client validation and checkpoints."""
    experiment, federation, data_cfg, silo_names = _settings(config)
    output_dir = Path(output_dir or config.get("storage", {}).get("root") or config.get("output", {}).get("directory", "outputs"))
    data_root = Path(data_root or Path(__file__).resolve().parents[3] / "data")
    required_clients = federation["num_clients"]
    if required_clients < 1:
        raise ValueError("at least one logical silo is required")

    set_seed(experiment["seed"])
    sample = load_site_data(0, data_root)
    adapter = ToyModelAdapter(sample["train"][0].shape[1], experiment["seed"])
    initial_parameters = adapter.get_parameters()
    _, schema = validate_parameters(initial_parameters)
    store = CheckpointStore(output_dir, experiment["experiment_id"])
    logger = EventLogger(output_dir / "server" / "rounds.jsonl", experiment["experiment_id"], experiment["experiment_id"])
    output_dir.mkdir(parents=True, exist_ok=True)

    latest = store.load_latest()
    if latest is None:
        parameters = initial_parameters
        initial_metadata = store.commit(
            0, parameters, [], {}, run_id=experiment["experiment_id"], started_at=utc_now(), committed_at=utc_now(),
            extra={"model_delta_norm": 0.0, "aggregation_weights": {}, "initial": True},
        )
        logger.emit("checkpoint_validated", round_id=0, checkpoint_path=initial_metadata["checkpoint_path"],
                    schema_hash=initial_metadata["schema_hash"])
        logger.emit("checkpoint_committed", round_id=0, checkpoint_path=initial_metadata["checkpoint_path"],
                    checkpoint_sha256=initial_metadata["checkpoint_sha256"])
        start_round = 1
    else:
        parameters = latest.parameters
        _, _ = validate_parameters(parameters, schema)
        start_round = latest.round_id + 1

    rounds = federation["num_rounds"]
    if start_round > rounds:
        existing_summary = output_dir / "summary" / "experiment_summary.json"
        if existing_summary.is_file():
            return json.loads(existing_summary.read_text())
        raise ValueError("all requested rounds are already committed but no summary exists")
    rows: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    training_config = {**config.get("training", {}), "num_features": data_cfg.get("num_features", 20)}
    print(f"Flower Federated Test\nClients: {required_clients}\nRounds: {rounds}\nStrategy: FedAvg")
    for round_id in range(start_round, rounds + 1):
        started = time.perf_counter()
        logger.emit("round_started", round_id=round_id, silo_ids=silo_names)
        updates = []
        accepted = []
        example_counts: dict[str, int] = {}
        try:
            for site_id, silo_id in enumerate(silo_names):
                logger.emit("client_selected", silo_id=silo_id, round_id=round_id, attempt_id="attempt_001")
                updated, num_examples, metrics = client_update(
                    site_id, parameters, training_config, round_id, data_root, output_dir, experiment["seed"]
                )
                if int(metrics.get("round", round_id)) != round_id:
                    raise ValueError(f"stale update from {silo_id}")
                if int(num_examples) <= 0:
                    raise ValueError(f"zero examples from {silo_id}")
                checked, _ = validate_parameters(updated, schema)
                if silo_id in example_counts:
                    raise ValueError(f"duplicate update from {silo_id}")
                updates.append((checked, int(num_examples), metrics))
                accepted.append(silo_id)
                example_counts[silo_id] = int(num_examples)
                logger.emit("client_update_received", silo_id=silo_id, round_id=round_id,
                            attempt_id="attempt_001", num_examples=int(num_examples), metrics=metrics)
            if len(accepted) != required_clients or set(accepted) != set(silo_names):
                raise ValueError("round did not receive exactly one valid update from every silo")
            previous = parameters
            parameters = weighted_fedavg(updates, expected_schema=schema)
            _, _ = validate_parameters(parameters, schema)
            metrics = aggregate_metrics(updates)
            delta = parameter_delta_norm(previous, parameters)
        except Exception as exc:
            logger.emit("round_failed", round_id=round_id, accepted_clients=accepted,
                        error_class=type(exc).__name__, error=str(exc), duration=time.perf_counter() - started)
            raise

        committed_at = utc_now()
        metadata = store.commit(
            round_id, parameters, accepted, example_counts, run_id=experiment["experiment_id"],
            started_at=committed_at, committed_at=committed_at,
            extra={"model_delta_norm": delta, "aggregation_weights": example_counts,
                   "num_examples_total": sum(example_counts.values())},
        )
        logger.emit("checkpoint_validated", round_id=round_id, checkpoint_path=metadata["checkpoint_path"],
                    schema_hash=metadata["schema_hash"])
        logger.emit("checkpoint_committed", round_id=round_id, checkpoint_path=metadata["checkpoint_path"],
                    checkpoint_sha256=metadata["checkpoint_sha256"])
        row = {"round": round_id, "participating_clients": required_clients,
               "aggregated_loss": metrics["validation_loss"], "aggregated_accuracy": metrics["accuracy"],
               "aggregated_precision": metrics["precision"], "aggregated_recall": metrics["recall"],
               "aggregated_f1": metrics["f1"], "num_examples": sum(example_counts.values()),
               "model_delta_norm": delta, "round_time_seconds": time.perf_counter() - started}
        append_csv(output_dir / "rounds" / "global_metrics.csv", row, list(row))
        rows.append(row)
        logger.emit("round_committed", round_id=round_id, accepted_clients=accepted,
                    aggregation_weights=example_counts, model_delta_norm=delta,
                    duration=row["round_time_seconds"])
        print(f"Round {round_id}: global F1={metrics['f1']:.3f}")

    final = rows[-1] if rows else {"aggregated_accuracy": None, "aggregated_f1": None}
    summary = {
        "experiment": experiment["name"], "experiment_id": experiment["experiment_id"],
        "clients": required_clients, "silos": silo_names, "rounds": rounds, "strategy": "FedAvg",
        "completed": True, "checkpoint_schema_hash": schema["hash"],
        "final_metrics": {"accuracy": final["aggregated_accuracy"], "precision": final.get("aggregated_precision"),
                          "recall": final.get("aggregated_recall"), "f1": final["aggregated_f1"]},
        "total_runtime_seconds": time.perf_counter() - started_all,
        "flower_version": _version("flwr"), "pytorch_version": _version("torch"),
        "python_version": platform.python_version(), "random_seed": experiment["seed"],
        "checkpoint_root": str(store.root),
    }
    (output_dir / "summary").mkdir(parents=True, exist_ok=True)
    (output_dir / "summary" / "experiment_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Federated training completed.")
    return summary


# The modern Flower Message API entry point is optional until dependencies are
# installed.  The strict offline function above supplies the deterministic
# acceptance path used in CI and on login nodes.
try:  # pragma: no cover - exercised only with a compatible Flower install
    from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
    from flwr.serverapp import Grid, ServerApp
    from flwr.serverapp.strategy import FedAvg

    class StrictFedAvg(FedAvg):
        def __init__(self, *args, checkpoint_store=None, event_logger=None, run_id="flower_run", **kwargs):
            super().__init__(*args, **kwargs)
            self.checkpoint_store = checkpoint_store
            self.event_logger = event_logger
            self.run_id = run_id

        def aggregate_train(self, server_round, replies):
            replies = list(replies)
            if len(replies) != 5:
                raise RuntimeError(f"expected five client updates, received {len(replies)}")
            node_ids = [str(reply.metadata.src_node_id) for reply in replies]
            if len(node_ids) != len(set(node_ids)):
                raise RuntimeError("duplicate client update")
            result = super().aggregate_train(server_round, replies)
            if result is None or result[0] is None:
                raise RuntimeError("Flower returned no aggregate")
            if self.checkpoint_store is not None:
                arrays, _ = result
                counts = {}
                for reply, node_id in zip(replies, node_ids):
                    metrics = reply.content.get("metrics", {})
                    count = int(metrics.get("num-examples", 0))
                    if count <= 0:
                        raise RuntimeError(f"invalid num-examples from {node_id}")
                    counts[node_id] = count
                metadata = self.checkpoint_store.commit(
                    int(server_round), arrays.to_numpy_ndarrays(), node_ids, counts,
                    run_id=self.run_id, started_at=utc_now(), committed_at=utc_now(),
                )
                if self.event_logger:
                    self.event_logger.emit("checkpoint_committed", round_id=int(server_round),
                                           checkpoint_path=metadata["checkpoint_path"],
                                           checkpoint_sha256=metadata["checkpoint_sha256"])
            return result

    class DeepVariantStrictFedAvg(FedAvg):
        """All-configured-silo FedAvg with checkpoint and lineage checks."""

        def __init__(self, *, tensor_names, architecture_hash, expected_silos,
                     expected_schema, output_root, round_offset, parent_checkpoint_id, event_logger, run_id, **kwargs):
            super().__init__(weighted_by_key="num-examples", **kwargs)
            self.tensor_names = tuple(tensor_names)
            self.architecture_hash = architecture_hash
            self.expected_schema = expected_schema
            self.expected_silos = tuple(expected_silos)
            self.output_root = Path(output_root)
            self.round_offset = int(round_offset)
            self.parent_checkpoint_id = str(parent_checkpoint_id)
            self.event_logger = event_logger
            self.run_id = run_id

        def aggregate_train(self, server_round, replies):
            from .deepvariant_checkpoint import commit_global_bundle

            replies = list(replies)
            if len(replies) != len(self.expected_silos):
                raise RuntimeError(
                    f"DeepVariant round requires {len(self.expected_silos)} updates; received {len(replies)}"
                )
            actual_round = int(server_round) + self.round_offset
            seen = set()
            example_counts = {}
            for reply in replies:
                if not reply.has_content():
                    raise RuntimeError(
                        "DeepVariant client reply has no content; refusing to aggregate or commit the round "
                        f"(node_id={reply.metadata.src_node_id})"
                    )
                metrics = reply.content.get("metrics", {})
                identity = reply.content.get("client-metadata", {})
                silo_id = str(identity.get("silo-id", ""))
                if silo_id not in self.expected_silos:
                    raise RuntimeError(f"unregistered silo identity in update: {silo_id!r}")
                if silo_id in seen:
                    raise RuntimeError(f"duplicate DeepVariant update from silo {silo_id}")
                if int(identity.get("round-id", -1)) != actual_round:
                    raise RuntimeError(f"stale or misbound update from silo {silo_id}")
                if str(identity.get("parent-checkpoint-id", "")) != self.parent_checkpoint_id:
                    raise RuntimeError(f"stale parent checkpoint update from silo {silo_id}")
                count = int(metrics.get("num-examples", 0))
                if count <= 0:
                    raise RuntimeError(f"invalid training-example count from silo {silo_id}")
                seen.add(silo_id)
                example_counts[silo_id] = count
            if seen != set(self.expected_silos):
                raise RuntimeError("DeepVariant round did not receive exactly the configured silos")

            result = super().aggregate_train(server_round, replies)
            if result is None or result[0] is None:
                raise RuntimeError("Flower returned no DeepVariant aggregate")
            arrays_record, aggregate_metrics = result
            arrays = arrays_record.to_numpy_ndarrays()
            checked, schema = validate_parameters(
                arrays, expected_schema=self.expected_schema, names=self.tensor_names
            )
            checkpoint_id = f"global_round_{actual_round:04d}"
            metadata = commit_global_bundle(
                self.output_root,
                actual_round,
                self.tensor_names,
                checked,
                parent_checkpoint_id=self.parent_checkpoint_id,
                participant_ids=self.expected_silos,
                example_counts=example_counts,
                metadata={
                    "run_id": self.run_id,
                    "architecture_hash": self.architecture_hash,
                    "tensor_schema_hash": schema["hash"],
                    "aggregation": "fedavg_by_training_example_count",
                },
            )
            if self.event_logger:
                self.event_logger.emit(
                    "deepvariant_global_checkpoint_committed",
                    round_id=actual_round,
                    checkpoint_id=checkpoint_id,
                    parent_checkpoint_id=self.parent_checkpoint_id,
                    participants=list(self.expected_silos),
                    example_counts=example_counts,
                    checkpoint_sha256=metadata["parameters_sha256"],
                )
            self.parent_checkpoint_id = checkpoint_id
            return result

    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context):
        run_config = dict(context.run_config)
        deployment_config_path = __import__("os").environ.get("DEEPVARIANT_FEDERATED_CONFIG")
        if deployment_config_path:
            import yaml

            deployment_config = yaml.safe_load(Path(deployment_config_path).read_text()) or {}
            run_config = {**deployment_config, **run_config}
        if str(run_config.get("mode", "synthetic")) == "deepvariant":
            from .deepvariant_checkpoint import (
                commit_global_bundle,
                load_latest_global_bundle,
                load_tensor_policy,
                ordered_tensor_names,
                read_parameter_bundle,
            )

            experiment_id = str(run_config.get("experiment_id", "deepvariant_federated"))
            output_root = Path(run_config.get("storage_root", "outputs/deepvariant_federated"))
            policy = load_tensor_policy(run_config["tensor_policy"])
            tensor_names = ordered_tensor_names(policy)
            initial_arrays, initial_metadata = read_parameter_bundle(
                run_config["initial_bundle"],
                expected_tensor_names=tensor_names,
                expected_architecture_hash=policy["architecture_hash"],
            )
            latest = load_latest_global_bundle(
                output_root,
                tensor_names=tensor_names,
                architecture_hash=policy["architecture_hash"],
            )
            if latest is None:
                initial_round = int(initial_metadata.get("round_id", 0))
                initial_committed = commit_global_bundle(
                    output_root,
                    initial_round,
                    tensor_names,
                    initial_arrays,
                    parent_checkpoint_id="round_zero_pretrained",
                    participant_ids=[],
                    example_counts={},
                    metadata={
                        **{key: value for key, value in policy.items() if key != "shared_tensors"},
                        "initial": True,
                        "run_id": experiment_id,
                    },
                )
                parent_id = str(initial_committed["checkpoint_id"])
                round_offset = initial_round
                starting_arrays = initial_arrays
            else:
                starting_arrays, latest_metadata = latest
                parent_id = str(latest_metadata["checkpoint_id"])
                round_offset = int(latest_metadata["round_id"])
            logger = EventLogger(output_root / "server" / "rounds.jsonl", experiment_id, experiment_id)
            silos = list(run_config.get("silos", []))
            reduced_smoke = run_config.get("allow_reduced_federation_smoke", False)
            if isinstance(reduced_smoke, str):
                reduced_smoke = reduced_smoke.strip().lower() == "true"
            required_silo_count = 4 if reduced_smoke else 5
            if len(silos) != required_silo_count or len(set(silos)) != required_silo_count:
                if reduced_smoke:
                    raise ValueError(
                        "reduced-federation smoke mode requires exactly four unique configured silo IDs"
                    )
                raise ValueError("DeepVariant E2E pilot requires five unique configured silo IDs")
            minimum_nodes = len(silos) if reduced_smoke else 5
            strategy = DeepVariantStrictFedAvg(
                tensor_names=tensor_names,
                architecture_hash=policy["architecture_hash"],
                expected_schema=validate_parameters(
                    starting_arrays, names=tensor_names
                )[1],
                expected_silos=silos,
                output_root=output_root,
                round_offset=round_offset,
                parent_checkpoint_id=parent_id,
                event_logger=logger,
                run_id=experiment_id,
                fraction_train=1.0,
                fraction_evaluate=0.0,
                min_train_nodes=minimum_nodes,
                min_evaluate_nodes=0,
                min_available_nodes=minimum_nodes,
            )
            # Keep Flower's reply-wait timeout separate from the client-side
            # Nextflow timeout. A deployment can set this to null for a
            # recovery smoke that must wait for every selected silo reply.
            reply_timeout = run_config.get("flower_reply_timeout_seconds", 3600)
            if reply_timeout is not None:
                reply_timeout = float(reply_timeout)
                if reply_timeout <= 0:
                    raise ValueError("flower_reply_timeout_seconds must be positive or null")
            return strategy.start(
                grid=grid,
                initial_arrays=ArrayRecord(starting_arrays),
                num_rounds=int(run_config.get("num-server-rounds", run_config.get("rounds", 1))),
                timeout=reply_timeout,
                train_config=ConfigRecord({
                    "mode": "deepvariant",
                    "round-offset": round_offset,
                }),
            )

        from .synthetic.model import initial_parameters
        experiment_id = str(run_config.get("experiment_id", "flower_message_api"))
        store = CheckpointStore(run_config.get("storage_root", "outputs/flower_message_api"), experiment_id)
        initial = initial_parameters()
        if store.load_latest() is None:
            store.commit(0, initial, [], {}, run_id=experiment_id, started_at=utc_now(), committed_at=utc_now(),
                         extra={"initial": True})
        logger = EventLogger(Path(store.root).parent / "server" / "rounds.jsonl", experiment_id, experiment_id)
        strategy = StrictFedAvg(fraction_train=1.0, fraction_evaluate=1.0,
                                min_train_nodes=5, min_evaluate_nodes=5, min_available_nodes=5,
                                checkpoint_store=store, event_logger=logger, run_id=experiment_id)
        return strategy.start(grid=grid, initial_arrays=ArrayRecord(initial),
                             num_rounds=int(run_config.get("rounds", 3)),
                             train_config=ConfigRecord({"mode": "synthetic"}))
except ImportError:  # Flower is optional for source-level checks.
    app = None
