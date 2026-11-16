"""Strict Flower server strategy for DeepVariant FedProx rounds."""

from __future__ import annotations

import json
import os
import re

import numpy as np

from ..schemas import ContractError


def person_count_weighted_mean(client_updates):
    """Return a tensor mean weighted by distinct training people per client.

    ``client_updates`` is a sequence of ``(site_id, training_people, tensors)``.
    Generated examples intentionally are not an input to this function.
    """
    updates = list(client_updates)
    if not updates:
        raise ContractError("person-count aggregation requires at least one client update")
    sites = [entry[0] for entry in updates]
    if any(not isinstance(site, str) or not site for site in sites) or len(set(sites)) != len(sites):
        raise ContractError("person-count aggregation requires unique site IDs")
    counts = [entry[1] for entry in updates]
    if any(not isinstance(count, int) or isinstance(count, bool) or count <= 0 for count in counts):
        raise ContractError("person-count aggregation requires positive integer client counts")
    tensor_lists = [entry[2] for entry in updates]
    if not tensor_lists[0] or any(len(tensors) != len(tensor_lists[0]) for tensors in tensor_lists):
        raise ContractError("client update tensor lists must have one shared nonempty schema")
    reference = [np.asarray(value) for value in tensor_lists[0]]
    if any(value.dtype.kind != "f" or not np.isfinite(value).all() for value in reference):
        raise ContractError("client update contains invalid floating-point tensors")
    total = sum(counts)
    weights = {site: count / total for site, count in zip(sites, counts)}
    aggregate = [np.zeros_like(value) for value in reference]
    for tensors, count in zip(tensor_lists, counts):
        weight = count / total
        for index, raw in enumerate(tensors):
            value = np.asarray(raw)
            if (value.shape != reference[index].shape or value.dtype != reference[index].dtype
                    or value.dtype.kind != "f" or not np.isfinite(value).all()):
                raise ContractError("client updates do not match one finite tensor schema")
            aggregate[index] += value * weight
    return aggregate, weights


def build_fedprox_strategy(
    config,
    *,
    initial_parameters=None,
    initial_checkpoint_id: str,
    variable_schema,
    schema_hash: str,
    proxy_site_allowlist: dict[str, str],
    checkpoint_committer,
    checkpoint_evaluator=None,
    allow_untrusted_site_claims: bool = False,
    untrusted_identity_source: str = "single_host_smoke",
    round_offset: int = 0,
):
    """Build a guarded Flower FedAvg server strategy for FedProx clients.

    FedProx is the client objective. The server still computes the
    example-count-weighted parameter mean. Every client response must attest
    the active proximal objective, configured ``mu``, round-start model,
    ordered variable list, and schema hash. ``checkpoint_committer`` must
    atomically publish the next validated bundle before Flower receives it.
    ``proxy_site_allowlist`` binds server-observed ``ClientProxy.cid`` values
    to site IDs; client result metrics are checked against that binding and
    never establish identity themselves.

    This factory refuses the repository's current synthetic configuration and
    remains unavailable until both the DeepVariant checkpoint and proximal
    training-hook gates have been marked validated.
    """
    from .config import canonical_config_hash, validate_federated_config
    from .proximal import validate_mu
    from ..schemas import ContractError, validate_client_id

    config = validate_federated_config(config)
    if "client_objective_method" in config.get("federation", {}):
        return build_run1050_strategy(
            config,
            initial_parameters=initial_parameters,
            initial_checkpoint_id=initial_checkpoint_id,
            variable_schema=variable_schema,
            schema_hash=schema_hash,
            proxy_site_allowlist=proxy_site_allowlist,
            checkpoint_committer=checkpoint_committer,
            checkpoint_evaluator=checkpoint_evaluator,
            allow_untrusted_site_claims=allow_untrusted_site_claims,
            untrusted_identity_source=untrusted_identity_source,
            round_offset=round_offset,
        )
    config_hash = canonical_config_hash(config)
    federation = config.get("federation", {})
    training = config.get("training", {})
    checkpoint = config.get("checkpoint", {})
    if federation.get("strategy") != "fedprox" or federation.get("aggregation") != "weighted_mean":
        raise ContractError("FedProx strategy requires strategy=fedprox and aggregation=weighted_mean")
    if checkpoint.get("gate_status") != "validated":
        raise ContractError("DeepVariant checkpoint compatibility gate is not validated")
    if training.get("fedprox_hook_status") != "validated":
        raise ContractError("DeepVariant FedProx training hook is not validated")
    if not callable(checkpoint_committer):
        raise ContractError("checkpoint_committer must atomically publish a compatible global bundle")
    if not isinstance(initial_checkpoint_id, str) or not initial_checkpoint_id.strip():
        raise ContractError("initial_checkpoint_id must identify the model in initial_parameters")
    mu = validate_mu(federation.get("mu"))
    local_epochs = int(training.get("local_epochs", 0))
    learning_rate = float(training.get("learning_rate", 0))
    optimizer = str(training.get("optimizer", ""))
    batch_size = int(training.get("batch_size", 0))
    momentum = float(training.get("momentum", 0.0))
    use_ema = training.get("use_ema")
    ema_momentum = float(training.get("ema_momentum", 0.0))
    freeze_through = str(training.get("freeze_through", ""))
    tune_every_steps = int(training.get("tune_every_steps", 5000))
    if local_epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0 or not optimizer:
        raise ContractError("FedProx local training settings are incomplete")
    sites = tuple(federation.get("sites", federation.get("silos", ())))
    if not sites or len(sites) != len(set(sites)):
        raise ContractError("FedProx strategy requires unique configured site IDs")
    for site in sites:
        validate_client_id(site, "federation site", allowed_ids=sites)
    invalid_proxy_map = (
        not isinstance(proxy_site_allowlist, dict)
        or any(not isinstance(proxy_id, str) or not proxy_id.strip() for proxy_id in proxy_site_allowlist)
        or any(not isinstance(site_id, str) or site_id not in sites for site_id in proxy_site_allowlist.values())
        or len(set(proxy_site_allowlist.values())) != len(proxy_site_allowlist)
    )
    if (invalid_proxy_map or (allow_untrusted_site_claims and bool(proxy_site_allowlist))
            or (not allow_untrusted_site_claims and set(proxy_site_allowlist.values()) != set(sites))):
        raise ContractError("proxy_site_allowlist must bind exactly one Flower proxy identity to each configured site")
    if allow_untrusted_site_claims and proxy_site_allowlist:
        raise ContractError("dynamic single-host identity mode requires an empty proxy_site_allowlist")
    if untrusted_identity_source not in {"cannon_smoke", "brev_e2e", "single_host_smoke"}:
        raise ContractError("unsupported untrusted single-host identity source")
    min_clients = int(federation.get("min_clients", federation.get("minimum_participants", len(sites))))
    if min_clients < 1 or min_clients > len(sites):
        raise ContractError("invalid FedProx quorum")
    quorum_policy = federation.get("quorum_policy", "fail_round")
    if quorum_policy not in {"fail_round", "minimum_quorum"}:
        raise ContractError("invalid FedProx quorum policy")
    entries = list(variable_schema)
    names = tuple(entry.get("name") for entry in entries)
    if not entries or any(not name for name in names) or len(names) != len(set(names)):
        raise ContractError("variable_schema must contain unique ordered variable names")
    expected = {entry["name"]: {"shape": list(entry["shape"]), "dtype": str(entry["dtype"])} for entry in entries}
    trainable_schema_names = {
        entry.get("model_variable_name") for entry in entries
        if entry.get("variable_class") == "trainable_weight"
    }
    if not isinstance(schema_hash, str) or len(schema_hash) != 64 or any(char not in "0123456789abcdef" for char in schema_hash):
        raise ContractError("schema_hash must be a lowercase SHA-256 digest")
    round_state = {"next_round": 1, "checkpoint_id": initial_checkpoint_id}

    # Import Flower only after configuration and scientific gates pass, so the
    # checked-in example fails with the actionable gate status even in a
    # lightweight environment without Flower installed.
    try:
        from flwr.common import parameters_to_ndarrays
        from flwr.server.strategy import FedAvg
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise ContractError("Flower is required after the DeepVariant compatibility gates pass") from exc

    if initial_parameters is None:
        raise ContractError("initial_parameters from the validated round-1 bundle are required")
    initial_arrays = parameters_to_ndarrays(initial_parameters)
    if len(initial_arrays) != len(entries):
        raise ContractError("initial model tensor count does not match the checkpoint schema")
    for entry, array in zip(entries, initial_arrays):
        value = np.asarray(array)
        if (list(value.shape) != list(entry["shape"]) or str(value.dtype) != str(entry["dtype"])
                or value.dtype.kind != "f" or not np.isfinite(value).all()):
            raise ContractError(f"initial model tensor does not match the checkpoint schema: {entry['name']}")

    def fit_config(server_round: int):
        if server_round != round_state["next_round"]:
            raise ContractError(f"server requested round {server_round} while checkpoint state expects {round_state['next_round']}")
        return {
            "mode": "deepvariant_fedprox",
            "server_round": server_round,
            "experiment_id": config["experiment"]["id"],
            "config_hash": config_hash,
            "strategy": "FedProx",
            "fedprox_mu": mu,
            "fedprox_loss_active": True,
            "round_start_checkpoint_id": round_state["checkpoint_id"],
            "federated_schema_hash": schema_hash,
            "variable_names_json": json.dumps(names, separators=(",", ":")),
            "local_epochs": local_epochs,
            "optimizer": optimizer,
            "momentum": momentum,
            "use_ema": use_ema,
            "ema_momentum": ema_momentum,
            "freeze_through": freeze_through,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "tune_every_steps": tune_every_steps,
        }

    class StrictFedProx(FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            if failures and quorum_policy == "fail_round":
                raise ContractError(f"FedProx round {server_round} failed because one or more clients failed")
            if len(results) < min_clients:
                raise ContractError(f"FedProx round {server_round} quorum not met")
            if server_round != round_state["next_round"]:
                raise ContractError(f"cannot aggregate round {server_round}; checkpoint state expects {round_state['next_round']}")
            expected_start = round_state["checkpoint_id"]
            accepted_sites, counts, client_metrics = [], {}, []
            trainable_signature = None
            for proxy, fit_result in results:
                metrics = fit_result.metrics
                proxy_id = getattr(proxy, "cid", None)
                if not isinstance(proxy_id, str):
                    raise ContractError("Flower response has no proxy identity")
                site_id = proxy_site_allowlist.get(proxy_id)
                if site_id is None and allow_untrusted_site_claims and isinstance(proxy_id, str):
                    # Flower assigns legacy proxy IDs at connection time. In
                    # an explicitly opted-in single-host software smoke only,
                    # bind the first client claim to its connection ID and
                    # retain that mapping for later rounds. This is not a
                    # production or privacy-preserving identity check.
                    claimed_site = metrics.get("site_id")
                    if claimed_site not in sites or claimed_site in proxy_site_allowlist.values():
                        raise ContractError("invalid or duplicate site claim in unisolated single-host smoke mode")
                    site_id = str(claimed_site)
                    proxy_site_allowlist[proxy_id] = site_id
                if site_id is None:
                    raise ContractError("Flower response came from an unregistered proxy identity")
                if metrics.get("site_id") != site_id:
                    raise ContractError(f"proxy identity is registered to {site_id}, but response claimed {metrics.get('site_id')!r}")
                if site_id not in sites or site_id in accepted_sites:
                    raise ContractError("invalid or duplicate site update")
                if metrics.get("strategy") != "FedProx" or metrics.get("fedprox_loss_active") is not True:
                    raise ContractError(f"site {site_id} did not attest an active FedProx local objective")
                try:
                    reported_mu = float(metrics.get("fedprox_mu", -1))
                except (TypeError, ValueError):
                    reported_mu = -1.0
                if not np.isclose(reported_mu, mu, rtol=0.0, atol=1e-12):
                    raise ContractError(f"site {site_id} reported a different FedProx mu")
                if metrics.get("round_start_checkpoint_id") != expected_start:
                    raise ContractError(f"site {site_id} trained against the wrong round-start checkpoint")
                if metrics.get("federated_schema_hash") != schema_hash:
                    raise ContractError(f"site {site_id} returned an incompatible schema hash")
                if metrics.get("freeze_through") != freeze_through:
                    raise ContractError(f"site {site_id} used a different DeepVariant freeze policy")
                if json.loads(metrics.get("variable_names_json", "[]")) != list(names):
                    raise ContractError(f"site {site_id} returned a different variable ordering")
                count = int(fit_result.num_examples)
                if count <= 0 or int(metrics.get("eligible_examples", -1)) != count:
                    raise ContractError(f"site {site_id} returned an invalid eligible example count")
                if int(metrics.get("local_epochs", -1)) != local_epochs:
                    raise ContractError(f"site {site_id} used a different configured local epoch limit")
                completed_epochs = float(metrics.get("local_epochs_completed", 0.0))
                if not np.isfinite(completed_epochs) or not 0 < completed_epochs <= local_epochs:
                    raise ContractError(f"site {site_id} reported invalid completed epoch progress")
                if int(metrics.get("batch_size", -1)) != batch_size:
                    raise ContractError(f"site {site_id} trained with a different batch size")
                if int(metrics.get("local_steps", 0)) < 1:
                    raise ContractError(f"site {site_id} reported no local optimizer steps")
                if metrics.get("optimizer") != optimizer:
                    raise ContractError(f"site {site_id} used a different optimizer")
                try:
                    reported_momentum = float(metrics.get("momentum", -1))
                    reported_ema_momentum = float(metrics.get("ema_momentum", -1))
                except (TypeError, ValueError):
                    reported_momentum, reported_ema_momentum = -1.0, -1.0
                if (not np.isclose(reported_momentum, momentum, rtol=0.0, atol=1e-12)
                        or metrics.get("use_ema") is not use_ema
                        or not np.isclose(reported_ema_momentum, ema_momentum, rtol=0.0, atol=1e-12)):
                    raise ContractError(f"site {site_id} used different optimizer/EMA settings")
                try:
                    trainable_layer_count = int(metrics.get("trainable_layer_count", 0))
                    trainable_variable_count = int(metrics.get("trainable_variable_count", 0))
                except (TypeError, ValueError):
                    trainable_layer_count = trainable_variable_count = 0
                if trainable_layer_count < 1 or trainable_variable_count < 1:
                    raise ContractError(f"site {site_id} reported no trainable DeepVariant layers or variables")
                try:
                    trainable_layer_names = json.loads(metrics.get("trainable_layer_names_json", "[]"))
                    trainable_variable_names = json.loads(metrics.get("trainable_variable_names_json", "[]"))
                except (TypeError, json.JSONDecodeError) as exc:
                    raise ContractError(f"site {site_id} returned malformed freeze audit names") from exc
                if (not isinstance(trainable_layer_names, list) or not trainable_layer_names
                        or not all(isinstance(name, str) and name for name in trainable_layer_names)
                        or len(trainable_layer_names) != trainable_layer_count
                        or not isinstance(trainable_variable_names, list) or not trainable_variable_names
                        or not all(isinstance(name, str) and name for name in trainable_variable_names)
                        or len(trainable_variable_names) != trainable_variable_count
                        or len(set(trainable_variable_names)) != len(trainable_variable_names)
                        or not set(trainable_variable_names).issubset(trainable_schema_names)):
                    raise ContractError(f"site {site_id} returned an invalid freeze audit")
                signature = (tuple(trainable_layer_names), tuple(trainable_variable_names))
                if trainable_signature is None:
                    trainable_signature = signature
                elif signature != trainable_signature:
                    raise ContractError("clients trained different DeepVariant layer/variable sets")
                try:
                    reported_learning_rate = float(metrics.get("learning_rate", -1))
                    validation_loss = float(metrics["validation_loss"])
                    update_norm = float(metrics["update_norm"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ContractError(f"site {site_id} omitted required scalar training metrics") from exc
                training_metric_status = metrics.get("training_metric_status", "observed_during_training")
                if training_metric_status == "completed_checkpoint_resume_diagnostics_unavailable":
                    if (metrics.get("train_loss") is not None
                            or metrics.get("proximal_penalty_last_step") is not None
                            or not np.isclose(completed_epochs, local_epochs, rtol=0, atol=1e-9)):
                        raise ContractError(f"site {site_id} reported inconsistent completed-checkpoint metric recovery")
                    train_loss = proximal_penalty = None
                elif training_metric_status == "observed_during_training":
                    try:
                        train_loss = float(metrics["train_loss"])
                        proximal_penalty = float(metrics["proximal_penalty_last_step"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ContractError(f"site {site_id} omitted observed FedProx diagnostics") from exc
                    if not np.isfinite([train_loss, proximal_penalty]).all() or proximal_penalty < 0:
                        raise ContractError(f"site {site_id} returned invalid FedProx diagnostics")
                else:
                    raise ContractError(f"site {site_id} returned an unsupported training-metric status")
                if (not np.isclose(reported_learning_rate, learning_rate, rtol=0.0, atol=1e-15)
                        or not np.isfinite([validation_loss, update_norm]).all()
                        or (train_loss is not None and not np.isfinite(train_loss))
                        or update_norm < 0):
                    raise ContractError(f"site {site_id} returned invalid learning-rate or training metrics")
                arrays = parameters_to_ndarrays(fit_result.parameters)
                if len(arrays) != len(entries):
                    raise ContractError(f"site {site_id} returned the wrong number of tensors")
                for name, array in zip(names, arrays):
                    value = np.asarray(array)
                    if list(value.shape) != expected[name]["shape"] or str(value.dtype) != expected[name]["dtype"]:
                        raise ContractError(f"site {site_id} returned an incompatible tensor: {name}")
                    if value.dtype.kind != "f" or not np.isfinite(value).all():
                        raise ContractError(f"site {site_id} returned an invalid tensor: {name}")
                accepted_sites.append(site_id)
                counts[site_id] = count
                client_metrics.append({"site_id": site_id, "eligible_examples": count,
                                       "site_identity_source": (
                                           f"client_claim_unverified_{untrusted_identity_source}"
                                           if allow_untrusted_site_claims else "proxy_allowlist"
                                       ),
                                       "local_epochs": local_epochs, "local_steps": int(metrics["local_steps"]),
                                       "local_epochs_completed": completed_epochs,
                                       "optimizer": optimizer, "momentum": reported_momentum,
                                       "use_ema": use_ema, "ema_momentum": reported_ema_momentum,
                                       "freeze_through": freeze_through,
                                       "trainable_layer_count": trainable_layer_count,
                                       "trainable_layer_names": trainable_layer_names,
                                       "trainable_variable_count": trainable_variable_count,
                                       "trainable_variable_names": trainable_variable_names,
                                       "learning_rate": reported_learning_rate,
                                       "mu": mu, "round_start_checkpoint_id": expected_start,
                                       "train_loss": train_loss, "validation_loss": validation_loss,
                                       "proximal_penalty_last_step": proximal_penalty,
                                       "training_metric_status": training_metric_status,
                                       "update_norm": update_norm})
            if set(accepted_sites) - set(sites):
                raise ContractError("round accepted a site outside the configured federation")

            aggregated = super().aggregate_fit(server_round, results, failures)
            if aggregated is None or aggregated[0] is None:
                raise ContractError("Flower produced no FedProx aggregate")
            arrays = parameters_to_ndarrays(aggregated[0])
            committed = checkpoint_committer(server_round, arrays, accepted_sites, counts, {
                "strategy": "FedProx", "mu": mu, "round_start_checkpoint_id": expected_start,
                "schema_hash": schema_hash, "aggregation": "weighted_mean",
                "accepted_sites": accepted_sites, "aggregation_weights": counts,
                "client_metrics": client_metrics,
            })
            if (not isinstance(committed, dict) or not isinstance(committed.get("checkpoint_id"), str)
                    or not committed["checkpoint_id"].strip()
                    or not isinstance(committed.get("checkpoint_sha256"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", committed["checkpoint_sha256"])):
                raise ContractError("checkpoint_committer did not return a committed model ID and checksum")
            round_state["checkpoint_id"] = committed["checkpoint_id"]
            round_state["next_round"] = server_round + 1
            if checkpoint_evaluator is not None:
                final_round = int(federation.get("rounds", 0))
                if config.get("evaluation", {}).get("eval_every_round") or server_round == final_round:
                    checkpoint_evaluator(server_round, committed)
            metrics = dict(aggregated[1] or {})
            metrics.update({"strategy": "FedProx", "mu": mu, "accepted_sites": json.dumps(accepted_sites),
                            "aggregation_weights": json.dumps(counts, sort_keys=True),
                            "client_metrics": json.dumps(client_metrics, sort_keys=True),
                            "global_checkpoint_id": committed["checkpoint_id"],
                            "global_checkpoint_sha256": committed["checkpoint_sha256"]})
            return aggregated[0], metrics

    return StrictFedProx(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        accept_failures=(quorum_policy == "minimum_quorum"),
        on_fit_config_fn=fit_config,
        initial_parameters=initial_parameters,
    )


def build_run1050_strategy(
    config,
    *,
    initial_parameters,
    initial_checkpoint_id: str,
    variable_schema,
    schema_hash: str,
    proxy_site_allowlist: dict[str, str],
    checkpoint_committer,
    checkpoint_evaluator=None,
    allow_untrusted_site_claims: bool = False,
    untrusted_identity_source: str = "single_host_smoke",
    round_offset: int = 0,
):
    """Build the guarded RUN1050 FedAvg/FedProx strategy.

    Client loss and server aggregation are separate settings. Both methods use
    server-approved distinct-person counts for aggregation; Flower's
    ``num_examples`` remains generated-example accounting only.
    """
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
    from flwr.server.strategy import FedAvg
    from .config import canonical_config_hash, validate_federated_config
    from .proximal import validate_mu
    from ..schemas import ContractError

    config = validate_federated_config(config)
    federation = config["federation"]
    training = config["training"]
    objective = federation["client_objective_method"]
    sites = tuple(federation["sites"])
    expected_people = {str(site): int(count) for site, count in federation["expected_training_sample_counts"].items()}
    if set(expected_people) != set(sites):
        raise ContractError("server policy must define an expected training-person count for each client")
    if config["checkpoint"]["gate_status"] != "validated":
        raise ContractError("DeepVariant checkpoint compatibility gate is not validated")
    if training["fedprox_hook_status"] != "validated":
        raise ContractError("shared RUN1050 federated training/recovery hook gate is not validated")
    mu = validate_mu(federation["mu"]) if objective == "fedprox" else None
    if not callable(checkpoint_committer):
        raise ContractError("checkpoint_committer must atomically publish each compatible global bundle")
    invalid_proxy_map = (
        not isinstance(proxy_site_allowlist, dict)
        or any(not isinstance(proxy_id, str) or not proxy_id.strip() for proxy_id in proxy_site_allowlist)
        or any(not isinstance(site_id, str) or site_id not in sites for site_id in proxy_site_allowlist.values())
        or len(set(proxy_site_allowlist.values())) != len(proxy_site_allowlist)
    )
    if (invalid_proxy_map or (allow_untrusted_site_claims and bool(proxy_site_allowlist))
            or (not allow_untrusted_site_claims and set(proxy_site_allowlist.values()) != set(sites))):
        raise ContractError("proxy_site_allowlist must bind one Flower proxy identity to each configured site")
    if allow_untrusted_site_claims and (
        untrusted_identity_source != "containerized_single_vm_pilot"
        or os.environ.get("DVFED_RUN1050_CONTAINERIZED_PILOT") != "1"
        or config.get("execution", {}).get("profile") != "production"
        or config.get("experiment", {}).get("id") != "wes_deepvariant_run1050_v1"
    ):
        raise ContractError("claim-based RUN1050 identity is reserved for the explicitly marked containerized single-VM pilot")

    entries = list(variable_schema)
    names = tuple(entry.get("name") for entry in entries)
    if not entries or any(not name for name in names) or len(names) != len(set(names)):
        raise ContractError("variable_schema must contain unique ordered variable names")
    if not re.fullmatch(r"[a-f0-9]{64}", str(schema_hash)):
        raise ContractError("schema_hash must be a lowercase SHA-256 digest")
    expected_tensors = {entry["name"]: (list(entry["shape"]), str(entry["dtype"])) for entry in entries}
    initial_arrays = parameters_to_ndarrays(initial_parameters)
    if len(initial_arrays) != len(entries):
        raise ContractError("initial model tensor count does not match the checkpoint schema")
    for entry, array in zip(entries, initial_arrays):
        value = np.asarray(array)
        if (list(value.shape) != list(entry["shape"]) or str(value.dtype) != str(entry["dtype"])
                or value.dtype.kind != "f" or not np.isfinite(value).all()):
            raise ContractError(f"initial tensor does not match checkpoint schema: {entry['name']}")

    config_hash = canonical_config_hash(config)
    if not isinstance(round_offset, int) or isinstance(round_offset, bool) or not 0 <= round_offset < int(federation["rounds"]):
        raise ContractError("round_offset must identify a completed RUN1050 round before the final round")
    state = {"next_round": round_offset + 1, "checkpoint_id": initial_checkpoint_id}
    rounds = int(federation["rounds"])
    min_clients = int(federation["min_clients"])
    assignment_id = federation["assignment_id"]
    seed = int(config["experiment"]["seed"])
    local_epochs = int(training["local_epochs"])
    learning_rate = float(training["learning_rate"])
    optimizer = str(training["optimizer"])
    batch_size = int(training["batch_size"])
    freeze_through = str(training["freeze_through"])
    use_ema = bool(training["use_ema"])
    momentum = float(training["momentum"])
    ema_momentum = float(training["ema_momentum"])

    def fit_config(server_round: int):
        round_id = server_round + round_offset
        if round_id != state["next_round"]:
            raise ContractError(f"requested round {round_id} but current round is {state['next_round']}")
        result = {
            "mode": "deepvariant_run1050", "server_round": round_id,
            "experiment_id": config["experiment"]["id"], "config_hash": config_hash,
            "client_objective_method": objective, "assignment_id": assignment_id,
            "seed": seed, "aggregation_method": "person_count_weighted_fedavg",
            "round_start_checkpoint_id": state["checkpoint_id"],
            "federated_schema_hash": schema_hash,
            "variable_names_json": json.dumps(names, separators=(",", ":")),
            "local_epochs": local_epochs, "optimizer": optimizer,
            "momentum": momentum, "use_ema": use_ema, "ema_momentum": ema_momentum,
            "freeze_through": freeze_through, "learning_rate": learning_rate,
            "batch_size": batch_size,
            "tune_every_steps": int(training.get("tune_every_steps", 5000)),
        }
        if objective == "fedprox":
            result.update({"fedprox_mu": mu, "fedprox_loss_active": True})
        else:
            # Flower Scalar configs do not accept None; absence means no mu.
            result.update({"fedprox_loss_active": False})
        return result

    class StrictRun1050(FedAvg):
        def aggregate_fit(self, server_round, results, failures):
            round_id = server_round + round_offset
            if failures:
                details = [f"{type(item).__name__}: {str(item)[:400]}" for item in failures]
                raise ContractError(
                    f"RUN1050 round {round_id} failed; fail-round quorum is required; "
                    f"Flower failures={details}"
                )
            if round_id != state["next_round"]:
                raise ContractError(f"cannot aggregate round {round_id}; state expects {state['next_round']}")
            if len(results) != min_clients:
                raise ContractError("RUN1050 requires all five registered clients each round")

            accepted, seen = [], set()
            person_counts, generated_counts, client_updates, attestations = {}, {}, [], []
            trainable_signature = None
            for proxy, fit_result in results:
                proxy_id = getattr(proxy, "cid", None)
                site_id = proxy_site_allowlist.get(proxy_id)
                metrics = fit_result.metrics or {}
                if site_id is None and allow_untrusted_site_claims:
                    claimed_site = metrics.get("site_id")
                    if claimed_site in sites and claimed_site not in proxy_site_allowlist.values():
                        site_id = claimed_site
                        proxy_site_allowlist[proxy_id] = site_id
                if site_id is None or metrics.get("site_id") != site_id or site_id in seen:
                    raise ContractError("update identity is missing, unregistered, or duplicated")
                if (metrics.get("client_objective_method") != objective
                        or metrics.get("assignment_id") != assignment_id
                        or int(metrics.get("seed", -1)) != seed
                        or int(metrics.get("server_round", -1)) != round_id
                        or metrics.get("experiment_id") != config["experiment"]["id"]
                        or metrics.get("aggregation_method") != "person_count_weighted_fedavg"):
                    raise ContractError(f"client {site_id} returned mismatched RUN1050 protocol metadata")
                if metrics.get("round_start_checkpoint_id") != state["checkpoint_id"]:
                    raise ContractError(f"client {site_id} trained against the wrong round-start checkpoint")
                if metrics.get("federated_schema_hash") != schema_hash:
                    raise ContractError(f"client {site_id} returned a different tensor schema")
                if metrics.get("freeze_through") != freeze_through:
                    raise ContractError(f"client {site_id} used a different freeze policy")
                if metrics.get("variable_names_json") != json.dumps(names, separators=(",", ":")):
                    raise ContractError(f"client {site_id} returned a different tensor order")

                if objective == "fedprox":
                    try:
                        reported_mu = float(metrics.get("fedprox_mu", -1))
                    except (TypeError, ValueError):
                        reported_mu = -1.0
                    if (metrics.get("fedprox_loss_active") is not True
                            or not np.isclose(reported_mu, mu, rtol=0, atol=1e-12)):
                        raise ContractError(f"client {site_id} failed FedProx objective attestation")
                elif metrics.get("fedprox_loss_active") is not False or metrics.get("fedprox_mu") is not None:
                    raise ContractError(f"FedAvg client {site_id} sent a FedProx attestation")

                generated = int(fit_result.num_examples)
                if generated <= 0 or int(metrics.get("eligible_examples", -1)) != generated:
                    raise ContractError(f"client {site_id} returned an invalid generated-example count")
                people = int(metrics.get("training_sample_count", -1))
                if people != expected_people[site_id]:
                    raise ContractError(f"client {site_id} training-person count differs from server assignment policy")
                if int(metrics.get("local_epochs", -1)) != local_epochs:
                    raise ContractError(f"client {site_id} used a different local epoch budget")
                if int(metrics.get("batch_size", -1)) != batch_size or metrics.get("optimizer") != optimizer:
                    raise ContractError(f"client {site_id} used different optimizer settings")
                try:
                    local_steps = int(metrics.get("local_steps", 0))
                    completed_epochs = float(metrics.get("local_epochs_completed", 0.0))
                    reported_lr = float(metrics.get("learning_rate", -1))
                    validation_loss = float(metrics["validation_loss"])
                    update_norm = float(metrics["update_norm"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ContractError(f"client {site_id} omitted required training metrics") from exc
                training_metric_status = metrics.get("training_metric_status", "observed_during_training")
                if training_metric_status == "completed_checkpoint_resume_diagnostics_unavailable":
                    if (metrics.get("train_loss") is not None
                            or not np.isclose(completed_epochs, local_epochs, rtol=0, atol=1e-9)):
                        raise ContractError(f"client {site_id} reported inconsistent completed-checkpoint metric recovery")
                    train_loss = None
                elif training_metric_status == "observed_during_training":
                    try:
                        train_loss = float(metrics["train_loss"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ContractError(f"client {site_id} omitted observed training loss") from exc
                    if not np.isfinite(train_loss):
                        raise ContractError(f"client {site_id} returned non-finite training loss")
                else:
                    raise ContractError(f"client {site_id} returned an unsupported training-metric status")
                if (local_steps < 1 or not 0 < completed_epochs <= local_epochs
                        or not np.isclose(reported_lr, learning_rate, rtol=0, atol=1e-15)
                        or not np.isfinite([validation_loss, update_norm]).all()
                        or update_norm < 0):
                    raise ContractError(f"client {site_id} returned invalid training progress or metrics")
                try:
                    train_layers = json.loads(metrics.get("trainable_layer_names_json", "[]"))
                    train_vars = json.loads(metrics.get("trainable_variable_names_json", "[]"))
                    layer_count = int(metrics.get("trainable_layer_count", 0))
                    var_count = int(metrics.get("trainable_variable_count", 0))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ContractError(f"client {site_id} returned malformed freeze evidence") from exc
                if (not train_layers or len(train_layers) != layer_count or not train_vars
                        or len(train_vars) != var_count or len(set(train_vars)) != len(train_vars)):
                    raise ContractError(f"client {site_id} returned incomplete freeze evidence")
                signature = (tuple(train_layers), tuple(train_vars))
                if trainable_signature is None:
                    trainable_signature = signature
                elif signature != trainable_signature:
                    raise ContractError("clients trained different DeepVariant layer/variable sets")

                arrays = parameters_to_ndarrays(fit_result.parameters)
                if len(arrays) != len(entries):
                    raise ContractError(f"client {site_id} returned the wrong tensor count")
                for name, array in zip(names, arrays):
                    value = np.asarray(array)
                    shape, dtype = expected_tensors[name]
                    if (list(value.shape) != shape or str(value.dtype) != dtype
                            or value.dtype.kind != "f" or not np.isfinite(value).all()):
                        raise ContractError(f"client {site_id} returned an invalid tensor: {name}")
                seen.add(site_id)
                accepted.append(site_id)
                person_counts[site_id] = people
                generated_counts[site_id] = generated
                client_updates.append((site_id, people, arrays))
                attestations.append({"site_id": site_id, "training_sample_count": people,
                                     "eligible_examples": generated, "local_steps": local_steps,
                                     "local_epochs_completed": completed_epochs,
                                     "train_loss": train_loss, "validation_loss": validation_loss,
                                     "training_metric_status": training_metric_status,
                                     "update_norm": update_norm})

            aggregate, weights = person_count_weighted_mean(client_updates)
            parameters = ndarrays_to_parameters(aggregate)
            committed = checkpoint_committer(round_id, aggregate, accepted, person_counts, {
                "client_objective_method": objective,
                "aggregation_method": "person_count_weighted_fedavg",
                "aggregation_weights": weights,
                "training_sample_counts": person_counts,
                "generated_example_counts": generated_counts,
                "eligible_examples": sum(generated_counts.values()),
                "mu": mu, "round_start_checkpoint_id": state["checkpoint_id"],
                "schema_hash": schema_hash, "config_hash": config_hash,
                "assignment_id": assignment_id, "seed": seed,
                "accepted_sites": accepted, "client_metrics": attestations,
            })
            if (not isinstance(committed, dict)
                    or not isinstance(committed.get("checkpoint_id"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", str(committed.get("checkpoint_sha256", "")))):
                raise ContractError("checkpoint committer did not return a validated model ID and checksum")
            state["checkpoint_id"] = committed["checkpoint_id"]
            state["next_round"] = round_id + 1
            if checkpoint_evaluator is not None and round_id == rounds:
                checkpoint_evaluator(round_id, committed)
            return parameters, {
                "client_objective_method": objective,
                "aggregation_method": "person_count_weighted_fedavg",
                "aggregation_weights": json.dumps(weights, sort_keys=True),
                "training_sample_counts": json.dumps(person_counts, sort_keys=True),
                "generated_example_counts": json.dumps(generated_counts, sort_keys=True),
                "global_checkpoint_id": committed["checkpoint_id"],
                "global_checkpoint_sha256": committed["checkpoint_sha256"],
            }

    return StrictRun1050(
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=min_clients, min_evaluate_clients=min_clients,
        min_available_clients=min_clients, accept_failures=False,
        on_fit_config_fn=fit_config, initial_parameters=initial_parameters,
    )


def start_fedprox_server(
    config,
    *,
    server_address: str,
    initial_parameters,
    initial_checkpoint_id: str,
    variable_schema,
    schema_hash: str,
    proxy_site_allowlist: dict[str, str],
    checkpoint_committer,
    checkpoint_evaluator=None,
    certificates: tuple[bytes, bytes, bytes] | None = None,
    allow_untrusted_site_claims: bool = False,
    untrusted_identity_source: str = "single_host_smoke",
    round_offset: int = 0,
    round_limit: int | None = None,
):
    """Start Flower's legacy Server with the validated round timeout profile."""
    from .config import flower_round_timeout_seconds, validate_federated_config

    validated = validate_federated_config(config)
    strategy = build_fedprox_strategy(
        validated,
        initial_parameters=initial_parameters,
        initial_checkpoint_id=initial_checkpoint_id,
        variable_schema=variable_schema,
        schema_hash=schema_hash,
        proxy_site_allowlist=proxy_site_allowlist,
        checkpoint_committer=checkpoint_committer,
        checkpoint_evaluator=checkpoint_evaluator,
        allow_untrusted_site_claims=allow_untrusted_site_claims,
        untrusted_identity_source=untrusted_identity_source,
        round_offset=round_offset,
    )
    try:
        from flwr.server import ServerConfig, start_server
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise ValueError("Flower legacy server API is required for nullable round timeouts") from exc
    if round_offset and "client_objective_method" not in validated["federation"]:
        raise ContractError("round resume is available only for the RUN1050 strategy")
    remaining_rounds = validated["federation"]["rounds"] - round_offset
    if remaining_rounds < 1:
        raise ContractError("all configured rounds are already committed")
    if round_limit is not None:
        if not isinstance(round_limit, int) or isinstance(round_limit, bool) or round_limit < 1:
            raise ContractError("round_limit must be a positive integer when provided")
        if round_limit > remaining_rounds:
            raise ContractError("round_limit cannot exceed the remaining configured rounds")
        remaining_rounds = round_limit
    server_config = ServerConfig(
        num_rounds=remaining_rounds,
        round_timeout=flower_round_timeout_seconds(validated),
    )
    return start_server(
        server_address=server_address,
        config=server_config,
        strategy=strategy,
        certificates=certificates,
    )
