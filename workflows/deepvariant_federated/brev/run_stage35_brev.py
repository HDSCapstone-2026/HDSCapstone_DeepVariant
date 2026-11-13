#!/usr/bin/env python3
"""Run the real stage-35 DeepVariant FedProx pilot on one Brev host.

This runs the repository's five real site clients and strict Flower server,
then the configured stock/federated test evaluation. It deliberately records
that all clients share one account and site identity comes from client claims;
it is not an isolated or privacy-preserving federation deployment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import csv
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected JSON object: {path}")
    return value


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def wait_for_server(process: subprocess.Popen, address: str, log_path: Path, seconds: int = 90) -> None:
    host, raw_port = address.rsplit(":", 1)
    port = int(raw_port)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Flower server exited before listening ({process.returncode}); see {log_path}")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"Flower server did not listen within {seconds}s; see {log_path}")


def validate_completion(server_config_path: Path, config: dict, run_root: Path) -> dict:
    model_root = Path(config["model_root"]).expanduser().resolve(strict=True)
    finals = []
    for manifest_path in model_root.glob("*/manifest.json"):
        manifest = read_json(manifest_path)
        if manifest.get("round_id") == 2:
            finals.append((manifest_path.parent, manifest))
    if len(finals) != 1:
        raise SystemExit(f"expected exactly one round-2 global checkpoint in {model_root}, found {len(finals)}")
    bundle_path, manifest = finals[0]
    if manifest.get("status") != "validated" or set(manifest.get("accepted_sites", [])) != set(SITES):
        raise SystemExit("final checkpoint is not validated from all five stage-35 sites")
    if manifest.get("site_identity_policy") != "untrusted_client_claims_single_host_brev_e2e":
        raise SystemExit("final checkpoint is missing the Brev untrusted-identity limitation record")
    if len(manifest.get("accepted_sites", [])) != len(SITES):
        raise SystemExit("final checkpoint contains duplicate or missing site updates")

    validation_command = config.get("final_evaluation_command", [])
    try:
        runtime_index = validation_command.index("--runtime-config")
        evaluation_runtime = Path(validation_command[runtime_index + 1]).expanduser().resolve(strict=True)
    except (ValueError, IndexError):
        raise SystemExit("server final_evaluation_command must name its --runtime-config") from None
    eval_cfg = yaml.safe_load(evaluation_runtime.read_text(encoding="utf-8"))
    expected_models = {"stock", "federated_final"}
    if set(eval_cfg.get("models_to_evaluate", [])) != expected_models:
        raise SystemExit(f"locked-test evaluation must include exactly {sorted(expected_models)}")
    # infer_global_checkpoint.py writes the locked-test comparison under
    # output_root/hap.py; final_round_0002 is used for its model-call artifacts,
    # not as the parent directory for the normalized summary CSV.
    metrics_path = Path(eval_cfg["output_root"]).expanduser().resolve(strict=True) / "hap.py" / "normalized_metrics.csv"
    if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
        raise SystemExit(f"stock/federated test metrics are missing: {metrics_path}")
    with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    evaluated_models = {row.get("model_id") for row in rows}
    if not expected_models.issubset(evaluated_models):
        raise SystemExit(f"normalized test metrics do not include both models: {sorted(evaluated_models)}")
    report = {
        "status": "passed",
        "purpose": "real DeepVariant 1.10 stage-35 FedProx software/GPU E2E on one Brev VM",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST",
        "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "family_audit_status": "NOT_AUDITED",
        "capture_metadata_status": "CENTRALIZED_DEFAULTS_UNVERIFIED",
        "rounds": 2,
        "accepted_sites": manifest["accepted_sites"],
        "checkpoint_id": manifest.get("checkpoint_id"),
        "checkpoint_bundle": str(bundle_path),
        "models_evaluated": eval_cfg.get("models_to_evaluate"),
        "metric_models": sorted(evaluated_models),
        "locked_test_manifest": eval_cfg.get("benchmark_manifest"),
        "normalized_metrics": str(metrics_path),
        "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "server_config": str(server_config_path),
        "logs": str(run_root),
    }
    (run_root / "e2e_result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-config", required=True, type=Path)
    parser.add_argument("--site-config-dir", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--max-hours", type=float, default=36.0)
    args = parser.parse_args()
    server_config_path = args.server_config.expanduser().resolve(strict=True)
    site_config_dir = args.site_config_dir.expanduser().resolve(strict=True)
    repo = args.repo.expanduser().resolve(strict=True)
    server_config = read_json(server_config_path)
    server_address = server_config.get("server_address")
    if not isinstance(server_address, str) or not server_address.startswith("127.0.0.1:"):
        raise SystemExit("Brev single-host server_address must bind to 127.0.0.1")
    if server_config.get("allow_untrusted_site_claims") is not True:
        raise SystemExit("server config must explicitly enable the Brev untrusted-identity waiver")
    fed_cfg_path = Path(server_config["federation_config"]).expanduser().resolve(strict=True)
    fed_cfg = yaml.safe_load(fed_cfg_path.read_text(encoding="utf-8"))
    if (fed_cfg["execution"]["profile"] != "testing"
            or fed_cfg["checkpoint"]["gate_status"] != "validated"
            or fed_cfg["training"]["fedprox_hook_status"] != "validated"
            or fed_cfg["training"]["freeze_through"] != "mixed10"):
        raise SystemExit("Brev E2E requires testing profile, both validated gates, and freeze_through=mixed10")
    proxy_map = read_json(Path(server_config["proxy_site_allowlist"]).expanduser().resolve(strict=True))
    if proxy_map:
        raise SystemExit("Brev untrusted identity mode requires an empty proxy map")
    if args.max_hours <= 0:
        raise SystemExit("--max-hours must be positive")

    run_root = args.run_dir.expanduser().resolve(strict=False)
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "metadata.json").write_text(json.dumps({
        "status": "running",
        "purpose": "stage-35 WES FedProx E2E on non-isolated Brev host",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST",
        "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "federation_config_sha256_bound_by_protocol": True,
        "freeze_through": fed_cfg["training"]["freeze_through"],
        "finetuning_scope": "classification_head_only" if fed_cfg["training"]["freeze_through"] == "mixed10" else "configured_inceptionv3_layers",
        "server_config": str(server_config_path),
        "site_ids": list(SITES),
    }, indent=2, sort_keys=True) + "\n")

    env = os.environ.copy()
    env["DVFED_BREV_UNISOLATED_E2E"] = "1"
    first_site_config = site_config_dir / f"{SITES[0]}.yaml"
    if not first_site_config.is_file():
        raise SystemExit(f"site config missing: {first_site_config}")
    first_site = yaml.safe_load(first_site_config.read_text(encoding="utf-8"))
    runtime_root = Path(first_site["runtime_allowlist_root"]).expanduser().resolve(strict=True)
    private_root = runtime_root.parent
    env["PATH"] = f"{runtime_root / 'controller/bin'}:{runtime_root / 'bin'}:{env.get('PATH', '')}"
    source_root = str(repo / "workflows" / "deepvariant_federated" / "flower_app" / "src")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{source_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else source_root
    )
    env.setdefault("NXF_HOME", str(private_root / "nextflow/nxf_home"))
    env.setdefault("NXF_TEMP", str(private_root / "nextflow/tmp"))
    Path(env["NXF_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(env["NXF_TEMP"]).mkdir(parents=True, exist_ok=True)
    logs: list[object] = []
    processes: list[subprocess.Popen] = []
    deadline = time.monotonic() + args.max_hours * 3600
    try:
        server_log = (run_root / "server.log").open("w", encoding="utf-8")
        logs.append(server_log)
        server = subprocess.Popen(
            [args.python, "-m", "federated_variant_calling.server_main", "--server-config", str(server_config_path)],
            cwd=repo, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        processes.append(server)
        wait_for_server(server, server_address, run_root / "server.log")

        for site in SITES:
            site_path = site_config_dir / f"{site}.yaml"
            if not site_path.is_file():
                raise SystemExit(f"site config missing: {site_path}")
            log = (run_root / f"client_{site}.log").open("w", encoding="utf-8")
            logs.append(log)
            client = subprocess.Popen(
                [args.python, "-m", "federated_variant_calling.client_main",
                 "--server-address", server_address, "--site-id", site,
                 "--site-config", str(site_path),
                 "--root-certificates", str(Path(server_config["tls"]["root_certificate"]).resolve(strict=True))],
                cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(client)

        server_process = processes[0]
        clients = processes[1:]
        while True:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Brev E2E exceeded --max-hours={args.max_hours:g}")
            if server_process.poll() is not None:
                if server_process.returncode != 0:
                    raise SystemExit(f"Flower server/evaluation failed ({server_process.returncode}); inspect {run_root}")
                # The server exits only after both rounds, checkpoint validation,
                # and locked-test evaluation complete. Flower clients can keep
                # retrying their connection after the server closes, so stop
                # any remaining client processes once this success is recorded.
                stop(clients)
                break
            failures = [(i, process.returncode) for i, process in enumerate(clients)
                        if process.poll() is not None and process.returncode != 0]
            if failures:
                raise SystemExit(f"one or more Flower clients failed: {failures}; inspect {run_root}")
            time.sleep(5)

        result = validate_completion(server_config_path, server_config, run_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except BaseException:
        stop(processes)
        raise
    finally:
        for log in logs:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
