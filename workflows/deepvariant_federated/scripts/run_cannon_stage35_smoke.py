#!/usr/bin/env python3
"""Run the explicitly unisolated, single-node Cannon stage-35 software smoke.

This starts one Flower server and the five real site clients. Client Nextflow
controllers use the site's configured SLURM profile for DeepVariant jobs. The
server commits both round aggregates and runs its configured final evaluation.
This is not evidence of silo privacy or independent site identity.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time

import yaml

SITES = ("AFR", "AMR", "EAS", "EUR", "SAS")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected JSON object: {path}")
    return value


def read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected YAML mapping: {path}")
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


def wait_for_server(process: subprocess.Popen, address: str, log_path: Path) -> None:
    host, raw_port = address.rsplit(":", 1)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Flower server exited before listening ({process.returncode}); see {log_path}")
        try:
            with socket.create_connection((host, int(raw_port)), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"Flower server did not listen within 90 seconds; see {log_path}")


def validate_completion(server_config: dict, run_root: Path, rounds: int) -> dict:
    model_root = Path(server_config["model_root"]).expanduser().resolve(strict=True)
    final_bundles = []
    for manifest_path in model_root.glob("*/manifest.json"):
        manifest = read_json(manifest_path)
        if manifest.get("round_id") == rounds:
            final_bundles.append((manifest_path.parent, manifest))
    if len(final_bundles) != 1:
        raise SystemExit(f"expected one round-{rounds} aggregate under {model_root}; found {len(final_bundles)}")
    bundle_path, manifest = final_bundles[0]
    if (manifest.get("status") != "validated"
            or set(manifest.get("accepted_sites", [])) != set(SITES)
            or len(manifest.get("accepted_sites", [])) != len(SITES)
            or manifest.get("site_identity_policy") != "untrusted_client_claims_single_host_cannon_smoke"):
        raise SystemExit("final aggregate is missing five-site, validation, or Cannon smoke identity evidence")

    command = server_config.get("final_evaluation_command", [])
    try:
        runtime_index = command.index("--runtime-config")
        eval_runtime_path = Path(command[runtime_index + 1]).expanduser().resolve(strict=True)
    except (ValueError, IndexError):
        raise SystemExit("final_evaluation_command must name its --runtime-config") from None
    eval_config = read_yaml(eval_runtime_path)
    if eval_config.get("models_to_evaluate") != ["federated_final"]:
        raise SystemExit("set evaluation runtime models_to_evaluate to [federated_final] for this smoke")
    metrics_path = Path(eval_config["output_root"]).expanduser().resolve(strict=True) / "hap.py" / "normalized_metrics.csv"
    if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
        raise SystemExit(f"federated test metrics were not written: {metrics_path}")
    with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not any(row.get("model_id") == "federated_final" for row in rows):
        raise SystemExit("normalized metrics do not contain the federated_final model")
    report = {
        "status": "passed",
        "purpose": "stage-35 Cannon single-host software smoke",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST",
        "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "family_audit_status": "NOT_AUDITED",
        "rounds": rounds,
        "accepted_sites": manifest["accepted_sites"],
        "checkpoint_id": manifest.get("checkpoint_id"),
        "checkpoint_bundle": str(bundle_path),
        "locked_test_manifest": eval_config.get("benchmark_manifest"),
        "models_evaluated": eval_config["models_to_evaluate"],
        "normalized_metrics": str(metrics_path),
        "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "logs": str(run_root),
    }
    (run_root / "e2e_result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-config", required=True, type=Path)
    parser.add_argument("--site-config-dir", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--nextflow", default=shutil.which("nextflow"))
    parser.add_argument("--max-hours", type=float, default=48.0)
    args = parser.parse_args()

    server_config_path = args.server_config.expanduser().resolve(strict=True)
    site_config_dir = args.site_config_dir.expanduser().resolve(strict=True)
    repo = args.repo.expanduser().resolve(strict=True)
    server_config = read_json(server_config_path)
    server_address = server_config.get("server_address")
    if (server_config.get("allow_untrusted_site_claims") is not True
            or server_config.get("allow_unisolated_cannon_smoke") is not True
            or not isinstance(server_address, str)
            or not server_address.startswith("127.0.0.1:")):
        raise SystemExit("enable both explicit Cannon smoke flags and bind Flower to 127.0.0.1")
    fed_config = read_yaml(Path(server_config["federation_config"]).expanduser().resolve(strict=True))
    if (fed_config["execution"]["profile"] != "testing"
            or fed_config["checkpoint"]["gate_status"] != "validated"
            or fed_config["training"]["fedprox_hook_status"] != "validated"
            or fed_config["training"]["freeze_through"] != "mixed10"):
        raise SystemExit("Cannon smoke requires testing profile, both validated gates, and freeze_through=mixed10")
    proxy_map = read_json(Path(server_config["proxy_site_allowlist"]).expanduser().resolve(strict=True))
    if proxy_map:
        raise SystemExit("untrusted single-host identity mode requires an empty proxy map")
    if args.max_hours <= 0:
        raise SystemExit("--max-hours must be positive")
    if not args.nextflow or not Path(args.nextflow).expanduser().is_file():
        raise SystemExit("Nextflow is not on PATH; pass its executable with --nextflow")
    for site in SITES:
        site_cfg = read_yaml(site_config_dir / f"{site}.yaml")
        if site_cfg.get("site_id") != site or site_cfg.get("allow_unisolated_cannon_smoke") is not True:
            raise SystemExit(f"{site}.yaml must identify {site} and explicitly enable Cannon smoke")

    run_root = args.run_dir.expanduser().resolve(strict=False)
    run_root.mkdir(parents=True, exist_ok=False, mode=0o700)
    os.chmod(run_root, 0o700)
    (run_root / "metadata.json").write_text(json.dumps({
        "status": "running", "purpose": "stage-35 Cannon single-host software smoke",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST",
        "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "server_config": str(server_config_path), "site_ids": list(SITES),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env["DVFED_CANNON_UNISOLATED_SMOKE"] = "1"
    env["PATH"] = str(Path(args.nextflow).expanduser().resolve().parent) + os.pathsep + env.get("PATH", "")
    package_root = repo / "workflows" / "deepvariant_federated" / "flower_app" / "src"
    env["PYTHONPATH"] = str(package_root) + os.pathsep + env.get("PYTHONPATH", "")
    cert_path = Path(server_config["tls"]["root_certificate"]).expanduser().resolve(strict=True)
    logs = []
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
            client_log = (run_root / f"client_{site}.log").open("w", encoding="utf-8")
            logs.append(client_log)
            client = subprocess.Popen(
                [args.python, "-m", "federated_variant_calling.client_main",
                 "--server-address", server_address, "--site-id", site,
                 "--site-config", str(site_config_dir / f"{site}.yaml"),
                 "--root-certificates", str(cert_path)],
                cwd=repo, env=env, stdout=client_log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(client)

        server_process, clients = processes[0], processes[1:]
        while True:
            if time.monotonic() >= deadline:
                raise SystemExit(f"Cannon smoke exceeded --max-hours={args.max_hours:g}; inspect {run_root}")
            if server_process.poll() is not None:
                if server_process.returncode != 0:
                    raise SystemExit(f"Flower server or final evaluation failed; inspect {run_root}")
                stop(clients)
                break
            failures = [(site, process.returncode) for site, process in zip(SITES, clients)
                        if process.poll() is not None]
            if failures:
                raise SystemExit(f"Flower clients exited before the server completed: {failures}; inspect {run_root}")
            time.sleep(5)

        report = validate_completion(server_config, run_root, int(fed_config["federation"]["rounds"]))
        metadata_path = run_root / "metadata.json"
        metadata = read_json(metadata_path)
        metadata.update({
            "status": "completed",
            "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "result": str(run_root / "e2e_result.json"),
        })
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except BaseException as exc:
        stop(processes)
        metadata_path = run_root / "metadata.json"
        try:
            metadata = read_json(metadata_path)
            metadata.update({
                "status": "failed",
                "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "failure": f"{type(exc).__name__}: {exc}",
            })
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except OSError:
            pass
        raise
    finally:
        for log in logs:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
