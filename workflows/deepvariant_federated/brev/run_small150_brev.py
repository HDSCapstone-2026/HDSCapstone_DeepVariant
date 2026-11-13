#!/usr/bin/env python3
"""Run the cached small-150, two-client FedProx round on a Brev host."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml


SITES = ("AFR", "AMR")


def json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SystemExit(f"expected JSON object: {path}")
    return value


def yaml_file(path: Path) -> dict:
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
    deadline = time.monotonic() + 20
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def wait_for_server(process: subprocess.Popen, address: str, log_path: Path, seconds: int = 120) -> None:
    host, raw_port = address.rsplit(":", 1)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Flower server exited before listening ({process.returncode}); see {log_path}")
        try:
            with socket.create_connection((host, int(raw_port)), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"Flower server did not listen within {seconds}s; see {log_path}")


def write_status(path: Path, value: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def validate_ready(repo: Path, server_config_path: Path,
                   site_dir: Path) -> tuple[dict, dict, dict]:
    server_config = json_file(server_config_path)
    address = server_config.get("server_address", "")
    if not address.startswith("127.0.0.1:") or server_config.get("allow_untrusted_site_claims") is not True:
        raise SystemExit("Brev run requires loopback Flower and explicit untrusted-site identity mode")
    config_path = Path(server_config["federation_config"]).expanduser().resolve(strict=True)
    fed = yaml_file(config_path)
    if (fed["experiment"]["id"] != "wes_deepvariant_fedprox_small150_v1"
            or fed["execution"]["profile"] != "testing"
            or fed["federation"]["sites"] != list(SITES)
            or fed["federation"]["rounds"] != 1
            or fed["checkpoint"]["gate_status"] != "validated"
            or fed["training"]["fedprox_hook_status"] != "validated"
            or fed["training"]["freeze_through"] != "mixed10"
            or fed["training"].get("tune_every_steps") != 500):
        raise SystemExit("small-150 run needs one round, AFR/AMR, both validated gates, mixed10, and tune=500")
    proxy_map = json_file(Path(server_config["proxy_site_allowlist"]).expanduser().resolve(strict=True))
    if proxy_map:
        raise SystemExit("single-host Brev mode requires an empty trusted-proxy map")
    runtime_args = server_config.get("final_evaluation_command", [])
    try:
        eval_path = Path(runtime_args[runtime_args.index("--runtime-config") + 1]).resolve(strict=True)
    except (ValueError, IndexError):
        raise SystemExit("final_evaluation_command must identify an evaluation runtime config") from None
    eval_cfg = yaml_file(eval_path)
    if eval_cfg.get("models_to_evaluate") != ["federated_final"]:
        raise SystemExit("small-150 quick E2E must evaluate the committed federated model")

    input_root = Path(server_config["input_allowlist_root"]).resolve(strict=True)
    if Path(eval_cfg["input_allowlist_root"]).resolve(strict=True) != input_root:
        raise SystemExit("locked test inputs and the server allowlist must use the same root")
    config = config_path
    all_client_ids = set()
    for site in SITES:
        cfg = yaml_file(site_dir / f"{site}.yaml")
        if cfg.get("site_id") != site or cfg.get("allow_unisolated_brev_e2e") is not True:
            raise SystemExit(f"{site} site config lacks the explicit single-host smoke opt-in")
        root = Path(cfg["input_allowlist_root"]).resolve(strict=True)
        for role in ("train", "validation"):
            manifest = root / f"manifests/{site}_{role}.csv"
            if not manifest.is_file() or not manifest.stat().st_size:
                raise SystemExit(f"{site} {role} manifest is missing or empty: {manifest}")
            with manifest.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            if any(row.get("split") != role or row.get("site_id") != site for row in rows):
                raise SystemExit(f"{site} {role} manifest contains a row for another role/site")
            ids = {row["sample_id"] for row in rows if row.get("sample_id")}
            if all_client_ids.intersection(ids):
                raise SystemExit("duplicate sample appears in both client inputs")
            all_client_ids.update(ids)
            expected = {("AFR", "train"): 74, ("AFR", "validation"): 25,
                        ("AMR", "train"): 76, ("AMR", "validation"): 25}[(site, role)]
            if len(ids) != expected:
                raise SystemExit(f"{site} {role} manifest has {len(ids)} samples; expected {expected}")
    test_manifest = Path(eval_cfg["benchmark_manifest"]).resolve(strict=True)
    if not test_manifest.is_file() or not test_manifest.stat().st_size:
        raise SystemExit(f"locked test manifest is missing or empty: {test_manifest}")
    with test_manifest.open(newline="", encoding="utf-8-sig") as stream:
        test_rows = list(csv.DictReader(stream))
    if any(row.get("split") != "server_eval_test" or row.get("site_id") != "SERVER_EVAL"
           for row in test_rows):
        raise SystemExit("locked test manifest contains a row for another split/site")
    test_ids = {row["sample_id"] for row in test_rows if row.get("sample_id")}
    if len(test_ids) != 57 or all_client_ids & test_ids:
        raise SystemExit("locked test cohort is not 57 samples disjoint from client inputs")
    return server_config, fed, eval_cfg


def validate_completion(server_config: dict, fed: dict, eval_cfg: dict, run_root: Path) -> dict:
    model_root = Path(server_config["model_root"]).resolve(strict=True)
    finals = []
    for path in model_root.glob("fedprox-round-0001-*/manifest.json"):
        manifest = json_file(path)
        if manifest.get("round_id") == 1:
            finals.append((path.parent, manifest))
    if len(finals) != 1:
        raise SystemExit(f"expected one round-1 aggregate, found {len(finals)}")
    bundle, manifest = finals[0]
    if (manifest.get("status") != "validated"
            or set(manifest.get("accepted_sites", [])) != set(SITES)
            or manifest.get("site_identity_policy") != "untrusted_client_claims_single_host_brev_e2e"):
        raise SystemExit("aggregate is not validated from both sites with the Brev identity limitation recorded")
    # infer_global_checkpoint.py writes normalized metrics to the evaluation
    # root's hap.py directory. Per-round VCFs and call artifacts live under
    # final_round_0001, but the metric summary does not.
    metrics_path = Path(eval_cfg["output_root"]).resolve(strict=True) / "hap.py/normalized_metrics.csv"
    if not metrics_path.is_file() or not metrics_path.stat().st_size:
        raise SystemExit(f"federated test metrics are missing: {metrics_path}")
    with metrics_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    sample_field = "sample_id" if rows and "sample_id" in rows[0] else "sample"
    evaluated_samples = {row.get(sample_field, "") for row in rows if row.get("model_id") == "federated_final"}
    with Path(eval_cfg["benchmark_manifest"]).open(newline="", encoding="utf-8-sig") as stream:
        expected_samples = {row["sample_id"] for row in csv.DictReader(stream)}
    if not expected_samples.issubset(evaluated_samples):
        raise SystemExit(f"federated metrics cover {len(evaluated_samples)}/{len(expected_samples)} locked-test samples")
    report = {
        "status": "passed", "purpose": "small-150 WES FedProx single-host Brev E2E",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST", "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "family_audit_status": "NOT_AUDITED", "capture_metadata_status": "CENTRALIZED_DEFAULTS_UNVERIFIED",
        "rounds": 1, "accepted_sites": manifest["accepted_sites"],
        "checkpoint_id": manifest.get("checkpoint_id"), "checkpoint_bundle": str(bundle),
        "test_samples_expected": len(expected_samples), "test_samples_evaluated": len(evaluated_samples),
        "models_evaluated": eval_cfg["models_to_evaluate"], "normalized_metrics": str(metrics_path),
        "test_manifest": str(eval_cfg["benchmark_manifest"]),
        "finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_dir": str(run_root),
    }
    (run_root / "e2e_result.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--private-root", required=True, type=Path)
    ap.add_argument("--server-config", required=True, type=Path)
    ap.add_argument("--site-config-dir", required=True, type=Path)
    ap.add_argument("--python", required=True, type=Path)
    ap.add_argument("--max-hours", type=float, default=48)
    args = ap.parse_args()
    repo = args.repo.expanduser().resolve(strict=True)
    private = args.private_root.expanduser().resolve(strict=True)
    # Keep virtual-environment launchers as paths. Resolving a venv's
    # ``bin/python`` symlink points at the system interpreter and drops the
    # installed Flower/PyYAML packages.
    python = args.python.expanduser()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(f"controller Python is missing or not executable: {python}")
    server_path = args.server_config.expanduser().resolve(strict=True)
    site_dir = args.site_config_dir.expanduser().resolve(strict=True)
    server_config, fed, eval_cfg = validate_ready(repo, server_path, site_dir)
    run_root = Path(server_config["server_output_allowlist_root"]).resolve(strict=False) / "runs" / (
        "small150_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    run_root.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    status_path = run_root / "status.json"
    metadata = {
        "status": "running", "purpose": "small-150 WES one-round FedProx GPU E2E",
        "isolation_status": "NOT_ISOLATED_SINGLE_HOST", "site_identity_status": "UNTRUSTED_CLIENT_CLAIMS",
        "started_at": started, "sites": list(SITES), "rounds": 1,
        "freeze_through": fed["training"]["freeze_through"], "tune_every_steps": fed["training"]["tune_every_steps"],
        "server_config": str(server_path),
    }
    write_status(status_path, metadata)

    env = os.environ.copy()
    env["DVFED_BREV_UNISOLATED_E2E"] = "1"
    env["PYTHONPATH"] = str(repo / "workflows/deepvariant_federated/flower_app/src") + os.pathsep + env.get("PYTHONPATH", "")
    nextflow_bin = repo / "workflows/deepvariant_centralized/bin"
    env["PATH"] = (str(private / "runtime/controller/bin") + os.pathsep
                   + str(private / "runtime/bin") + os.pathsep
                   + str(nextflow_bin) + os.pathsep + env.get("PATH", ""))
    env.setdefault("NXF_HOME", str(private / "nextflow/nxf_home"))
    env.setdefault("NXF_TEMP", str(private / "nextflow/tmp"))
    Path(env["NXF_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(env["NXF_TEMP"]).mkdir(parents=True, exist_ok=True)

    logs = []
    processes: list[subprocess.Popen] = []
    server_log_path = run_root / "server.log"
    server_log = server_log_path.open("w", encoding="utf-8")
    logs.append(server_log)
    server = subprocess.Popen(
        [str(python), "-m", "federated_variant_calling.server_main", "--server-config", str(server_path)],
        cwd=repo, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    processes.append(server)
    try:
        wait_for_server(server, server_config["server_address"], server_log_path)
        metadata["server_listening_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        metadata["status"] = "clients_starting"
        write_status(status_path, metadata)
        cert = Path(server_config["tls"]["root_certificate"]).resolve(strict=True)
        for site, device in zip(SITES, ("0", "1")):
            log = (run_root / f"client_{site}.log").open("w", encoding="utf-8")
            logs.append(log)
            client_env = env.copy()
            client_env["CUDA_VISIBLE_DEVICES"] = device
            client = subprocess.Popen(
                [str(python), "-m", "federated_variant_calling.client_main", "--server-address",
                 server_config["server_address"], "--site-id", site, "--site-config",
                 str(site_dir / f"{site}.yaml"), "--root-certificates", str(cert)],
                cwd=repo, env=client_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(client)
        metadata["clients_started"] = list(SITES)
        metadata["status"] = "training_and_aggregation"
        write_status(status_path, metadata)
        deadline = time.monotonic() + args.max_hours * 3600
        while True:
            if time.monotonic() >= deadline:
                raise SystemExit(f"small-150 E2E exceeded --max-hours={args.max_hours:g}; see {run_root}")
            if server.poll() is not None:
                if server.returncode != 0:
                    raise SystemExit(f"Flower server/evaluation failed ({server.returncode}); see {run_root}")
                stop(processes[1:])
                metadata["status"] = "validating_outputs"
                write_status(status_path, metadata)
                report = validate_completion(server_config, fed, eval_cfg, run_root)
                metadata.update({"status": "passed", "finished_at": report["finished_at"],
                                 "e2e_result": str(run_root / "e2e_result.json")})
                write_status(status_path, metadata)
                print(json.dumps(report, indent=2, sort_keys=True))
                return 0
            failures = [(site, process.returncode) for site, process in zip(SITES, processes[1:])
                        if process.poll() is not None and process.returncode != 0]
            if failures:
                raise SystemExit(f"Flower client failed: {failures}; inspect {run_root}")
            time.sleep(10)
    except BaseException:
        metadata["status"] = "failed"
        metadata["failed_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        write_status(status_path, metadata)
        stop(processes)
        raise
    finally:
        for log in logs:
            log.close()


if __name__ == "__main__":
    raise SystemExit(main())
