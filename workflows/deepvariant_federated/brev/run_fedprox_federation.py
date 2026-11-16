#!/usr/bin/env python3
"""Launch or resume the RUN1050 single-VM FedProx container pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


BASE = Path("/home/ubuntu/run1050_private")
PROJECT = Path("/home/ubuntu/workspace/HDSCapstone_DeepVariant/workflows/deepvariant_federated")
RUNTIME = BASE / "checkpoint_runtime"
IMAGE = RUNTIME / "images/deepvariant_latest-gpu.sif"
APPTAINER = "/usr/bin/apptainer"
SITES = ("S1", "S2", "S3", "S4", "S5")
GPU_BY_SITE = {"S1": "0", "S2": "1", "S3": "2", "S4": "3"}


def wait_port(host: str, port: int, timeout: int = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2):
                return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"server port did not open: {host}:{port}")


def timestamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignment", choices=("balanced_mixed", "imbalanced_mixed"))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--nextflow-only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="restart the server and clients from the highest committed checkpoint")
    args = parser.parse_args()

    seed_name = f"{args.assignment}_seed17"
    run_root = BASE / "runs" / f"{seed_name}_containerized_fedprox"
    contracts = BASE / "mount_contracts_fedprox" / seed_name
    probes = BASE / "isolation_probes_fedprox" / seed_name
    if not IMAGE.is_file() or not PROJECT.is_dir():
        raise SystemExit("missing pinned image or federated project")
    if not run_root.is_dir():
        raise SystemExit(f"run not prepared: {run_root}")

    def prefix(site: str | None = None) -> list[str]:
        command = [
            APPTAINER, "exec", "--pwd", "/tmp", "--nv", "--containall", "--no-home", "--cleanenv",
            "--bind", f"{RUNTIME}:/runtime:ro", "--bind", f"{PROJECT}:/workspace:ro",
        ]
        if site:
            site_root = run_root / "clients" / site
            command += [
                "--bind", f"{site_root}:/run/site:rw",
                "--bind", f"{site_root}/tmp:/tmp:rw",
                "--bind", f"{site_root}/nested_session:/var/lib/apptainer:rw",
            ]
            if site == "S5":
                gate_root = site_root / "experiment/sites/S5/gpu_slot_gate"
                (gate_root / "requests").mkdir(parents=True, exist_ok=True)
                (gate_root / "grants").mkdir(parents=True, exist_ok=True)
                command += ["--bind", f"{gate_root}/grants:/run/site/experiment/sites/S5/gpu_slot_gate/grants:ro"]
            mount_file = contracts / site / "mounts.json"
            mount_data = json.loads(mount_file.read_text(encoding="utf-8"))
            records = mount_data.get("mounts", mount_data)
            if isinstance(records, dict):
                records = records.values()
            for mount in records:
                if isinstance(mount, dict) and mount.get("source_path") and mount.get("target_path"):
                    command += ["--bind", f"{mount['source_path']}:{mount['target_path']}:ro"]
            command += [
                "--bind", f"{mount_file}:/runtime/mounts.json:ro",
                "--bind", f"{probes/site}/result.json:/runtime/isolation_result.json:ro",
                "--bind", f"{site_root}/site_config.json:/runtime/site_config.json:ro",
                "--bind", f"{site_root}/storage_input_roots.json:/runtime/storage_input_roots.json:ro",
                "--bind", f"{run_root}/server_inputs/tls/server.pem:/runtime/server_ca.pem:ro",
                "--bind", "/usr/lib/jvm/java-21-openjdk-amd64:/runtime/java:ro",
            ]
            for system_path in (
                "/usr/bin/apptainer", "/usr/bin/curl", "/usr/bin/wget", "/usr/bin/unsquashfs",
                "/etc/java-21-openjdk", "/usr/libexec/apptainer", "/etc/apptainer",
                "/lib/x86_64-linux-gnu/liblzo2.so.2", "/lib/x86_64-linux-gnu/libfuse3.so.3", "/dev/fuse",
            ):
                if Path(system_path).exists():
                    command += ["--bind", f"{system_path}:{system_path}:ro"]
        else:
            command += [
                "--bind", f"{run_root}/server_inputs:/server_inputs:ro",
                "--bind", f"{BASE}/checkpoint_inputs:/server_inputs/checkpoint_inputs:ro",
                "--bind", f"{run_root}/server_output:/server_output:rw",
            ]
        return command + [str(IMAGE)]

    if args.nextflow_only:
        subprocess.run(prefix("S1") + [
            "env", "PATH=/runtime/bin:/runtime/java/bin:/usr/bin:/bin", "HOME=/run/site",
            "JAVA_HOME=/runtime/java", "NXF_HOME=/run/site/nextflow_home", "nextflow", "-version",
        ], check=True)
        return

    if args.preflight_only:
        for site in SITES:
            probe = (
                "from pathlib import Path; import json,flwr; "
                "from federated_variant_calling.deepvariant_federated.client import "
                "_verify_containerized_site_mount,_validate_client_storage_access; "
                "c=json.load(open('/runtime/site_config.json')); "
                "_verify_containerized_site_mount(c,c['site_id']); "
                "r=_validate_client_storage_access(c['site_id'],Path('/inputs'),Path('/runtime'),"
                "c['storage_input_roots_file'],configured_sites=['S1','S2','S3','S4','S5'],"
                "allow_unmounted_server_eval=True); assert r['status']=='passed',r; "
                "assert not Path('/locked_test').exists(); "
                "print('client_preflight_passed',flwr.__version__,c['site_id'])"
            )
            command = prefix(site) + [
                "env", "PYTHONPATH=/runtime/flower_pydeps:/workspace/flower_app/src",
                "PATH=/runtime/bin:/runtime/java/bin:/usr/bin:/bin", "HOME=/run/site",
                "JAVA_HOME=/runtime/java", "NXF_HOME=/run/site/nextflow_home", "TMPDIR=/tmp",
                "DVFED_RUN1050_CONTAINERIZED_PILOT=1", "CUDA_VISIBLE_DEVICES=-1",
                "APPTAINERENV_CUDA_VISIBLE_DEVICES=-1", "python3", "-c", probe,
            ]
            subprocess.run(command, check=True)
        subprocess.run(prefix("S1") + [
            "env", "PATH=/runtime/bin:/runtime/java/bin:/usr/bin:/bin", "HOME=/run/site",
            "JAVA_HOME=/runtime/java", "NXF_HOME=/run/site/nextflow_home", "nextflow", "-version",
        ], check=True)
        print("PRE-FLIGHT PASSED for", args.assignment)
        return

    status_path = run_root / "launch_status.json"
    previous_status = json.loads(status_path.read_text()) if status_path.exists() else {}
    if previous_status.get("state") in {"running", "completed"} and not args.resume:
        raise SystemExit(f"refusing duplicate launch; pass --resume only after reviewing {status_path}")
    launch_id = f"resume_{timestamp()}" if args.resume else f"launch_{timestamp()}"
    logs = run_root / "logs" / launch_id
    logs.mkdir(parents=True, exist_ok=False)
    (run_root / "server_output").mkdir(exist_ok=True)
    write_json(status_path, {
        "state": "starting", "assignment": args.assignment, "launch_id": launch_id,
        "resume_from_committed_checkpoint": args.resume,
        "started_at": time.strftime("%FT%TZ", time.gmtime()),
    })

    server = prefix() + [
        "env", "PYTHONPATH=/runtime/flower_pydeps:/workspace/flower_app/src",
        "DVFED_RUN1050_CONTAINERIZED_PILOT=1", "CUDA_VISIBLE_DEVICES=-1",
        "python3", "-m", "federated_variant_calling.server_main",
        "--server-config", "/server_inputs/server_config.json",
    ]
    server_log = (logs / "server.log").open("w", encoding="utf-8")
    server_process = subprocess.Popen(server, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
    scheduler_log = (logs / "gpu_slot_scheduler.log").open("w", encoding="utf-8")
    scheduler_script = PROJECT / "brev/run1050_gpu_slot_scheduler.py"
    scheduler_process = subprocess.Popen([
        sys.executable, str(scheduler_script), "--run-root", str(run_root),
        "--server-pid", str(server_process.pid),
    ], stdout=scheduler_log, stderr=subprocess.STDOUT, start_new_session=True)
    clients: list[tuple[str, subprocess.Popen, object]] = []
    try:
        wait_port("127.0.0.1", 8765, 180)
        for site in SITES:
            gpu = GPU_BY_SITE[site] if site in GPU_BY_SITE else "0,1,2,3"
            client = prefix(site) + [
                "env", "PYTHONPATH=/runtime/flower_pydeps:/workspace/flower_app/src",
                "PATH=/runtime/bin:/runtime/java/bin:/usr/bin:/bin", "HOME=/run/site",
                "JAVA_HOME=/runtime/java", "NXF_HOME=/run/site/nextflow_home", "TMPDIR=/tmp",
                "DVFED_RUN1050_CONTAINERIZED_PILOT=1", f"CUDA_VISIBLE_DEVICES={gpu}",
                f"APPTAINERENV_CUDA_VISIBLE_DEVICES={gpu}", "DVFED_GPU_SLOT_TIMEOUT_SECONDS=43200",
                "python3", "-m", "federated_variant_calling.client_main",
                "--server-address", "127.0.0.1:8765", "--site-id", site,
                "--site-config", "/runtime/site_config.json", "--root-certificates", "/runtime/server_ca.pem",
            ]
            client_log = (logs / f"{site}.log").open("w", encoding="utf-8")
            process = subprocess.Popen(client, stdout=client_log, stderr=subprocess.STDOUT, start_new_session=True)
            clients.append((site, process, client_log))
        write_json(status_path, {
            "state": "running", "assignment": args.assignment, "launch_id": launch_id,
            "server_pid": server_process.pid,
            "client_pids": {site: process.pid for site, process, _ in clients},
            "gpu_slot_scheduler_pid": scheduler_process.pid,
            "started_at": time.strftime("%FT%TZ", time.gmtime()),
            "resume_from_committed_checkpoint": args.resume,
            "locked_test_opened": True,
        })
        while server_process.poll() is None:
            failed = [(site, process.returncode) for site, process, _ in clients
                      if process.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"client failed: {failed}; see {logs}")
            time.sleep(10)
        return_code = server_process.wait()
        if return_code:
            raise RuntimeError(f"server exited {return_code}; see {logs}/server.log")
        for site, process, _ in clients:
            code = process.wait(timeout=60)
            if code:
                raise RuntimeError(f"{site} exited {code}; see {logs}/{site}.log")
        result = {
            "state": "completed", "assignment": args.assignment, "launch_id": launch_id,
            "server_pid": server_process.pid,
            "client_pids": {site: process.pid for site, process, _ in clients},
            "gpu_slot_scheduler_pid": scheduler_process.pid,
            "completed_at": time.strftime("%FT%TZ", time.gmtime()), "locked_test_opened": True,
        }
        write_json(status_path, result)
        print(json.dumps(result, indent=2))
    except Exception as exc:
        for _, process, _ in clients:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        if server_process.poll() is None:
            os.killpg(server_process.pid, signal.SIGTERM)
        if scheduler_process.poll() is None:
            scheduler_process.terminate()
        write_json(status_path, {
            "state": "failed", "assignment": args.assignment, "launch_id": launch_id,
            "error": str(exc), "updated_at": time.strftime("%FT%TZ", time.gmtime()),
        })
        raise
    finally:
        server_log.close()
        scheduler_log.close()
        for _, _, client_log in clients:
            client_log.close()
        if scheduler_process.poll() is None:
            scheduler_process.terminate()


if __name__ == "__main__":
    main()
