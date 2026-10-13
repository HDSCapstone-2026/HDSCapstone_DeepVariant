"""Explicit SLURM submission/polling runner for the checked-in GATK script."""

from __future__ import annotations

from pathlib import Path
import json
import os
import re
import signal
import subprocess
import time
from typing import Sequence

from ..monitoring.events import EventLogger
from ..schemas import WorkflowRequest, WorkflowResult
from .nextflow import NextflowCommand


class SlurmSubmissionRunner:
    """Run an existing submission script and poll its terminal QC job.

    This runner is intentionally separate from the Nextflow controller. The
    GATK workflow already submits its dependency chain; the Python layer does
    not add a nested sbatch wrapper.
    """

    def __init__(self, sacct: str = "sacct", poll_seconds: int = 15):
        self.sacct = sacct
        self.poll_seconds = poll_seconds

    def run(self, request: WorkflowRequest, command: NextflowCommand, *, event_logger: EventLogger | None = None,
            expected_outputs: Sequence[str | Path] = ()) -> WorkflowResult:
        work_dir = Path(command.work_dir)
        stdout_path, stderr_path = Path(command.stdout_path), Path(command.stderr_path)
        attempt_id = str(request.params.get("attempt_id", "attempt_001"))
        command_record = work_dir / "command.json"
        if command_record.exists() and not request.params.get("resume_attempt", False):
            raise ValueError(f"immutable workflow attempt already exists: {work_dir}")
        work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        command_record.write_text(json.dumps({"argv": list(command.argv), "attempt_id": attempt_id}, indent=2) + "\n")
        if request.dry_run:
            return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                  "completed", {"command": str(command_record)}, {"dry_run": 1.0})

        started = time.monotonic()
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
                process = subprocess.Popen(list(command.argv), cwd=work_dir, stdout=stdout, stderr=stderr,
                                           env={**os.environ, **(command.env or {})}, start_new_session=True,
                                           shell=False)
                if event_logger:
                    event_logger.emit("workflow_started", silo_id=request.silo_id, round_id=request.round_id,
                                      pipeline=request.pipeline, pid=process.pid, attempt_id=attempt_id)
                try:
                    exit_code = process.wait(timeout=request.timeout_seconds)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "timed_out", {"stdout": str(stdout_path), "stderr": str(stderr_path)}, {},
                                          error="SLURM submission controller timed out")
        except OSError as exc:
            return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                  "failed", {}, {}, error=f"unable to start SLURM pipeline: {exc}")
        if exit_code != 0:
            return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                  "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path)},
                                  {"exit_code": float(exit_code)}, error=f"submission exited with status {exit_code}")

        text = stdout_path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^qc=(\d+(?:_\d+)?)\s*$", text, flags=re.MULTILINE)
        if not match:
            return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                  "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path)}, {},
                                  error="submission completed without a parseable qc job ID")
        job_id = match.group(1)
        deadline = time.monotonic() + request.timeout_seconds
        state, exit_status = "UNKNOWN", "1:0"
        while time.monotonic() < deadline:
            try:
                poll = subprocess.run([self.sacct, "-j", job_id, "--format=State,ExitCode", "-n", "-P"],
                                      check=False, capture_output=True, text=True)
            except OSError as exc:
                return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                      "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path)}, {},
                                      error=f"unable to poll SLURM job {job_id}: {exc}")
            records = [line.strip().split("|") for line in poll.stdout.splitlines() if "|" in line]
            if records:
                state, exit_status = records[-1][0], records[-1][1]
                if state.startswith("COMPLETED") or state.startswith(("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY")):
                    break
            time.sleep(self.poll_seconds)
        else:
            return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                  "timed_out", {"stdout": str(stdout_path), "stderr": str(stderr_path), "slurm_job_id": job_id},
                                  {}, error=f"SLURM job {job_id} did not reach a terminal state")
        outputs = {"stdout": str(stdout_path), "stderr": str(stderr_path), "slurm_job_id": job_id}
        missing = [str(path) for path in expected_outputs if not Path(path).is_file() or Path(path).stat().st_size == 0]
        if not state.startswith("COMPLETED") or not exit_status.startswith("0:"):
            error = f"SLURM job {job_id} ended in {state} ({exit_status})"
            status = "failed"
        elif missing:
            error = "required output missing or empty: " + ", ".join(missing)
            status = "failed"
        else:
            error = None
            status = "completed"
            outputs.update({f"output_{i}": str(path) for i, path in enumerate(expected_outputs)})
        return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id, status, outputs,
                              {"duration_seconds": time.monotonic() - started}, error=error)
