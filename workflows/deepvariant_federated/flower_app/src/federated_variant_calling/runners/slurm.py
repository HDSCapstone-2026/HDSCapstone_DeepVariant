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


_ACTIVE_SLURM_STATES = {
    "PENDING",
    "RUNNING",
    "CONFIGURING",
    "COMPLETING",
    "SUSPENDED",
    "RESIZING",
    "REQUEUED",
    "REQUEUE_FED",
    "STAGE_OUT",
}


class SlurmSubmissionRunner:
    """Run an existing submission script and poll its terminal QC job.

    This runner is intentionally separate from the Nextflow controller. The
    GATK workflow already submits its dependency chain; the Python layer does
    not add a nested sbatch wrapper.
    """

    def __init__(self, sacct: str = "sacct", poll_seconds: int = 15, squeue: str = "squeue"):
        self.sacct = sacct
        self.squeue = squeue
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
        deadline = (None if request.timeout_seconds is None
                    else time.monotonic() + request.timeout_seconds)
        state, exit_status = "UNKNOWN", "1:0"
        while deadline is None or time.monotonic() < deadline:
            try:
                poll = subprocess.run([self.sacct, "-j", job_id, "--format=State,ExitCode", "-n", "-P"],
                                      check=False, capture_output=True, text=True)
            except OSError as exc:
                return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                      "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path)}, {},
                                      error=f"unable to poll SLURM job {job_id}: {exc}")
            if poll.returncode != 0:
                detail = poll.stderr.strip() or poll.stdout.strip() or f"exit status {poll.returncode}"
                return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                      "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                  "slurm_job_id": job_id}, {},
                                      error=f"sacct query failed for SLURM job {job_id}: {detail}")
            records = [line.strip().split("|") for line in poll.stdout.splitlines() if "|" in line]
            if poll.stdout.strip() and not records:
                return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                      "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                  "slurm_job_id": job_id}, {},
                                      error=f"sacct returned an unparseable response for SLURM job {job_id}")
            if not records:
                # Accounting can briefly have no row for an accepted job. Use
                # the live queue to distinguish that from an unusable job ID
                # or unavailable accounting data. Only a confirmed active
                # state may continue an unbounded testing wait.
                try:
                    queued = subprocess.run(
                        [self.squeue, "-h", "-j", job_id, "-o", "%T"],
                        check=False, capture_output=True, text=True,
                    )
                except OSError as exc:
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                      "slurm_job_id": job_id}, {},
                                          error=f"unable to query SLURM queue for job {job_id}: {exc}")
                if queued.returncode != 0:
                    detail = queued.stderr.strip() or queued.stdout.strip() or f"exit status {queued.returncode}"
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                      "slurm_job_id": job_id}, {},
                                          error=f"sacct returned no record and squeue query failed for job {job_id}: {detail}")
                queue_states = [line.strip().split()[0].upper()
                                for line in queued.stdout.splitlines() if line.strip()]
                if not queue_states:
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                      "slurm_job_id": job_id}, {},
                                          error=f"sacct returned no record and squeue could not find active job {job_id}")
                inactive = [value for value in queue_states if value not in _ACTIVE_SLURM_STATES]
                if inactive:
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                      "slurm_job_id": job_id}, {},
                                          error=f"sacct returned no record and squeue returned non-active state(s) for job {job_id}: {inactive}")
            if records:
                if any(len(record) < 2 or not record[0].strip() for record in records):
                    return WorkflowResult(request.run_id, request.pipeline, request.silo_id, request.round_id,
                                          "failed", {"stdout": str(stdout_path), "stderr": str(stderr_path),
                                                      "slurm_job_id": job_id}, {},
                                          error=f"sacct returned a malformed state record for SLURM job {job_id}")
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
