"""Safe, blocking Nextflow controller for SLURM-backed workflows."""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import signal
import shlex
import subprocess
import time
from typing import Any, Mapping, Sequence

from ..monitoring.events import EventLogger, utc_now
from ..schemas import ContractError, WorkflowRequest, WorkflowResult


@dataclass(frozen=True)
class NextflowCommand:
    argv: tuple[str, ...]
    work_dir: str
    stdout_path: str
    stderr_path: str
    env: dict[str, str] | None = None


class NextflowRunner:
    """Invoke a lightweight Nextflow controller; compute jobs remain in SLURM."""

    def __init__(self, executable: str = "nextflow", controller_root: str | Path | None = None):
        self.executable = executable
        self.controller_root = Path(controller_root or ".nextflow_controller").resolve()

    def build_command(
        self,
        request: WorkflowRequest,
        entrypoint: str,
        params: Mapping[str, Any],
        *,
        work_dir: str | Path,
        stdout_path: str | Path,
        stderr_path: str | Path,
    ) -> NextflowCommand:
        request.validate_paths(require_inputs=False)
        if not entrypoint or entrypoint.startswith("-"):
            raise ContractError("entrypoint must be an explicit Nextflow path")
        argv = [self.executable, "run", entrypoint]
        # ``WorkflowRequest.profile`` describes the execution backend (for
        # example, SLURM versus local). It is not necessarily a Nextflow
        # configuration profile. Only pass -profile when the caller names an
        # actual profile explicitly; the federated config selects its executor
        # directly and does not define a profile named ``slurm``.
        nextflow_profile = params.get("_nextflow_profile")
        if nextflow_profile is not None:
            if (
                not isinstance(nextflow_profile, str)
                or not nextflow_profile
                or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in nextflow_profile)
            ):
                raise ContractError("_nextflow_profile must be a simple Nextflow profile name")
            argv.extend(["-profile", nextflow_profile])
        config_file = params.get("_config_file")
        if config_file:
            argv.extend(["-c", str(Path(config_file).resolve())])
        argv.extend(["-work-dir", str(Path(work_dir).resolve())])
        if request.params.get("resume", True):
            argv.append("-resume")
        for key, value in params.items():
            if key in {"_config_file", "_nextflow_profile"}:
                continue
            if not isinstance(key, str) or not key or key.startswith("-"):
                raise ContractError("Nextflow parameter names must be explicit identifiers")
            if isinstance(value, (dict, list, tuple, set)):
                raise ContractError(f"complex Nextflow parameter is not allowed: {key}")
            # Nextflow's CLI expects lowercase boolean literals. Python's
            # ``str(True)`` produces ``True``, which can be parsed as a string
            # and fail strict boolean checks in the workflow.
            rendered_value = str(value).lower() if isinstance(value, bool) else str(value)
            argv.extend([f"--{key}", rendered_value])
        return NextflowCommand(
            argv=tuple(argv),
            work_dir=str(Path(work_dir).resolve()),
            stdout_path=str(Path(stdout_path).resolve()),
                stderr_path=str(Path(stderr_path).resolve()),
            env=None,
        )

    def run(
        self,
        request: WorkflowRequest,
        command: NextflowCommand,
        *,
        event_logger: EventLogger | None = None,
        expected_outputs: Sequence[str | Path] = (),
    ) -> WorkflowResult:
        if not request.params.get("reuse_workdir_cache", False):
            return self._run_once(
                request,
                command,
                event_logger=event_logger,
                expected_outputs=expected_outputs,
            )

        # Nextflow's resume database and task work directories are shared for
        # this silo/cache version. Do not let two Flower attempts mutate the
        # same cache concurrently.
        work_dir = Path(command.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        lock_path = work_dir / ".federated-nextflow-cache.lock"
        with lock_path.open("a+", encoding="utf-8") as lock_handle:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ContractError(
                    f"another Nextflow attempt is using silo cache {work_dir}"
                ) from exc
            try:
                return self._run_once(
                    request,
                    command,
                    event_logger=event_logger,
                    expected_outputs=expected_outputs,
                )
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _run_once(
        self,
        request: WorkflowRequest,
        command: NextflowCommand,
        *,
        event_logger: EventLogger | None = None,
        expected_outputs: Sequence[str | Path] = (),
    ) -> WorkflowResult:
        work_dir = Path(command.work_dir)
        stdout_path, stderr_path = Path(command.stdout_path), Path(command.stderr_path)
        attempt_id = str(request.params.get("attempt_id", "attempt_001"))
        reuse_cache = bool(request.params.get("reuse_workdir_cache", False))
        command_record = (
            stdout_path.parent / "nextflow_command.json"
            if reuse_cache
            else work_dir / "command.json"
        )
        if command_record.exists() and not request.params.get("resume_attempt", False):
            location = command_record.parent if reuse_cache else work_dir
            raise ContractError(f"immutable workflow attempt already exists: {location}")
        work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        command_record.write_text(
            json.dumps(
                {
                    "argv": list(command.argv),
                    "attempt_id": attempt_id,
                    "work_dir": str(work_dir),
                    "resume": bool(request.params.get("resume", True)),
                    "reuse_workdir_cache": reuse_cache,
                    "preparation_cache_version": request.params.get(
                        "preparation_cache_version"
                    ),
                },
                indent=2,
            )
            + "\n"
        )
        if request.dry_run:
            if event_logger:
                event_logger.emit("workflow_submitted", silo_id=request.silo_id, round_id=request.round_id,
                                  pipeline=request.pipeline, attempt_id=attempt_id, dry_run=True,
                                  command=shlex.join(command.argv), work_dir=str(work_dir))
            return WorkflowResult(
                run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
                round_id=request.round_id, status="completed",
                output_paths={"command": str(command_record)},
                metrics={"dry_run": 1.0},
            )

        started = time.monotonic()
        if event_logger:
            event_logger.emit("workflow_submitted", silo_id=request.silo_id, round_id=request.round_id,
                              pipeline=request.pipeline, attempt_id=attempt_id,
                              command=shlex.join(command.argv), work_dir=str(work_dir))
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
                process = subprocess.Popen(
                    list(command.argv), cwd=work_dir, stdout=stdout, stderr=stderr,
                    start_new_session=True, shell=False,
                    env={**os.environ, **(command.env or {})},
                )
                if event_logger:
                    event_logger.emit("workflow_started", silo_id=request.silo_id, round_id=request.round_id,
                                      pipeline=request.pipeline, pid=process.pid)
                try:
                    # None is an explicit unbounded testing mode. Do not stop
                    # the controller (and its scheduler jobs) based on elapsed
                    # wall time in that profile.
                    exit_code = process.wait(timeout=request.timeout_seconds)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    message = f"Nextflow controller exceeded {request.timeout_seconds}s"
                    if event_logger:
                        event_logger.emit("workflow_timed_out", silo_id=request.silo_id, round_id=request.round_id,
                                          pipeline=request.pipeline, duration=time.monotonic() - started, error=message)
                    return WorkflowResult(
                        run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
                        round_id=request.round_id, status="timed_out", output_paths={
                            "stdout": str(stdout_path), "stderr": str(stderr_path)}, metrics={}, error=message,
                    )
        except OSError as exc:
            message = f"unable to start Nextflow: {exc}"
            if event_logger:
                event_logger.emit("workflow_failed", silo_id=request.silo_id, round_id=request.round_id,
                                  pipeline=request.pipeline, error=message)
            return WorkflowResult(
                run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
                round_id=request.round_id, status="failed", output_paths={}, metrics={}, error=message,
            )

        outputs = {"stdout": str(stdout_path), "stderr": str(stderr_path)}
        missing = [str(Path(path)) for path in expected_outputs if not Path(path).is_file() or Path(path).stat().st_size == 0]
        if exit_code != 0:
            message = f"Nextflow exited with status {exit_code}"
            status = "failed"
        elif missing:
            message = "required output missing or empty: " + ", ".join(missing)
            status = "failed"
        else:
            message = None
            status = "completed"
            outputs.update({f"output_{i}": str(Path(path)) for i, path in enumerate(expected_outputs)})
        if event_logger:
            event_logger.emit("workflow_completed" if status == "completed" else "workflow_failed",
                              silo_id=request.silo_id, round_id=request.round_id, pipeline=request.pipeline,
                              exit_code=exit_code, duration=time.monotonic() - started, output_paths=outputs,
                              error=message)
        return WorkflowResult(
            run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
            round_id=request.round_id, status=status, output_paths=outputs, metrics={
                "exit_code": float(exit_code), "duration_seconds": time.monotonic() - started,
            }, error=message,
        )
