"""Typed adapter for the checked-in GATK joint VQSR workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..monitoring.events import EventLogger
from ..runners.nextflow import NextflowCommand
from ..runners.slurm import SlurmSubmissionRunner
from ..schemas import ContractError, WorkflowRequest, WorkflowResult
from .base import WorkflowAdapter


class GatkVqsrAdapter(WorkflowAdapter):
    allowed_params = {
        "reference_fai", "reference_dict", "truth_vcf", "truth_vcf_tbi",
        "training_vcf", "training_vcf_tbi", "known_sites_vcf", "known_sites_vcf_tbi",
        "intervals", "sample_map", "gvcf_root", "gatk_image", "rtg_sdf",
        "snp_tranche", "indel_tranche", "annotations", "resume", "config_file", "attempt_id", "resume_attempt", "expected_outputs",
    }

    def __init__(self, entrypoint: str | Path, runner=None):
        self.entrypoint = str(Path(entrypoint).resolve())
        self.runner = runner or SlurmSubmissionRunner()

    def _params(self, request: WorkflowRequest) -> dict[str, Any]:
        unknown = set(request.params) - self.allowed_params
        if unknown:
            raise ContractError(f"unsupported GATK parameters: {sorted(unknown)}")
        if request.initial_checkpoint_path:
            raise ContractError("unsupported_parameter: GATK has no model checkpoint input")
        config_file = request.params.get("config_file")
        if not config_file:
            raise ContractError("config_file is required because the checked-in GATK entrypoint is a shell/SLURM pipeline")
        return {"config_file": str(Path(config_file).expanduser().resolve())}

    def run(self, request: WorkflowRequest, *, event_logger: EventLogger | None = None) -> WorkflowResult:
        if request.pipeline != "gatk_vqsr":
            raise ContractError("GatkVqsrAdapter received a non-GATK request")
        request.validate_paths(require_inputs=not request.dry_run)
        attempt_id = str(request.params.get("attempt_id", "attempt_001"))
        work_dir = Path(request.output_root) / "controller" / f"round_{request.round_id:03d}" / attempt_id
        config_file = self._params(request)["config_file"]
        if not request.dry_run and not Path(config_file).is_file():
            raise ContractError(f"config_file does not exist: {config_file}")
        command = NextflowCommand(
            argv=("bash", self.entrypoint), work_dir=str(work_dir.resolve()),
            stdout_path=str((work_dir / "stdout.log").resolve()),
            stderr_path=str((work_dir / "stderr.log").resolve()),
            env={"CONFIG_FILE": config_file},
        )
        expected = request.params.get("expected_outputs", [])
        if isinstance(expected, str):
            expected = [expected]
        return self.runner.run(request, command, event_logger=event_logger, expected_outputs=expected)
