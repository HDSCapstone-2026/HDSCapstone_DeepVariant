"""Execution-only adapter for the current centralized DeepVariant workflow."""

from __future__ import annotations

from pathlib import Path

from ..monitoring.events import EventLogger
from ..runners.nextflow import NextflowRunner
from ..schemas import ContractError, WorkflowRequest, WorkflowResult
from .base import WorkflowAdapter


class DeepVariantAdapter(WorkflowAdapter):
    """Map only parameters exposed by dv_central_pipeline.nf/nextflow.config.

    The current workflow has no per-round output-root or global-checkpoint
    contract.  It therefore fails closed for execution requests rather than
    pretending that a fixed centralized path is a federated round artifact.
    """

    exposed_params = {
        "ref_path", "ref_fai_path", "training_samples", "eval_samples", "samples",
        "truth_vcf", "truth_vcf_tbi", "training_confident_bed", "confident_bed",
        "cram_base", "cert_path", "resume", "attempt_id", "resume_attempt",
    }

    def __init__(self, entrypoint: str | Path, runner: NextflowRunner | None = None):
        self.entrypoint = str(Path(entrypoint).resolve())
        self.runner = runner or NextflowRunner()

    def run(self, request: WorkflowRequest, *, event_logger: EventLogger | None = None) -> WorkflowResult:
        if request.pipeline != "deepvariant":
            raise ContractError("DeepVariantAdapter received a non-DeepVariant request")
        unknown = set(request.params) - self.exposed_params
        if unknown:
            raise ContractError(f"unsupported DeepVariant parameters: {sorted(unknown)}")
        unsupported = []
        if request.initial_checkpoint_path:
            unsupported.append("initial_checkpoint_path")
        # The checked-in workflow publishes to fixed relative paths and does
        # not expose an output-root or silo/round transaction parameter.
        unsupported.append("output_root")
        message = "unsupported_parameter: current DeepVariant workflow does not expose " + ", ".join(unsupported)
        if request.dry_run:
            return WorkflowResult(run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
                                  round_id=request.round_id, status="failed", output_paths={}, metrics={}, error=message)
        request.validate_paths(require_inputs=True)
        return WorkflowResult(run_id=request.run_id, pipeline=request.pipeline, silo_id=request.silo_id,
                              round_id=request.round_id, status="failed", output_paths={}, metrics={}, error=message)
