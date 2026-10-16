from pathlib import Path
import pytest

from federated_variant_calling.schemas import ContractError, WorkflowRequest, WorkflowResult
from federated_variant_calling.adapters.deepvariant import DeepVariantAdapter
from federated_variant_calling.adapters.gatk import GatkVqsrAdapter


def test_request_normalizes_and_checks_identity(tmp_path):
    request = WorkflowRequest(
        run_id="run_1", pipeline="gatk_vqsr", silo_id="AFR", round_id=1,
        manifest_path=str(tmp_path / "manifest.tsv"), reference_path=str(tmp_path / "ref.fa"),
        output_root=str(tmp_path / "out"), input_root=str(tmp_path), dry_run=True,
    )
    assert Path(request.output_root).is_absolute()
    with pytest.raises(ContractError):
        WorkflowRequest("bad id", "gatk_vqsr", "AFR", 1, "m", "r", "o")


def test_result_requires_error_for_failure():
    with pytest.raises(ContractError):
        WorkflowResult("run", "deepvariant", "AFR", 0, "failed", {}, {})


def test_adapters_keep_workflow_results_out_of_fedavg(tmp_path):
    request = WorkflowRequest(
        "run", "gatk_vqsr", "AFR", 0, "manifest.tsv", "ref.fa", str(tmp_path / "out"),
        params={"config_file": str(tmp_path / "config.sh")}, dry_run=True,
    )
    gatk_result = GatkVqsrAdapter(tmp_path / "submit_pipeline.sh").run(request)
    assert gatk_result.status == "completed"
    deepvariant = WorkflowRequest("run", "deepvariant", "AFR", 0, "manifest.tsv", "ref.fa",
                                  str(tmp_path / "out"), dry_run=True)
    deepvariant_result = DeepVariantAdapter(tmp_path / "pipeline.nf").run(deepvariant)
    assert deepvariant_result.status == "failed"
    assert "unsupported_parameter" in (deepvariant_result.error or "")
