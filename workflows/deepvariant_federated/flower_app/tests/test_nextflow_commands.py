from pathlib import Path

from federated_variant_calling.runners.nextflow import NextflowRunner
from federated_variant_calling.schemas import WorkflowRequest


def test_command_is_an_argument_array(tmp_path):
    request = WorkflowRequest("run", "gatk_vqsr", "AFR", 1, "m.tsv", "ref.fa", str(tmp_path / "out"))
    command = NextflowRunner().build_command(
        request, "workflow.nf", {"samples": "safe value", "reference": "ref.fa"},
        work_dir=tmp_path / "work", stdout_path=tmp_path / "out.log", stderr_path=tmp_path / "err.log",
    )
    assert command.argv[0:2] == ("nextflow", "run")
    assert "safe value" in command.argv
    assert all(";" not in item for item in command.argv)

