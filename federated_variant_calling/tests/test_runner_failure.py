import sys

from federated_variant_calling.runners.nextflow import NextflowCommand, NextflowRunner
from federated_variant_calling.schemas import WorkflowRequest


def test_failed_controller_is_visible(tmp_path):
    request = WorkflowRequest("run", "gatk_vqsr", "AFR", 1, "m.tsv", "ref.fa", str(tmp_path / "out"), dry_run=False)
    work = tmp_path / "work"
    result = NextflowRunner().run(
        request,
        NextflowCommand((sys.executable, "-c", "raise SystemExit(1)"), str(work),
                        str(work / "stdout.log"), str(work / "stderr.log")),
    )
    assert result.status == "failed"
    assert "status 1" in (result.error or "")


def test_attempt_directory_collision_is_rejected(tmp_path):
    request = WorkflowRequest("run", "gatk_vqsr", "AFR", 1, "m.tsv", "ref.fa", str(tmp_path / "out"))
    work = tmp_path / "work"
    command = NextflowCommand(("/bin/true",), str(work), str(work / "stdout.log"), str(work / "stderr.log"))
    NextflowRunner().run(request, command)
    try:
        NextflowRunner().run(request, command)
    except ValueError as exc:
        assert "immutable workflow attempt" in str(exc)
    else:
        raise AssertionError("attempt collision was accepted")
