from types import SimpleNamespace

from federated_variant_calling.runners import slurm
from federated_variant_calling.runners.nextflow import NextflowCommand
from federated_variant_calling.schemas import WorkflowRequest


def _run_runner(monkeypatch, tmp_path, *, sacct_responses, squeue_responses):
    request = WorkflowRequest(
        "run", "gatk_vqsr", "AFR", 1, "manifest.tsv", "reference.fa",
        str(tmp_path / "out"), dry_run=False, timeout_seconds=None,
    )
    work = tmp_path / "work"
    command = NextflowCommand(
        ("submit.sh",), str(work), str(work / "stdout.log"), str(work / "stderr.log"),
    )
    responses = {"sacct": iter(sacct_responses), "squeue": iter(squeue_responses)}

    def fake_popen(_argv, *, stdout, **_kwargs):
        stdout.write("qc=12345\n")
        return SimpleNamespace(wait=lambda timeout=None: 0)

    def fake_run(argv, **_kwargs):
        return next(responses[argv[0]])

    monkeypatch.setattr(slurm.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(slurm.subprocess, "run", fake_run)
    monkeypatch.setattr(slurm.time, "sleep", lambda _seconds: None)
    runner = slurm.SlurmSubmissionRunner(poll_seconds=0)
    return runner.run(request, command)


def _completed_process(stdout="", *, returncode=0, stderr=""):
    return slurm.subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


def test_empty_sacct_waits_while_squeue_confirms_pending_job(monkeypatch, tmp_path):
    result = _run_runner(
        monkeypatch, tmp_path,
        sacct_responses=[_completed_process(), _completed_process("COMPLETED|0:0\n")],
        squeue_responses=[_completed_process("PENDING\n")],
    )

    assert result.status == "completed"
    assert result.output_paths["slurm_job_id"] == "12345"


def test_empty_sacct_and_empty_squeue_fail_clearly(monkeypatch, tmp_path):
    result = _run_runner(
        monkeypatch, tmp_path,
        sacct_responses=[_completed_process()],
        squeue_responses=[_completed_process()],
    )

    assert result.status == "failed"
    assert "sacct returned no record" in (result.error or "")
    assert "squeue could not find active job" in (result.error or "")


def test_empty_sacct_and_failed_squeue_query_fail_clearly(monkeypatch, tmp_path):
    result = _run_runner(
        monkeypatch, tmp_path,
        sacct_responses=[_completed_process()],
        squeue_responses=[_completed_process(returncode=1, stderr="scheduler unavailable")],
    )

    assert result.status == "failed"
    assert "squeue query failed" in (result.error or "")
    assert "scheduler unavailable" in (result.error or "")
