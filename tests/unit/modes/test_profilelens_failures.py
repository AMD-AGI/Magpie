"""ProfileLens failures must not invalidate completed benchmark results."""

import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from Magpie.modes.benchmark import profilelens_request as report
from Magpie.modes.benchmark.config import BenchmarkConfig
from Magpie.modes.benchmark.result import BenchmarkResult


@pytest.mark.parametrize("cleanup", ["stopped", "unresolved", "timeout"])
def test_timeout_requests_worker_cleanup(monkeypatch, tmp_path, cleanup):
    cfg = BenchmarkConfig(
        framework="vllm",
        model="demo",
        run_mode="local",
        envs={"CONC": 4, "NUM_PROMPTS": 8, "EXTRA_VLLM_ARGS": "--dtype bfloat16"},
        profiler={"profilelens": {"enabled": True}},
    )
    traces = tmp_path / "torch_trace"
    traces.mkdir()
    (traces / "worker.json.gz").touch()
    (tmp_path / "benchmark_stdout.log").write_text(
        "Namespace(model='demo', backend='vllm', base_url='http://localhost:8000', "
        "num_prompts=8, max_concurrency=4, seed=321, num_warmups=2)\n"
    )
    executable = tmp_path / "vllm"
    executable.write_text(f"#!{sys.executable}\n")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    worker = Mock()
    worker.poll.return_value = None
    expired = subprocess.TimeoutExpired("prepare", 1)
    worker.wait.side_effect = (
        [expired, expired, 0] if cleanup == "unresolved" else [expired, 0]
    )
    kill = Mock()
    monkeypatch.setattr(report.os, "killpg", kill)
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=worker))

    def run(argv, **kwargs):
        if argv[1] == "-c":
            return subprocess.CompletedProcess(argv, 0, stdout="1.0")
        assert argv[-2] == "--stop"
        if cleanup == "timeout":
            raise subprocess.TimeoutExpired(argv, 1)
        remaining = [{"pid": 42, "name": "worker"}] if cleanup == "unresolved" else []
        response = {"status": cleanup, "lives": [{"remaining": remaining}]}
        return subprocess.CompletedProcess(
            argv, 4 if remaining else 0, json.dumps(response).encode()
        )

    monkeypatch.setattr(subprocess, "run", run)
    result = BenchmarkResult(success=True)
    report.run_after_benchmark(
        cfg, tmp_path, result, preprocess={"roi": {"boundary": "profiler_start_stop"}}
    )
    assert result.success and result.profilelens["status"] == "failed"
    worker.terminate.assert_called_once()
    request = json.loads((tmp_path / "profilelens/request.json").read_text())
    profile = request["workload"]["profile"]
    assert (profile["dtype"], profile["seed"], profile["requests"]) == (
        "bfloat16",
        321,
        8,
    )
    gaps = {gap["code"] for gap in result.profilelens["gaps"]}
    assert "timeout" in gaps
    if cleanup == "unresolved":
        kill.assert_called_once_with(worker.pid, report.signal.SIGKILL)
        assert "pid 42" in result.get_summary()
    elif cleanup == "timeout":
        assert "stop_no_answer" in gaps
    else:
        assert gaps == {"no_result", "timeout"}


def test_stale_or_interrupted_report_is_not_final(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(
        json.dumps(
            {
                "schema": report.RESULT_SCHEMA,
                "run_id": "run1",
                "status": "prepared",
                "final": False,
                "report": "../older/report.html",
            }
        )
    )
    assert report.read_result(tmp_path, run_id="run2")["status"] == "failed"
    saved = report.read_result(tmp_path, run_id="run1", timed_out=True)
    assert saved["status"] == "interrupted"
    assert saved["report"] is None
    assert {gap["code"] for gap in saved["gaps"]} == {"no_final_result", "timeout"}
