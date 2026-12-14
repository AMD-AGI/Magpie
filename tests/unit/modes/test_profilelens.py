import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from Magpie.modes.benchmark import (
    profilelens_request,
    profilelens_runtime,
    workload_command,
)
from Magpie.modes.benchmark.benchmarker import BenchmarkMode
from Magpie.modes.benchmark.config import BenchmarkConfig


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_profilelens_installs_once_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    installs = []

    def run(argv, **kwargs):
        if "-c" in argv:
            ready = argv[0] != sys.executable and bool(installs)
            return subprocess.CompletedProcess(argv, 0 if ready else 1)
        if "pip" in argv:
            installs.append(argv)
        else:
            python = Path(argv[-1]) / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch(mode=0o755)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", run)
    python = profilelens_runtime.ensure_profilelens()
    assert profilelens_runtime.ensure_profilelens() == python
    assert len(installs) == 1 and installs[0][0] == python
    assert "git+https://github.com/AMD-AGI/ProfileLens.git@main" in installs[0]


@pytest.mark.parametrize("outcome", ["complete", "changed_plan", "failed_workload"])
def test_profilelens_workload_replay(monkeypatch, tmp_path, outcome):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BENCHMARK_BASE_URL", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    command = [
        sys.executable,
        "run.py",
        "--note",
        "a b",
        "--api-key",
        "example",
        "--max-tokens",
        "32",
    ]
    config = BenchmarkConfig(
        framework="vllm",
        model="demo",
        run_mode="local",
        workload_command=command,
        envs={"TP": 1, "TOY_API_KEY": "fixture"},
        profiler={"profilelens": {"enabled": True, "top_k": 2}},
    )
    trace = tmp_path / "worker.json"
    calls = []

    def prepare_trace(argv, **kwargs):
        if argv[1] == "-c":  # Framework version lookup in the workload interpreter.
            return subprocess.CompletedProcess(argv, 0, stdout="1.0")
        assert argv[3:5] == ["served", "prepare-trace"]
        calls.append("hooks")
        setup = json.loads(Path(argv[5]).read_text())
        exports = Path(setup["evidence_root"]) / "exports"
        exports.mkdir(parents=True)
        hooks = {
            "PROFILELENS_OBSERVER_RUN_ID": setup["run_id"],
            "PROFILELENS_EXPORT_DIR": str(exports),
        }
        result = {
            "schema": "profilelens-trace-setup-result/1",
            "status": "ready",
            "environment": {"set": hooks, "unset": ["PROFILELENS_PHASE2"]},
        }
        Path(argv[-1]).write_text(json.dumps(result))
        return subprocess.CompletedProcess(argv, 0)

    def run_workload(argv, env, cwd, timeout):
        assert env["TOY_API_KEY"] == "fixture"
        assert Path(cwd) == tmp_path
        if argv == command:
            calls.append("trace")
            if outcome == "failed_workload":
                return {
                    "returncode": 1,
                    "timed_out": False,
                    "stdout": "",
                    "stderr": "failed",
                    "started_unix": 1,
                }
            event = {"cat": "kernel", "name": "gemm", "ph": "X", "ts": 1, "dur": 5}
            trace.write_text(json.dumps({"traceEvents": [event]}))
            record = {
                "schema": "profilelens-trace-export/1",
                "run_id": env["PROFILELENS_OBSERVER_RUN_ID"],
                "pid": 123,
                "exported_unix": 2,
                "trace_path": str(trace),
                "trace_sha256": digest(trace),
            }
            (Path(env["PROFILELENS_EXPORT_DIR"]) / "123-0.json").write_text(
                json.dumps(record)
            )
        else:
            calls.append("replay")
            assert "PROFILELENS_EXPORT_DIR" not in env
            assert argv[1:4] == ["-I", "-m", "profilelens.serving.instrument"]
            assert argv[4] == digest(Path(argv[5]))
            assert argv[6:] == command
        return {
            "returncode": 0,
            "timed_out": False,
            "started_unix": 1,
            "stdout": "",
            "stderr": "",
        }

    def report_stage(argv, cwd, env, stream, timeout):
        option, path = argv[-2], Path(argv[-1])
        calls.append(option)
        request = json.loads(path.read_text())
        assert request["window"]["traces"] == [{"rank": 0, "path": str(trace)}]
        assert request["roi"]["boundary"] == "profiler_start_stop"
        assert request["report"]["top_k"] == 2
        assert request["counters"] == {"mode": "caller"}
        out = path.parent / request["out"]
        capture = out / "capture"
        plan = capture / "plan.json"
        identity = {"run_id": request["run_id"], "request_sha256": digest(path)}
        result = {"schema": "profilelens-result/3", **identity}
        if option == "--prepare":
            capture.mkdir(parents=True)
            plan.write_text(json.dumps({**identity, "out": str(capture)}))
            result.update(
                status="prepared", final=False, capture_plan={"sha256": digest(plan)}
            )
            if outcome == "changed_plan":
                plan.write_text("{}")
        else:
            assert option == "--finalize"
            assert json.loads((capture / "exit.json").read_text()) == {
                **identity,
                "returncode": 0,
                "plan_sha256": digest(plan),
            }
            (out / "report.html").write_text("Kernel report")
            result.update(
                status="complete",
                final=True,
                report="report.html",
                ranking={"owner": "profilelens", "targets": "targets.json"},
            )
        (out / "result.json").write_text(json.dumps(result))
        return 0

    monkeypatch.setattr(profilelens_runtime, "_ready", lambda python: True)
    monkeypatch.setattr(subprocess, "run", prepare_trace)
    monkeypatch.setattr(workload_command, "run", run_workload)
    monkeypatch.setattr(profilelens_request, "_report_process", report_stage)
    result = BenchmarkMode(config, output_dir=str(tmp_path)).run()

    if outcome == "failed_workload":
        assert not result.success and calls == ["hooks", "trace"]
        assert result.profilelens["status"] == "not_run"
        return

    assert result.success
    workspace = Path(result.workspace_dir)
    saved = json.loads((workspace / "benchmark_report.json").read_text())["profilelens"]
    if outcome == "changed_plan":
        assert calls == ["hooks", "trace", "--prepare"]
        assert saved["status"] == "failed"
        assert "plan changed" in saved["gaps"][0]["reason"]
    else:
        assert calls == ["hooks", "trace", "--prepare", "replay", "--finalize"]
        assert saved["status"] == "complete"
        assert saved["ranked_by"] == "profilelens"
        assert saved["report"] == "profilelens/report/report.html"
        assert (workspace / saved["report"]).is_file()
        assert saved["report"] in (workspace / "summary.txt").read_text()
