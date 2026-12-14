"""ProfileLens configuration and local benchmark launches."""

import json
import subprocess
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from Magpie.modes.benchmark import trace_observer, workspace
from Magpie.modes.benchmark.benchmarker import BenchmarkMode
from Magpie.modes.benchmark.config import BenchmarkConfig
from Magpie.modes.benchmark.profilelens_request import trace_window
from Magpie.modes.benchmark.replay import Replay
from Magpie.modes.benchmark.tracelens_inference import TraceLensInferencePipeline


def profiled(**overrides):
    settings = {
        "framework": "vllm",
        "model": "demo",
        "run_mode": "local",
        "profiler": {"profilelens": {"enabled": True}},
    }
    return BenchmarkConfig.from_dict({**settings, **overrides})


@pytest.mark.parametrize(
    "options, error",
    [
        ({"run_mode": "docker"}, "local"),
        ({"profiler": {"profilelens": {"bogus": True}}}, "Unknown profilelens"),
        (
            {
                "client_command": "python load.py",
                "envs": {"BENCHMARK_BASE_URL": "http://other"},
            },
            "BENCHMARK_BASE_URL",
        ),
        ({"server_lifecycle": {"enabled": True}}, "server_lifecycle"),
        ({"envs": {"BENCHMARK_BASE_URL": "http://other"}}, "BENCHMARK_BASE_URL"),
        ({"workload_command": "python run.py", "profiler": {}}, "requires profiler"),
        ({"client_command": "load", "envs": {"TP": 1}}, "client_command needs"),
        ({"workload_command": "bash run.sh"}, "Python interpreter"),
        (
            {"workload_command": "python run.py", "client_command": "load"},
            "client_command",
        ),
        ({"profiler": {"profilelens": {"enabled": True, "top_k": 0}}}, "top_k"),
    ],
)
def test_reject_unsupported_profilelens_launch(options, error):
    with pytest.raises(ValueError, match=error):
        profiled(**options)


@pytest.mark.parametrize("framework", ["vllm", "sglang"])
def test_custom_client_controls_the_profile_window(tmp_path, framework):
    cfg = profiled(
        framework=framework,
        client_command="python client.py",
        envs={"CONC": 4, "ISL": 128, "OSL": 32, "NUM_PROMPTS": 12},
    )
    prepared = TraceLensInferencePipeline(cfg).prepare(tmp_path)
    assert cfg.profiler.torch_profiler.enabled
    assert cfg.profiler.profilelens.top_k == 3
    assert cfg.get_env_vars()["MAGPIE_CLIENT_COMMAND"] == cfg.client_command
    assert cfg.envs["NUM_PROMPTS"] == 12
    assert cfg.to_dict()["client_command"] == cfg.client_command
    assert prepared["roi"]["boundary"] == "profiler_start_stop"
    if framework == "sglang":
        assert "num_steps" not in json.loads(cfg.envs["MAGPIE_START_WINDOW_BODY"])


def test_explicit_window_survives_tracelens_setup(tmp_path):
    cfg = profiled(
        client_command="python client.py",
        profiler={"profilelens": {"enabled": True}, "tracelens": {"enabled": True}},
        envs={
            "CONC": 4,
            "ISL": 128,
            "OSL": 32,
            "EXTRA_VLLM_ARGS": "--profiler-config.delay_iterations 2 --profiler-config.max_iterations=12",
        },
    )
    roi = TraceLensInferencePipeline(cfg).prepare(tmp_path)["roi"]
    assert (roi["delay_steps"], roi["steps"]) == (2, 12)


@pytest.mark.parametrize("available", [True, False])
def test_served_hooks_are_isolated_from_client_and_replay(
    tmp_path, monkeypatch, available, caplog
):
    cfg = profiled(inferencex_path=str(tmp_path), envs={"tp": 2})
    mode = BenchmarkMode(cfg, output_dir=str(tmp_path))
    script = Path(__file__).parents[3] / "Magpie/scripts/benchmark/vllm_mi300x.sh"
    monkeypatch.setattr(mode, "_get_benchmark_script", lambda _: str(script))
    monkeypatch.setenv("PYTHONPATH", "/engine")

    def setup(argv, **kwargs):
        assert json.loads(Path(argv[5]).read_text())["ranks"] == 2
        if not available:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        result = {
            "schema": trace_observer.SETUP_RESULT_SCHEMA,
            "status": "ready",
            "environment": {
                "prepend_path": {"PYTHONPATH": ["/hooks"]},
                "unset": ["PROFILELENS_PHASE2"],
            },
        }
        Path(argv[-1]).write_text(json.dumps(result))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", setup)
    _, env = mode._build_local_command(tmp_path, "mi300x")
    if available:
        assert env["MAGPIE_SERVER_ENV_PYTHONPATH"] == "/hooks:/engine"
    else:
        assert "MAGPIE_SERVER_ENV_PYTHONPATH" not in env
        assert trace_observer.read_receipt(tmp_path)["timed_out"]
        assert "receipt.json" in caplog.text
    assert env["PYTHONPATH"] == "/engine"
    assert "MAGPIE_SERVER_ENV_PYTHONPATH" not in mode._replay.env


def test_native_workload_needs_trace_hooks(tmp_path, monkeypatch):
    cfg = profiled(
        workload_command=[sys.executable, "run.py"],
        profiler={"profilelens": {"enabled": True, "python": sys.executable}},
    )
    failed = subprocess.CompletedProcess([], 1, stderr="ProfileLens unavailable")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=failed))
    result = BenchmarkMode(cfg, output_dir=str(tmp_path)).run()
    assert not result.success and "ProfileLens unavailable" in result.errors[0]


def test_workspaces_do_not_share_trace_files(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "datetime", Mock(now=lambda: datetime(2026, 1, 1)))
    manager = workspace.WorkspaceManager(str(tmp_path), framework="vllm")
    first = manager.create()
    (first / "torch_trace/stale.json.gz").touch()
    second = manager.create()
    assert second != first and not list((second / "torch_trace").iterdir())


def test_served_traces_never_guess_between_exports(tmp_path):
    cfg = profiled(envs={"TP": 2})
    traces = tmp_path / "torch_trace"
    traces.mkdir()
    for name in ("old-rank0", "new-rank0", "run-rank1"):
        (traces / f"{name}.pt.trace.json.gz").touch()
    window = trace_window(cfg, tmp_path)
    assert window.missing == [0]
    assert window.exports == {1: traces / "run-rank1.pt.trace.json.gz"}
    assert window.diagnostics[0]["code"] == "ambiguous_original_trace"

    # A hook record disambiguates rank 0. An unrecorded rank must stay missing.
    exports = trace_observer.observer_dir(tmp_path) / "evidence/exports"
    exports.mkdir(parents=True)
    selected = traces / "new-rank0.pt.trace.json.gz"
    record = {
        "schema": trace_observer.EXPORT_SCHEMA,
        "run_id": window.run_id,
        "pid": 123,
        "exported_unix": 1,
        "trace_path": str(selected),
        "trace_sha256": sha256(selected.read_bytes()).hexdigest(),
    }
    (exports / "worker.json").write_text(json.dumps(record))
    assert trace_window(cfg, tmp_path).exports == {0: selected}
    selected.write_bytes(b"replaced")
    assert not trace_window(cfg, tmp_path).exports


@pytest.mark.parametrize("completed", [4, 2])
def test_server_replay_requires_the_original_load(tmp_path, completed):
    client = """
import json, os, pathlib
capture = pathlib.Path(os.environ["MAGPIE_COUNTER_DIR"])
assert os.environ["MAGPIE_COUNTER_ARG_0"] == "instrument"
(capture / "ready").touch()
(capture / "armed").touch()
result = pathlib.Path(os.environ["RESULT_DIR"]) / "inferencex_result.json"
result.write_text(json.dumps({"completed": int(os.environ["COMPLETED"])}))
"""
    replay = Replay(
        [sys.executable, "-c", client],
        {"RESULT_DIR": str(tmp_path), "NUM_PROMPTS": "4", "COMPLETED": str(completed)},
    )
    capture = tmp_path / "capture"
    if completed == 4:
        assert replay(["instrument"], capture, 30) == 0
    else:
        with pytest.raises(ValueError, match="original client load"):
            replay(["instrument"], capture, 30)
    assert (capture / "finish").is_file()
    with pytest.raises(ValueError, match="earlier workload"):
        replay(["instrument"], capture, 30)
