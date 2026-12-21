import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from Magpie.modes.benchmark import benchmarker
from Magpie.modes.benchmark.benchmarker import BenchmarkMode
from Magpie.modes.benchmark.config import (
    BenchmarkConfig,
    GapAnalysisConfig,
    GpuSelectionConfig,
    ProfilerConfig,
    RayConfig,
    ServerLifecycleConfig,
    TorchProfilerConfig,
)
from Magpie.modes.benchmark.result import (
    BenchmarkResult,
    KernelMetrics,
    LatencyMetrics,
    ThroughputMetrics,
)
from Magpie.utils.gpu import GPUVendor


@pytest.fixture(autouse=True)
def allow_mock_local_launches(monkeypatch):
    monkeypatch.setattr(benchmarker, "require_pidfd_cleanup", lambda: None)


def make_config(tmp_path, **changes):
    values = {
        "framework": "vllm",
        "model": "demo",
        "run_mode": "local",
        "runner_type": "mi300x",
        "inferencex_path": str(tmp_path / "InferenceX"),
        "profiler": ProfilerConfig(torch_profiler=TorchProfilerConfig(enabled=False)),
    }
    values.update(changes)
    return BenchmarkConfig(**values)


def successful_result():
    return BenchmarkResult(
        success=True,
        throughput=ThroughputMetrics(request_throughput=2),
        latency=LatencyMetrics(ttft_mean=3),
    )


@pytest.mark.parametrize(
    "script,endpoint,client_only",
    [
        ("sglang_mi355x.sh", "http://server:8000", True),
        ("sglang_mi355x.sh", "", False),
        ("custom.sh", "http://server:8000", False),
    ],
)
def test_run_http_client_without_gpus(monkeypatch, tmp_path, script, endpoint, client_only):
    config = make_config(
        tmp_path, framework="sglang", runner_type="mi355x", run_mode="docker",
        docker_image="image:test", benchmark_script=script,
        gpu_selection=GpuSelectionConfig(auto=True),
        envs={"BENCHMARK_BASE_URL": endpoint},
    )
    benchmarks = Path(config.inferencex_path) / "benchmarks"
    benchmarks.mkdir(parents=True)
    (benchmarks / "custom.sh").write_text("#!/bin/bash\n")
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_select_image", lambda: "image:test")

    def no_gpus(**kwargs):
        raise RuntimeError("no GPUs on this host")

    def no_detection():
        pytest.fail("HTTP-only clients must not detect GPUs")

    monkeypatch.setattr(benchmarker, "find_idle_gpus", no_gpus)
    monkeypatch.setattr(benchmarker, "detect_gpu", no_detection)

    def execute(command, workspace):
        assert "nofile=65536:65536" in command
        assert "--privileged" not in command and "--gpus" not in command
        (workspace / "inferencex_result.json").write_text("{}")
        return successful_result(), "", ""

    monkeypatch.setattr(mode, "_execute_benchmark", execute)
    monkeypatch.setattr(
        benchmarker.ResultParser, "parse_inferencex_result",
        lambda *args, **kwargs: successful_result(),
    )
    result = mode.run()
    assert result.success is client_only
    if not client_only:
        assert any("no GPUs on this host" in error for error in result.errors)


def test_run_local_happy_path(monkeypatch, tmp_path):
    config = make_config(tmp_path)
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )

    def execute(_cmd, _env, workspace):
        (workspace / "inferencex_result.json").write_text("{}")
        return successful_result(), "stdout", ""

    monkeypatch.setattr(mode, "_execute_local_benchmark", execute)
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_inferencex_result",
        lambda *a, **k: successful_result(),
    )
    result = mode.run("local-task")
    assert result.success is True
    assert result.framework == "vllm"
    assert result.workspace_dir
    assert mode._task_id == "local-task"


def test_run_eval_only_succeeds_without_throughput(monkeypatch, tmp_path):
    config = make_config(tmp_path, envs={"EVAL_ONLY": "true"})
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )

    def execute(_cmd, _env, workspace):
        (workspace / "accuracy_report.json").write_text(
            json.dumps(
                {
                    "status": "COMPLETED",
                    "provider": "lm-eval",
                    "tasks": {
                        "gsm8k": {
                            "metrics": {"exact_match,strict-match": 1.0},
                            "samples": 1,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        failed = BenchmarkResult(success=False)
        failed.errors.append("Docker command failed with code 1")
        return failed, "", "inferencex_result.json not found"

    monkeypatch.setattr(mode, "_execute_local_benchmark", execute)
    result = mode.run("eval-only")
    assert result.success is True
    assert not any("inferencex_result.json not found" in err for err in result.errors)


def test_run_eval_only_rejects_error_report_with_partial_tasks(monkeypatch, tmp_path):
    config = make_config(tmp_path, envs={"EVAL_ONLY": "true"})
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )

    def execute(_cmd, _env, workspace):
        (workspace / "accuracy_report.json").write_text(
            json.dumps(
                {
                    "status": "ERROR",
                    "provider": "lm-eval",
                    "tasks": {
                        "gsm8k": {
                            "metrics": {"exact_match,strict-match": 1.0},
                            "samples": 1,
                        }
                    },
                    "error": "lm-eval exited with code 17",
                }
            ),
            encoding="utf-8",
        )
        failed = BenchmarkResult(success=False)
        failed.errors.append("Docker command failed with code 17")
        return failed, "", "lm-eval exited with code 17"

    monkeypatch.setattr(mode, "_execute_local_benchmark", execute)
    result = mode.run("eval-only-error")
    assert result.success is False


def test_run_docker_with_trace_analysis(monkeypatch, tmp_path):
    profile = ProfilerConfig()
    profile.tracelens.enabled = True
    profile.tracelens.analysis_mode = "pytorch"
    config = make_config(
        tmp_path, run_mode="docker", docker_image="image:test", profiler=profile
    )
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )
    monkeypatch.setattr(mode, "_select_image", lambda: "image:test")
    monkeypatch.setattr(mode, "_build_docker_command", lambda **kwargs: ["docker"])

    def execute(_cmd, workspace):
        (workspace / "inferencex_result.json").write_text("{}")
        (workspace / "torch_trace" / "rank0.json.gz").write_text("trace")
        return successful_result(), "", ""

    monkeypatch.setattr(mode, "_execute_benchmark", execute)
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_inferencex_result",
        lambda *a, **k: successful_result(),
    )
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_torch_trace",
        lambda path: [KernelMetrics("gemm", 1, 100, 1)],
    )
    monkeypatch.setattr(
        mode, "_run_tracelens_analysis", lambda *args: {"enabled": True}
    )
    result = mode.run()
    assert result.success is True
    assert result.top_bottlenecks == ["gemm"]
    assert result.tracelens_analysis == {"enabled": True}


def test_run_docker_dispatches_to_server_lifecycle(monkeypatch, tmp_path):
    config = make_config(
        tmp_path,
        run_mode="docker",
        docker_image="image:test",
        benchmark_script="sglang_mi355x.sh",
        server_lifecycle=ServerLifecycleConfig(
            enabled=True,
            pid_dir=str(tmp_path / "state"),
        ),
    )
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: False)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/sglang_mi355x.sh"
    )
    monkeypatch.setattr(mode, "_select_image", lambda: "image:test")
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        (kwargs["workspace"] / "inferencex_result.json").write_text("{}")
        return successful_result(), "", ""

    monkeypatch.setattr(mode, "_execute_docker_benchmark_with_reuse", execute)
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_inferencex_result",
        lambda *a, **k: successful_result(),
    )

    result = mode.run("docker-lifecycle")

    assert result.success is True
    assert calls[0]["docker_image"] == "image:test"
    assert calls[0]["runner_type"] == "mi300x"


def inference_profile():
    profile = ProfilerConfig()
    profile.tracelens.enabled = True
    profile.tracelens.analysis_mode = "inference"
    profile.gpu_monitor.enabled = False
    return profile


def prepare_run_mode(monkeypatch, mode):
    monkeypatch.setattr(benchmarker, "ensure_inferencex_available", lambda path: path)
    monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
    monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )
    monkeypatch.setattr(mode, "_select_image", lambda: "image:test")


@pytest.mark.parametrize(
    "agentx,analysis_mode", [(None, "inference"), ("enable", "pytorch")]
)
def test_run_tracelens_runtime_setup_failure(
    monkeypatch, tmp_path, agentx, analysis_mode
):
    profile = inference_profile()
    profile.tracelens.analysis_mode = analysis_mode
    mode = BenchmarkMode(
        make_config(
            tmp_path,
            run_mode="docker",
            docker_image="image:test",
            profiler=profile,
            agentx=agentx,
        ),
        output_dir=str(tmp_path / "results"),
    )
    prepare_run_mode(monkeypatch, mode)
    monkeypatch.setattr(benchmarker, "resolve_agentx_recipe", lambda *a, **kw: None)
    monkeypatch.setattr(benchmarker, "ensure_agentx_dependencies", lambda *a: None)
    monkeypatch.setattr(mode, "_normalize_agentx_extra_args", lambda: None)
    monkeypatch.setattr(
        benchmarker,
        "prepare_tracelens_runtime_image",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("patch failed")),
    )
    result = mode.run()
    assert result.success is False
    assert "runtime image setup failed" in result.errors[0]
    assert result.tracelens_analysis["runtime_error"] == "patch failed"


def test_run_tracelens_preprocess_failure(monkeypatch, tmp_path):
    mode = BenchmarkMode(
        make_config(tmp_path, profiler=inference_profile()),
        output_dir=str(tmp_path / "results"),
    )
    prepare_run_mode(monkeypatch, mode)

    class Pipeline:
        def __init__(self, config):
            pass

        def prepare(self, workspace, runtime=None):
            raise RuntimeError("prepare failed")

        def restore(self):
            return {"warnings": ["restored partially"]}

    monkeypatch.setattr(benchmarker, "TraceLensInferencePipeline", Pipeline)
    result = mode.run()
    assert result.success is False
    assert "preprocess failed" in result.errors[0]
    assert result.tracelens_analysis["restore"]["warnings"]


def test_run_missing_result_collects_stderr_and_server_errors(monkeypatch, tmp_path):
    mode = BenchmarkMode(make_config(tmp_path), output_dir=str(tmp_path / "results"))
    prepare_run_mode(monkeypatch, mode)

    def execute(_cmd, _env, workspace):
        (workspace / "server.log").write_text("ready\nRuntimeError: server crashed\n")
        return successful_result(), "", "diagnostic"

    monkeypatch.setattr(mode, "_execute_local_benchmark", execute)
    result = mode.run()
    assert result.success is False
    assert any("not found" in error for error in result.errors)
    assert any("diagnostic" in error for error in result.errors)
    assert any("server.log errors" in error for error in result.errors)


def test_run_inference_trace_gap_monitor_and_restore(monkeypatch, tmp_path):
    profile = inference_profile()
    profile.gpu_monitor.enabled = True
    config = make_config(
        tmp_path,
        profiler=profile,
        gap_analysis=GapAnalysisConfig(enabled=True),
        envs={"HIP_VISIBLE_DEVICES": "3"},
    )
    mode = BenchmarkMode(config, output_dir=str(tmp_path / "results"))
    prepare_run_mode(monkeypatch, mode)

    class Pipeline:
        def __init__(self, config):
            pass

        def prepare(self, workspace, runtime=None):
            return {"warnings": ["prepare warning"]}

        def restore(self):
            return {"warnings": ["restore warning"]}

    class Monitor:
        def __init__(self, **kwargs):
            assert kwargs["device_id"] == 3

        def start(self):
            return True

        def stop(self):
            return SimpleNamespace(sample_count=2, to_dict=lambda: {"sample_count": 2})

    monkeypatch.setattr(benchmarker, "TraceLensInferencePipeline", Pipeline)
    monkeypatch.setattr(benchmarker, "GPUMonitor", Monitor)

    def execute(_cmd, _env, workspace):
        (workspace / "inferencex_result.json").write_text("{}")
        (workspace / "torch_trace" / "rank0.json.gz").write_text("trace")
        return successful_result(), "", ""

    monkeypatch.setattr(mode, "_execute_local_benchmark", execute)
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_inferencex_result",
        lambda *a, **k: successful_result(),
    )
    monkeypatch.setattr(
        benchmarker.ResultParser,
        "parse_torch_trace",
        lambda path: [KernelMetrics("gemm", 1, 100, 1)],
    )
    monkeypatch.setattr(
        mode,
        "_run_tracelens_inference_analysis",
        lambda **kwargs: {"output_files": ["trace.csv"]},
    )
    monkeypatch.setattr(
        mode, "_run_gap_analysis", lambda *args: {"top_kernels": [{"name": "gemm"}]}
    )
    result = mode.run()
    assert result.success is True
    assert result.gpu_monitor == {"sample_count": 2}
    assert result.gap_analysis["top_kernels"] == [{"name": "gemm"}]
    assert result.tracelens_analysis["preprocess"]["warnings"]
    assert result.tracelens_analysis["restore"]["warnings"]


@pytest.mark.parametrize("failure", ["inferencex", "gpu", "script"])
def test_run_setup_failures(monkeypatch, tmp_path, failure):
    mode = BenchmarkMode(make_config(tmp_path), output_dir=str(tmp_path / failure))
    if failure == "inferencex":
        monkeypatch.setattr(
            benchmarker,
            "ensure_inferencex_available",
            lambda path: (_ for _ in ()).throw(RuntimeError("clone failed")),
        )
    else:
        monkeypatch.setattr(
            benchmarker, "ensure_inferencex_available", lambda path: path
        )
        if failure == "gpu":
            monkeypatch.setattr(
                mode,
                "_apply_gpu_selection",
                lambda: (_ for _ in ()).throw(RuntimeError("no gpu")),
            )
        else:
            monkeypatch.setattr(mode, "_apply_gpu_selection", lambda: None)
            monkeypatch.setattr(mode, "_prepare_benchmark_scripts", lambda: None)
            monkeypatch.setattr(
                mode,
                "_get_benchmark_script",
                lambda runner: (_ for _ in ()).throw(FileNotFoundError("missing")),
            )
    result = mode.run()
    assert result.success is False
    assert result.errors


@pytest.mark.parametrize(
    ("throughput", "latency", "expected"),
    [
        (ThroughputMetrics(request_throughput=1), None, True),
        (ThroughputMetrics(output_throughput=1), None, True),
        (ThroughputMetrics(completed_requests=1), None, True),
        (None, LatencyMetrics(ttft_mean=1), True),
        (None, LatencyMetrics(e2el_mean=1), True),
        (ThroughputMetrics(), LatencyMetrics(), False),
    ],
)
def test_validate_results(tmp_path, throughput, latency, expected):
    mode = BenchmarkMode(make_config(tmp_path))
    assert (
        mode._validate_results(BenchmarkResult(throughput=throughput, latency=latency))
        is expected
    )


def test_gpu_selection_amd_nvidia_and_skips(monkeypatch, tmp_path):
    disabled = make_config(tmp_path, gpu_selection=GpuSelectionConfig(auto=False))
    BenchmarkMode(disabled)._apply_gpu_selection()

    manual = make_config(
        tmp_path,
        gpu_selection=GpuSelectionConfig(auto=True),
        envs={"HIP_VISIBLE_DEVICES": "3"},
    )
    BenchmarkMode(manual)._apply_gpu_selection()
    assert manual.envs == {"HIP_VISIBLE_DEVICES": "3"}

    amd = make_config(
        tmp_path, gpu_selection=GpuSelectionConfig(auto=True, count=2), envs={}
    )
    monkeypatch.setattr(benchmarker, "find_idle_gpus", lambda **kwargs: [2, 4])
    monkeypatch.setattr(benchmarker, "detect_gpu", lambda: (GPUVendor.AMD, "gfx942"))
    BenchmarkMode(amd)._apply_gpu_selection()
    assert amd.envs["ROCR_VISIBLE_DEVICES"] == "2,4"
    assert amd.envs["HIP_VISIBLE_DEVICES"] == "0,1"

    nvidia = make_config(
        tmp_path, gpu_selection=GpuSelectionConfig(auto=True), envs={"TP": "bad"}
    )
    monkeypatch.setattr(benchmarker, "find_idle_gpus", lambda **kwargs: [7])
    monkeypatch.setattr(benchmarker, "detect_gpu", lambda: (GPUVendor.NVIDIA, "sm_90"))
    BenchmarkMode(nvidia)._apply_gpu_selection()
    assert nvidia.envs["CUDA_VISIBLE_DEVICES"] == "7"
    assert nvidia.envs["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_gpu_selection_errors(monkeypatch, tmp_path):
    config = make_config(tmp_path, gpu_selection=GpuSelectionConfig(auto=True, count=2))
    mode = BenchmarkMode(config)
    monkeypatch.setattr(benchmarker, "find_idle_gpus", lambda **kwargs: [0])
    with pytest.raises(RuntimeError, match="needed 2"):
        mode._apply_gpu_selection()
    monkeypatch.setattr(
        benchmarker,
        "find_idle_gpus",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("busy")),
    )
    with pytest.raises(RuntimeError, match="Free a GPU"):
        mode._apply_gpu_selection()


def test_build_commands_and_script_resolution(monkeypatch, tmp_path):
    inferencex = tmp_path / "InferenceX"
    benchmarks = inferencex / "benchmarks"
    nested = benchmarks / "single_node"
    nested.mkdir(parents=True)
    native = nested / "gptoss_fp8_mi300x.sh"
    native.write_text("#!/bin/bash")
    config = make_config(tmp_path, inferencex_path=str(inferencex), envs={"TP": 2})
    mode = BenchmarkMode(config)
    mode._task_id = "task"
    assert (
        mode._get_benchmark_script("mi300x")
        == "benchmarks/single_node/gptoss_fp8_mi300x.sh"
    )
    config.benchmark_script = native.name
    assert mode._get_benchmark_script("mi300x").endswith(native.name)

    monkeypatch.setattr(benchmarker, "detect_gpu", lambda: (GPUVendor.AMD, "gfx942"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    docker = mode._build_docker_command("image:test", workspace, "mi300x")
    assert "--device=/dev/kfd" in docker
    assert "--device=/dev/dri" in docker
    assert "--device=/dev/mem" not in docker
    assert docker[-1].startswith("cd /opt/InferenceX")

    server_docker = mode._build_docker_command(
        "image:test",
        workspace,
        "mi300x",
        phase="server",
        container_name="magpie-server-test",
        detach=True,
    )
    assert "--detach" in server_docker
    assert "--rm" not in server_docker
    assert "magpie-server-test" in server_docker
    assert "MAGPIE_RUN_PHASE=server" in server_docker
    assert "MAGPIE_KEEP_CONTAINER_ALIVE=1" in server_docker
    assert "com.amd.magpie.server-lifecycle=true" in server_docker

    command, env = mode._build_local_command(
        workspace, "mi300x", "server", workspace / "pid"
    )
    assert command[0] == "bash"
    assert env["MAGPIE_RUN_PHASE"] == "server"
    assert env["MAGPIE_SERVER_PID_FILE"].endswith("pid")


@pytest.mark.parametrize("vendor", [GPUVendor.AMD, GPUVendor.NVIDIA])
@pytest.mark.parametrize(
    "phase,endpoint,script,needs_gpu",
    [
        ("all", "http://server:8000", "sglang_mi355x.sh", False),
        ("client", "", "sglang_mi355x.sh", False),
        ("all", "", "sglang_mi355x.sh", True),
        ("server", "", "sglang_mi355x.sh", True),
        ("all", "http://server:8000", "custom.sh", True),
        ("all", "http://server:8000", "custom/sglang_mi355x.sh", True),
    ],
)
def test_docker_client_permissions(
    monkeypatch, tmp_path, vendor, phase, endpoint, script, needs_gpu
):
    config = make_config(tmp_path, envs={"BENCHMARK_BASE_URL": endpoint})
    mode = BenchmarkMode(config)
    monkeypatch.setattr(mode, "_get_benchmark_script", lambda runner: f"benchmarks/{script}")

    def detect():
        assert needs_gpu, "an HTTP client must not require GPU detection"
        return vendor, "test"

    monkeypatch.setattr(benchmarker, "detect_gpu", detect)
    command = mode._build_docker_command("image:test", tmp_path, "mi355x", phase=phase)
    privileged = {
        "--cap-add=SYS_PTRACE",
        "--device=/dev/kfd", "--device=/dev/dri", "--security-opt",
    }
    assert "--privileged" not in command and "--cap-add=CAP_SYS_ADMIN" not in command
    if needs_gpu and vendor == GPUVendor.AMD:
        assert privileged.issubset(command)
    else:
        assert not privileged.intersection(command)
    assert ("--gpus" in command) == (needs_gpu and vendor == GPUVendor.NVIDIA)
    assert ("nofile=65536:65536" in command) == (not needs_gpu)
    assert "--network=host" in command
    assert f"MAGPIE_RUN_PHASE={phase}" in command
    assert f"BENCHMARK_BASE_URL={endpoint}" in command
    assert command[-1] == f"cd /opt/InferenceX && bash benchmarks/{script}"


def test_prepare_scripts_select_runner_and_docker_nvidia_mounts(monkeypatch, tmp_path):
    inferencex = tmp_path / "InferenceX"
    config = make_config(
        tmp_path,
        inferencex_path=str(inferencex),
        docker_image="image:test",
        hf_cache_path=str(tmp_path / "hf"),
        model=str(tmp_path / "model"),
        envs={"CUSTOM": "yes"},
    )
    (tmp_path / "hf").mkdir()
    (tmp_path / "model").mkdir()
    mode = BenchmarkMode(config)
    mode._prepare_benchmark_scripts()
    copied = list((inferencex / "benchmarks").glob("*.sh"))
    assert copied
    assert all(path.stat().st_mode & 0o111 for path in copied)
    assert mode._get_runner_type() == "mi300x"
    assert mode._select_image() == "image:test"

    monkeypatch.setattr(benchmarker, "detect_gpu", lambda: (GPUVendor.NVIDIA, "sm_90"))
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/run.sh"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    command = mode._build_docker_command("image:test", workspace, "h100")
    assert "--gpus" in command
    assert any(str(tmp_path / "hf") in item for item in command)
    assert any(str(tmp_path / "model") in item for item in command)
    assert "-e" in command


def test_fix_workspace_ownership_helper_and_error(monkeypatch, tmp_path):
    mode = BenchmarkMode(make_config(tmp_path, docker_image="image:test"))
    calls = []
    monkeypatch.setattr(benchmarker.os, "getuid", lambda: 501)
    monkeypatch.setattr(benchmarker.os, "getgid", lambda: 20)
    monkeypatch.setattr(
        benchmarker.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd)
    )
    mode._fix_workspace_ownership(tmp_path)
    assert calls[0][-2:] == ["501:20", "/workspace"]
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("docker failed")),
    )
    mode._fix_workspace_ownership(tmp_path)


def test_script_resolution_fallback_and_errors(tmp_path):
    inferencex = tmp_path / "InferenceX"
    benchmarks = inferencex / "benchmarks"
    benchmarks.mkdir(parents=True)
    generic = benchmarks / "vllm_mi300x.sh"
    generic.write_text("#!/bin/bash")
    config = make_config(tmp_path, inferencex_path=str(inferencex))
    mode = BenchmarkMode(config)
    assert mode._get_benchmark_script("mi300x") == "benchmarks/vllm_mi300x.sh"
    generic.unlink()
    with pytest.raises(FileNotFoundError, match="No benchmark script"):
        mode._get_benchmark_script("mi300x")
    config.benchmark_script = "missing.sh"
    with pytest.raises(FileNotFoundError, match="Specified benchmark_script"):
        mode._get_benchmark_script("mi300x")


@pytest.mark.parametrize("behavior", ["success", "failed", "timeout", "exception"])
def test_execute_benchmark_paths(monkeypatch, tmp_path, behavior):
    mode = BenchmarkMode(make_config(tmp_path, docker_image="image:test"))
    mode._task_id = "task"
    monkeypatch.setattr(mode, "_fix_workspace_ownership", lambda workspace: None)
    if behavior == "success":
        runner = lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "out", "")
    elif behavior == "failed":
        runner = lambda *a, **k: subprocess.CompletedProcess(a[0], 2, "", "bad")
    elif behavior == "timeout":
        runner = lambda *a, **k: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(a[0], 1, output=b"partial", stderr=b"late")
        )
    else:
        runner = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    monkeypatch.setattr(benchmarker.subprocess, "run", runner)
    result, stdout, stderr = mode._execute_benchmark(["docker"], tmp_path)
    assert result.success is (behavior == "success")
    if behavior != "success":
        assert result.errors


def test_logs_cleanup_and_symlink_helpers(monkeypatch, tmp_path):
    mode = BenchmarkMode(make_config(tmp_path))
    mode._save_logs(tmp_path, "out", "err")
    assert (tmp_path / "benchmark_stdout.log").read_text() == "out"
    assert (tmp_path / "benchmark_stderr.log").read_text() == "err"
    assert mode._create_workspace_symlink(tmp_path) is None
    BenchmarkMode._remove_workspace_symlink(None)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "target")
    BenchmarkMode._remove_workspace_symlink(link)
    assert not link.exists()

    monkeypatch.setattr(benchmarker.os, "getuid", lambda: 0)
    mode._fix_workspace_ownership(tmp_path)


def lifecycle_mode(tmp_path, **lifecycle_changes):
    lifecycle = ServerLifecycleConfig(
        enabled=True,
        pid_dir=str(tmp_path / "pids"),
        **lifecycle_changes,
    )
    config = make_config(
        tmp_path,
        envs={"PORT": "9000", "TP": 2, "EXTRA_VLLM_ARGS": "--fast"},
        server_lifecycle=lifecycle,
    )
    return BenchmarkMode(config)


def docker_lifecycle_mode(tmp_path, **lifecycle_changes):
    lifecycle = ServerLifecycleConfig(
        enabled=True,
        pid_dir=str(tmp_path / "pids"),
        **lifecycle_changes,
    )
    config = make_config(
        tmp_path,
        run_mode="docker",
        docker_image="image:test",
        envs={"PORT": "9000", "TP": 2, "EXTRA_VLLM_ARGS": "--fast"},
        server_lifecycle=lifecycle,
    )
    return BenchmarkMode(config)


def test_reuse_metadata_ports_paths_and_health(monkeypatch, tmp_path):
    mode = lifecycle_mode(tmp_path)
    assert mode._reuse_benchmark_port() == 9000
    mode.config.envs["PORT"] = "invalid"
    assert mode._reuse_benchmark_port() == 8888
    desired = mode._desired_reuse_server_meta(8888)
    assert desired["framework"] == "vllm"
    assert desired["tp"] == "2"
    assert mode._reuse_meta_mismatch(None, desired)
    assert mode._reuse_meta_mismatch(desired, desired) is None
    changed = dict(desired, model="other")
    assert "model" in mode._reuse_meta_mismatch(changed, desired)
    mode.config.envs["CONC"] = 64
    mode.config.envs["ISL"] = 8192
    client_changed = mode._desired_reuse_server_meta(8888)
    assert mode._reuse_meta_mismatch(desired, client_changed) is None
    mode.config.envs["ARTEMIS_ENABLED"] = 1
    server_changed = mode._desired_reuse_server_meta(8888)
    assert "server_env" in mode._reuse_meta_mismatch(desired, server_changed)

    directory, pid_file, meta_file = mode._reuse_server_paths(8888)
    assert directory.is_dir()
    assert pid_file.name == "vllm_8888.pid"
    mode._reuse_write_meta(meta_file, desired)
    assert mode._reuse_read_meta(meta_file) == desired
    meta_file.write_text("[]")
    assert mode._reuse_read_meta(meta_file) is None
    meta_file.write_text("{")
    assert mode._reuse_read_meta(meta_file) is None

    class Response:
        status = 204

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    response = Response()
    monkeypatch.setattr(benchmarker.urllib.request, "urlopen", lambda *a, **k: response)
    assert mode._reuse_http_healthy(9000) is True
    monkeypatch.setattr(
        benchmarker.urllib.request,
        "urlopen",
        lambda *a, **k: (_ for _ in ()).throw(
            benchmarker.urllib.error.URLError("down")
        ),
    )
    assert mode._reuse_http_healthy(9000) is False


def test_reuse_attach_decisions_and_wait(monkeypatch, tmp_path):
    mode = lifecycle_mode(tmp_path)
    desired = mode._desired_reuse_server_meta(9000)
    _, _, meta_file = mode._reuse_server_paths(9000)
    mode._reuse_write_meta(meta_file, desired)
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: True)
    assert mode._reuse_will_attach_to_existing_server() is True
    mode.config.server_lifecycle.force_reuse = True
    meta_file.write_text("{")
    assert mode._reuse_will_attach_to_existing_server() is True
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: False)
    assert mode._reuse_will_attach_to_existing_server() is False

    times = iter([0, 1])
    monkeypatch.setattr(benchmarker.time, "time", lambda: next(times))
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: True)
    assert mode._reuse_wait_health(9000, 2) is True


@pytest.mark.parametrize(
    "host,profile,expected",
    [
        (None, {}, "1"),
        ("", {}, "1"),
        ("0", {}, "0"),
        ("1", {"sglang_use_aiter": 0}, "0"),
        ("0", {"SGLANG_USE_AITER": 1}, "1"),
        ("0", {"SGLANG_USE_AITER": ""}, "1"),
    ],
)
def test_local_mi355x_sglang_reuse_records_the_effective_aiter_setting(
    monkeypatch, tmp_path, host, profile, expected
):
    if host is None:
        monkeypatch.delenv("SGLANG_USE_AITER", raising=False)
    else:
        monkeypatch.setenv("SGLANG_USE_AITER", host)
    config = make_config(
        tmp_path, framework="sglang", runner_type="mi355x", envs=profile
    )
    mode = BenchmarkMode(config)
    metadata = mode._desired_reuse_server_meta(9000, script_name="sglang_mi355x.sh")
    assert metadata["sglang_use_aiter"] == expected
    assert "SGLANG_USE_AITER" not in metadata["server_env"]


@pytest.mark.parametrize(
    "run_mode,script",
    [("docker", "sglang_mi355x.sh"), ("local", "sglang_mi300x.sh")],
)
def test_other_sglang_launchers_ignore_host_aiter_for_reuse(
    monkeypatch, tmp_path, run_mode, script
):
    monkeypatch.setenv("SGLANG_USE_AITER", "0")
    config = make_config(tmp_path, framework="sglang", run_mode=run_mode)
    mode = BenchmarkMode(config)
    metadata = mode._desired_reuse_server_meta(
        9000, docker_image="image:test", script_name=script
    )
    assert "sglang_use_aiter" not in metadata
    assert "SGLANG_USE_AITER" not in metadata["server_env"]


def test_local_mi355x_sglang_reuse_rejects_host_aiter_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    config = make_config(
        tmp_path,
        framework="sglang",
        runner_type="mi355x",
        envs={"PORT": "9000"},
        server_lifecycle=ServerLifecycleConfig(
            enabled=True, pid_dir=str(tmp_path / "pids")
        ),
    )
    mode = BenchmarkMode(config)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    script = "sglang_mi355x.sh"
    monkeypatch.setattr(mode, "_get_benchmark_script", lambda _: f"benchmarks/{script}")
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_reuse_wait_health", lambda *args: True)
    started = []
    clients = []
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _: bool(started))

    def launch(cmd, *, env, **kwargs):
        started.append(env["SGLANG_USE_AITER"])
        Path(env["MAGPIE_SERVER_PID_FILE"]).write_text("123")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def run_client(*args, **kwargs):
        clients.append(True)
        return successful_result(), "", ""

    monkeypatch.setattr(benchmarker.subprocess, "run", launch)
    monkeypatch.setattr(mode, "_execute_local_benchmark", run_client)

    result, _, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi355x")
    assert result.success
    assert started == ["1"]
    _, _, meta_file = mode._reuse_server_paths(9000)
    metadata = mode._reuse_read_meta(meta_file)
    assert metadata["sglang_use_aiter"] == "1"
    assert mode._reuse_will_attach_to_existing_server(script)

    legacy = dict(metadata)
    legacy.pop("sglang_use_aiter")
    legacy["server_env"] = {**metadata["server_env"], "SGLANG_USE_AITER": "1"}
    mode._reuse_write_meta(meta_file, legacy)
    assert not mode._reuse_will_attach_to_existing_server(script)
    mode._reuse_write_meta(meta_file, metadata)

    monkeypatch.setenv("SGLANG_USE_AITER", "0")
    assert not mode._reuse_will_attach_to_existing_server(script)
    result, _, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi355x")
    assert not result.success
    assert "Reuse metadata mismatch" in result.errors[0]
    assert "sglang_use_aiter" in result.errors[0]
    assert clients == [True]

    config.server_lifecycle.force_reuse = True
    result, _, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi355x")
    assert result.success
    assert mode._reuse_read_meta(meta_file)["sglang_use_aiter"] == "1"
    config.server_lifecycle.force_reuse = False
    assert not mode._reuse_will_attach_to_existing_server(script)
    assert started == ["1"]


def test_reuse_existing_server_client_and_cleanup(monkeypatch, tmp_path):
    mode = lifecycle_mode(tmp_path, cleanup=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: True)
    monkeypatch.setattr(mode, "_reuse_meta_mismatch", lambda stored, desired: None)
    _, pid_file, meta_file = mode._reuse_server_paths(9000)
    pid_file.write_text("123")
    mode._reuse_write_meta(meta_file, {"server_pid": 123, "process_owner": "b9153af149d141b189487745bdf6dd86"})
    monkeypatch.setattr(
        mode, "_build_local_command", lambda **kwargs: ([kwargs["phase"]], {})
    )
    monkeypatch.setattr(
        mode,
        "_execute_local_benchmark",
        lambda *a, **k: (successful_result(), "client out", "client err"),
    )
    terminated = []
    monkeypatch.setattr(
        benchmarker, "stop_owned_processes", lambda owner, **kwargs: terminated.append(owner) or True
    )
    result, stdout, stderr = mode._execute_local_benchmark_with_reuse(
        workspace, "mi300x"
    )
    assert result.success is True
    assert "Using existing" in stdout
    assert "client err" in stderr
    assert terminated == ["b9153af149d141b189487745bdf6dd86"]
    assert not pid_file.exists()
    assert not meta_file.exists()


def test_local_reuse_refuses_a_second_invocation_on_the_same_port(tmp_path):
    import fcntl

    mode = lifecycle_mode(tmp_path)
    _, pid_file, _ = mode._reuse_server_paths(9000)
    with pid_file.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, _, _ = mode._execute_local_benchmark_with_reuse(tmp_path, "mi300x")

    assert not result.success
    assert "Another Magpie invocation" in result.errors[0]


@pytest.mark.parametrize("cleanup_ok", [True, False])
def test_local_server_start_failure_cleans_only_its_launch(monkeypatch, tmp_path, cleanup_ok):
    mode = lifecycle_mode(tmp_path)
    monkeypatch.setattr(mode, "_get_benchmark_script", lambda runner: "vllm_mi300x.sh")
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: False)
    monkeypatch.setattr(mode, "_build_local_command", lambda **kwargs: (["launcher"], {}))
    seen = []

    def fail(cmd, *, env, **kwargs):
        seen.append(env[benchmarker.OWNER_ENV])
        return subprocess.CompletedProcess(cmd, 1, "", "failed")

    stopped = []
    monkeypatch.setattr(benchmarker.subprocess, "run", fail)
    monkeypatch.setattr(benchmarker, "stop_owned_processes", lambda owner: stopped.append(owner) or cleanup_ok)

    result, _, _ = mode._execute_local_benchmark_with_reuse(tmp_path, "mi300x")

    assert not result.success
    assert len(seen) == 1 and stopped == seen
    _, pid_file, meta_file = mode._reuse_server_paths(9000)
    assert not pid_file.exists()
    assert meta_file.exists() is not cleanup_ok
    if not cleanup_ok:
        assert mode._reuse_read_meta(meta_file)["process_owner"] == seen[0]
        assert any("cleanup failed" in message for message in result.errors)


@pytest.mark.parametrize("reason", ["unsupported", "stale", "final", "legacy-stale", "legacy-final"])
def test_local_reuse_keeps_ownership_when_cleanup_cannot_finish(monkeypatch, tmp_path, reason):
    owner = "b9153af149d141b189487745bdf6dd86"
    mode = lifecycle_mode(tmp_path, cleanup=True)
    _, pid_file, meta_file = mode._reuse_server_paths(9000)
    pid_file.write_text("123")
    metadata = {"server_pid": 123}
    if not reason.startswith("legacy"):
        metadata["process_owner"] = owner
    mode._reuse_write_meta(meta_file, metadata)
    monkeypatch.setattr(mode, "_get_benchmark_script", lambda runner: "vllm_mi300x.sh")
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: reason.endswith("final"))
    monkeypatch.setattr(mode, "_reuse_meta_mismatch", lambda stored, desired: None)
    monkeypatch.setattr(benchmarker, "stop_owned_processes", lambda *a, **kw: False)

    def no_pidfd():
        raise OSError("pidfd unavailable")

    def client_only(**kwargs):
        assert reason.endswith("final") and kwargs["phase"] == "client"
        return ["client"], {}

    if reason == "unsupported":
        monkeypatch.setattr(benchmarker, "require_pidfd_cleanup", no_pidfd)
    monkeypatch.setattr(mode, "_build_local_command", client_only)
    monkeypatch.setattr(
        mode, "_execute_local_benchmark",
        lambda *a, **kw: (successful_result(), "", ""),
    )

    result, _, _ = mode._execute_local_benchmark_with_reuse(tmp_path, "mi300x")

    assert not result.success
    expected_error = "pidfd unavailable" if reason == "unsupported" else "cleanup failed"
    assert expected_error in result.errors[0]
    assert pid_file.read_text() == "123"
    assert mode._reuse_read_meta(meta_file) == metadata


def test_reuse_existing_server_mismatch_and_non_builtin(monkeypatch, tmp_path):
    mode = lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/custom.sh"
    )
    result, _, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi300x")
    assert "built-in" in result.errors[0]

    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: True)
    monkeypatch.setattr(
        mode, "_reuse_meta_mismatch", lambda stored, desired: "model differs"
    )
    result, _, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi300x")
    assert "metadata mismatch" in result.errors[0]


def test_reuse_spawns_server_then_runs_client(monkeypatch, tmp_path):
    mode = lifecycle_mode(tmp_path, cleanup=False)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)

    def build(**kwargs):
        if kwargs["phase"] == "server":
            kwargs["server_pid_file"].write_text("321")
        return [kwargs["phase"]], {}

    monkeypatch.setattr(mode, "_build_local_command", build)
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "server out", ""),
    )
    monkeypatch.setattr(mode, "_reuse_wait_health", lambda port, deadline: True)
    monkeypatch.setattr(
        mode,
        "_execute_local_benchmark",
        lambda *a, **k: (successful_result(), "client out", ""),
    )
    result, stdout, _ = mode._execute_local_benchmark_with_reuse(workspace, "mi300x")
    assert result.success is True
    assert "Spawned persistent server PID 321" in stdout
    _, pid_file, meta_file = mode._reuse_server_paths(9000)
    assert pid_file.read_text().strip() == "321"
    metadata = mode._reuse_read_meta(meta_file)
    assert metadata["server_pid"] == 321
    assert metadata["process_owner"]


def test_docker_reuse_spawns_server_then_runs_client(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path, cleanup=False)
    mode._task_id = "docker-reuse"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_reuse_wait_docker_health", lambda *args: True)

    phases = []

    def build(**kwargs):
        phases.append(kwargs["phase"])
        return [kwargs["phase"]]

    monkeypatch.setattr(mode, "_build_docker_command", build)
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "container-123\n", ""),
    )
    monkeypatch.setattr(
        mode,
        "_execute_benchmark",
        lambda *a, **k: (successful_result(), "client out", ""),
    )

    result, stdout, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is True
    assert phases == ["server", "client"]
    assert "Spawned Docker server container-123" in stdout
    _, handle_file, meta_file = mode._reuse_server_paths(9000)
    assert handle_file.read_text().strip() == "container-123"
    meta = mode._reuse_read_meta(meta_file)
    assert meta["container_id"] == "container-123"
    assert meta["docker_image"] == "image:test"


def test_docker_reuse_existing_server_client_and_cleanup(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path, cleanup=True)
    mode._task_id = "docker-reuse"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda port: True)
    monkeypatch.setattr(mode, "_docker_container_running", lambda ref: True)
    _, handle_file, meta_file = mode._reuse_server_paths(9000)
    desired = mode._desired_reuse_server_meta(9000, docker_image="image:test")
    mode._reuse_write_meta(
        meta_file,
        {
            **desired,
            "container_id": "container-123",
            "visible_devices": {"ROCR_VISIBLE_DEVICES": "4,5"},
        },
    )
    handle_file.write_text("container-123\n")

    phases = []
    monkeypatch.setattr(
        mode,
        "_build_docker_command",
        lambda **kwargs: phases.append(kwargs["phase"]) or [kwargs["phase"]],
    )
    monkeypatch.setattr(
        mode,
        "_execute_benchmark",
        lambda *a, **k: (successful_result(), "client out", "client err"),
    )
    monkeypatch.setattr(mode, "_docker_container_logs", lambda ref: "server logs")
    removed = []
    monkeypatch.setattr(
        mode, "_docker_remove_container", lambda ref: removed.append(ref)
    )

    result, stdout, stderr = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is True
    assert phases == ["client"]
    assert "Using Docker server container-123" in stdout
    assert "client err" in stderr
    assert mode.config.envs["ROCR_VISIBLE_DEVICES"] == "4,5"
    assert removed == ["container-123"]
    assert not handle_file.exists() and not meta_file.exists()
    assert (workspace / "reuse_server_container.log").read_text() == "server logs"


def test_docker_reuse_rejects_missing_and_custom_scripts(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def missing_script(_runner):
        raise FileNotFoundError("benchmark script is missing")

    monkeypatch.setattr(mode, "_get_benchmark_script", missing_script)
    result, stdout, stderr = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert result.errors == ["benchmark script is missing"]
    assert stdout == stderr == ""

    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/custom.sh"
    )
    result, stdout, stderr = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "built-in InferenceX benchmark script" in result.errors[0]
    assert stdout == stderr == ""


def test_docker_reuse_rejects_unowned_and_incompatible_servers(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: True)

    result, _, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "not owned by the recorded Magpie Docker lifecycle" in result.errors[0]

    _, handle_file, meta_file = mode._reuse_server_paths(9000)
    desired = mode._desired_reuse_server_meta(9000, docker_image="image:test")
    mode._reuse_write_meta(meta_file, {**desired, "container_id": "container-123"})
    handle_file.write_text("container-123\n")
    monkeypatch.setattr(mode, "_docker_container_running", lambda _ref: True)
    monkeypatch.setattr(
        mode, "_reuse_meta_mismatch", lambda _stored, _desired: "model differs"
    )

    result, _, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "metadata mismatch" in result.errors[0]


@pytest.mark.parametrize("behavior", ["timeout", "exception", "nonzero"])
def test_docker_reuse_reports_container_launch_failures(
    monkeypatch, tmp_path, behavior
):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_build_docker_command", lambda **kwargs: ["docker"])

    if behavior == "timeout":

        def launch(*args, **kwargs):
            raise subprocess.TimeoutExpired(
                args[0], 120, output=b"partial output", stderr=b"late error"
            )

    elif behavior == "exception":

        def launch(*args, **kwargs):
            raise RuntimeError("docker unavailable")

    else:

        def launch(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 125, "launch output", "bad")

    monkeypatch.setattr(benchmarker.subprocess, "run", launch)
    result, stdout, stderr = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert result.errors
    if behavior == "timeout":
        assert stdout == "partial output"
        assert stderr == "late error"
    elif behavior == "exception":
        assert stderr == "docker unavailable"
    else:
        assert stdout == "launch output"
        assert stderr == "bad"


def test_docker_reuse_cleans_up_when_handle_cannot_be_written(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_build_docker_command", lambda **kwargs: ["docker"])
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, "container-123\n", ""
        ),
    )
    removed = []
    monkeypatch.setattr(
        mode, "_docker_remove_container", lambda ref: removed.append(ref)
    )
    original_write_text = Path.write_text

    def write_text(path, *args, **kwargs):
        if path.suffix == ".pid":
            raise OSError("read-only state directory")
        return original_write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    result, _, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "Could not persist Docker reuse handle" in result.errors[0]
    assert removed == ["container-123"]


def test_docker_reuse_cleans_up_when_metadata_cannot_be_written(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_build_docker_command", lambda **kwargs: ["docker"])
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, "container-123\n", ""
        ),
    )
    monkeypatch.setattr(mode, "_reuse_write_meta", lambda *args: False)
    removed = []
    monkeypatch.setattr(
        mode, "_docker_remove_container", lambda ref: removed.append(ref)
    )

    result, _, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "Could not persist Docker reuse metadata" in result.errors[0]
    assert removed == ["container-123"]


def test_docker_reuse_cleans_up_when_server_never_becomes_healthy(
    monkeypatch, tmp_path
):
    mode = docker_lifecycle_mode(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "server.log").write_text("server startup failed")
    monkeypatch.setattr(
        mode, "_get_benchmark_script", lambda _runner: "benchmarks/vllm_mi300x.sh"
    )
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: False)
    monkeypatch.setattr(mode, "_reuse_clear_stale_artifacts", lambda *args: True)
    monkeypatch.setattr(mode, "_build_docker_command", lambda **kwargs: ["docker"])
    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, "container-123\n", ""
        ),
    )
    monkeypatch.setattr(mode, "_reuse_wait_docker_health", lambda *args: False)
    monkeypatch.setattr(mode, "_docker_container_logs", lambda _ref: "container failed")
    removed = []
    monkeypatch.setattr(
        mode, "_docker_remove_container", lambda ref: removed.append(ref)
    )

    result, _, _ = mode._execute_docker_benchmark_with_reuse(
        workspace, "mi300x", "image:test"
    )
    assert result.success is False
    assert "server startup failed" in result.errors[0]
    assert "container failed" in result.errors[0]
    assert removed == ["container-123"]
    _, handle_file, meta_file = mode._reuse_server_paths(9000)
    assert not handle_file.exists() and not meta_file.exists()


def test_reuse_state_and_visible_device_helpers(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    _, handle_file, meta_file = mode._reuse_server_paths(9000)
    handle_file.write_text("container-from-handle\n")

    assert mode._reuse_docker_container_ref(None, handle_file) == (
        "container-from-handle"
    )
    assert (
        mode._reuse_docker_container_ref(
            {"container_name": "container-from-meta"}, handle_file
        )
        == "container-from-meta"
    )

    mode.config.envs.update(
        {"rocr_visible_devices": "2,3", "CUDA_VISIBLE_DEVICES": "", "OTHER": "x"}
    )
    assert mode._reuse_visible_devices() == {"ROCR_VISIBLE_DEVICES": "2,3"}
    mode._reuse_restore_visible_devices(None)
    mode._reuse_restore_visible_devices({"visible_devices": "invalid"})

    assert mode._reuse_write_meta(tmp_path, {"invalid": True}) is False

    meta_file.write_text('{"container_id": "container-from-meta"}')
    removed = []
    monkeypatch.setattr(
        mode, "_docker_remove_container", lambda ref: removed.append(ref)
    )
    mode._reuse_clear_stale_artifacts(handle_file, meta_file, 9000)
    assert removed == ["container-from-meta"]
    assert not handle_file.exists() and not meta_file.exists()

    local = lifecycle_mode(tmp_path)
    _, pid_file, local_meta_file = local._reuse_server_paths(9001)
    pid_file.write_text("not-a-pid")
    local_meta_file.write_text("{}")
    cleaned = []
    monkeypatch.setattr(
        benchmarker, "stop_owned_processes", lambda *a, **kw: cleaned.append(a)
    )
    local._reuse_clear_stale_artifacts(pid_file, local_meta_file, 9001)
    assert not cleaned


def test_docker_process_helpers(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    assert mode._docker_container_running("") is False
    assert mode._docker_container_logs("") == ""
    mode._docker_remove_container("")

    calls = []

    def successful_run(command, **kwargs):
        calls.append(command)
        if command[1] == "inspect":
            return subprocess.CompletedProcess(command, 0, "true\n", "")
        if command[1] == "logs":
            return subprocess.CompletedProcess(command, 0, "stdout", "stderr")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(benchmarker.subprocess, "run", successful_run)
    assert mode._docker_container_running("container-123") is True
    assert mode._docker_container_logs("container-123") == "stdoutstderr"
    mode._docker_remove_container("container-123")
    assert [command[1] for command in calls] == ["inspect", "logs", "stop", "rm"]

    monkeypatch.setattr(
        benchmarker.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(args[0], 1)
        ),
    )
    assert mode._docker_container_running("container-123") is False
    assert mode._docker_container_logs("container-123") == ""
    mode._docker_remove_container("container-123")

    assert mode._reuse_server_log_tail(tmp_path) == ""


def test_reuse_wait_docker_health_paths(monkeypatch, tmp_path):
    mode = docker_lifecycle_mode(tmp_path)
    times = iter([0, 1])
    monkeypatch.setattr(benchmarker.time, "time", lambda: next(times))
    monkeypatch.setattr(mode, "_docker_container_running", lambda _ref: False)
    assert mode._reuse_wait_docker_health("container-123", 9000, 2) is False

    times = iter([0, 1])
    monkeypatch.setattr(benchmarker.time, "time", lambda: next(times))
    monkeypatch.setattr(mode, "_docker_container_running", lambda _ref: True)
    monkeypatch.setattr(mode, "_reuse_http_healthy", lambda _port: True)
    assert mode._reuse_wait_docker_health("container-123", 9000, 2) is True


@pytest.mark.parametrize("behavior", ["success", "failure", "timeout", "exception"])
def test_execute_local_benchmark_paths(monkeypatch, tmp_path, behavior):
    mode = BenchmarkMode(make_config(tmp_path))
    if behavior == "success":
        runner = lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "out", "")
    elif behavior == "failure":
        runner = lambda *a, **k: subprocess.CompletedProcess(a[0], 3, "", "bad")
    elif behavior == "timeout":
        runner = lambda *a, **k: (_ for _ in ()).throw(
            subprocess.TimeoutExpired(a[0], 1, output=b"partial", stderr=b"late")
        )
    else:
        runner = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    monkeypatch.setattr(benchmarker.subprocess, "run", runner)
    result, stdout, stderr = mode._execute_local_benchmark(["run"], {}, tmp_path)
    assert result.success is (behavior == "success")
    if behavior != "success":
        assert result.errors


@pytest.mark.parametrize(
    "legacy_pid,metadata",
    [(None, None), ("123", None), ("123", "{}"), (None, "{invalid json")],
)
def test_clear_stale_local_artifacts_without_owner(
    monkeypatch, tmp_path, legacy_pid, metadata
):
    mode = lifecycle_mode(tmp_path)
    _, pid_file, meta_file = mode._reuse_server_paths(9000)
    if legacy_pid is not None:
        pid_file.write_text(legacy_pid)
    if metadata is not None:
        meta_file.write_text(metadata)

    def unexpected_signal(*args, **kwargs):
        pytest.fail("Unverified local state cannot authorize a signal")

    monkeypatch.setattr(benchmarker, "stop_owned_processes", unexpected_signal)
    assert mode._reuse_clear_stale_artifacts(pid_file, meta_file, 9000) is (
        legacy_pid is None and metadata is None
    )
    assert (pid_file.read_text() if pid_file.exists() else None) == legacy_pid
    assert (meta_file.read_text() if meta_file.exists() else None) == metadata


def test_postprocessing_helpers_success_and_errors(monkeypatch, tmp_path):
    config = make_config(
        tmp_path,
        envs={"TP": 2},
        gap_analysis=GapAnalysisConfig(enabled=True),
    )
    mode = BenchmarkMode(config)

    class TraceAnalyzer:
        def __init__(self, config):
            pass

        def analyze(self, **kwargs):
            return {"output_files": ["report.csv"], "errors": ["warning"]}

    monkeypatch.setattr(benchmarker, "TraceLensAnalyzer", TraceAnalyzer)
    assert mode._run_tracelens_analysis(tmp_path, tmp_path)["output_files"]
    monkeypatch.setattr(
        TraceAnalyzer,
        "analyze",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("trace failed")),
    )
    assert mode._run_tracelens_analysis(tmp_path, tmp_path)["error"] == "trace failed"

    pipeline = SimpleNamespace(
        analyze=lambda **kwargs: {
            "output_files": ["host.csv"],
            "warnings": ["warn"],
            "errors": [],
        },
        analyze_in_container=lambda **kwargs: {
            "output_files": ["docker.csv"],
            "warnings": [],
            "errors": ["partial"],
        },
    )
    assert mode._run_tracelens_inference_analysis(
        tmp_path, tmp_path, "mi300x", pipeline
    )["output_files"] == ["host.csv"]
    mode.config.run_mode = "docker"
    mode.config.docker_image = "image:test"
    assert mode._run_tracelens_inference_analysis(
        tmp_path, tmp_path, "mi300x", pipeline
    )["output_files"] == ["docker.csv"]
    pipeline.analyze_in_container = lambda **kwargs: (_ for _ in ()).throw(
        RuntimeError("inference failed")
    )
    assert (
        mode._run_tracelens_inference_analysis(tmp_path, tmp_path, "mi300x", pipeline)[
            "error"
        ]
        == "inference failed"
    )


def test_gap_postprocessing_success_and_error(monkeypatch, tmp_path):
    mode = BenchmarkMode(
        make_config(tmp_path, gap_analysis=GapAnalysisConfig(enabled=True))
    )

    class Result:
        rank_results = [{}, {}]
        merged_kernels = ["gemm"]
        errors = ["warning"]

        def to_csv(self, path, **kwargs):
            path.write_text("csv")

        def to_rank_csv(self, directory):
            return [directory / "rank0.csv"]

        def to_dict(self):
            return {"top_kernels": [{"name": "gemm"}]}

    class Analyzer:
        def __init__(self, config):
            pass

        def analyze(self, path):
            return Result()

    monkeypatch.setattr("Magpie.modes.benchmark.gap_analysis.GapAnalyzer", Analyzer)
    result = mode._run_gap_analysis(tmp_path, tmp_path)
    assert result["top_kernels"][0]["name"] == "gemm"
    assert (tmp_path / "gap_analysis" / "gap_analysis.csv").exists()
    monkeypatch.setattr(
        Analyzer,
        "analyze",
        lambda self, path: (_ for _ in ()).throw(RuntimeError("gap failed")),
    )
    assert mode._run_gap_analysis(tmp_path, tmp_path)["error"] == "gap failed"


def test_ray_task_build_submit_and_population(monkeypatch, tmp_path):
    local = BenchmarkMode(make_config(tmp_path))
    result = local.submit_ray_benchmark(SimpleNamespace())
    assert result.success is False
    assert "run_mode='ray'" in result.errors[0]

    ray_config = make_config(
        tmp_path,
        run_mode="ray",
        ray_config=RayConfig(
            cluster_address="ray://host", shared_storage_path="/shared"
        ),
    )
    mode = BenchmarkMode(ray_config)
    task, error = mode._build_ray_benchmark_task()
    assert error is None
    assert task.task_id == mode._task_id
    executor = SimpleNamespace(submit=lambda task: "task-remote")
    submitted = mode.submit_ray_benchmark(executor)
    assert submitted.success is True
    assert submitted.metadata["task_id"] == "task-remote"
    failed = mode.submit_ray_benchmark(
        SimpleNamespace(
            submit=lambda task: (_ for _ in ()).throw(RuntimeError("submit failed"))
        )
    )
    assert failed.success is False

    result = BenchmarkResult()
    mode._populate_result_from_ray(
        result,
        {
            "workspace_dir": "/results/run",
            "throughput": {"request_throughput": 12},
            "latency": {"ttft": {"mean_ms": 1, "p99_ms": 2}},
            "kernel_summary": ["gemm"],
            "top_bottlenecks": ["gemm"],
            "gap_analysis": {"enabled": True},
            "tracelens_analysis": {"enabled": True},
            "errors": [],
        },
        ray_config.ray_config,
    )
    assert result.success is True
    assert result.throughput.request_throughput == 12
    assert result.latency.ttft_mean == 1
    assert result.metadata["ray_cluster"] == "ray://host"


def test_execute_ray_benchmark_success_start_failure_and_exception(
    monkeypatch, tmp_path
):
    config = make_config(
        tmp_path,
        run_mode="ray",
        ray_config=RayConfig(
            cluster_address="ray://host", shared_storage_path="/shared"
        ),
    )
    mode = BenchmarkMode(config)

    class Executor:
        start_value = True
        execute_value = SimpleNamespace(
            status=SimpleNamespace(value="completed"),
            results={"throughput": {"request_throughput": 5}},
            execution_time=2,
            errors=[],
        )

        def __init__(self, config, ray_config):
            self.stopped = False

        def start(self):
            return self.start_value

        def execute(self, task):
            return self.execute_value

        def stop(self):
            self.stopped = True

    monkeypatch.setattr("Magpie.core.ray_executor.RayJobExecutor", Executor)
    result = mode._execute_ray_benchmark()
    assert result.success is True
    assert result.throughput.request_throughput == 5

    Executor.start_value = False
    result = mode._execute_ray_benchmark()
    assert "Failed to connect" in result.errors[0]
    Executor.start_value = True
    Executor.execute_value = SimpleNamespace(
        status=SimpleNamespace(value="failed"),
        results=None,
        execution_time=1,
        errors=["remote failed"],
    )
    assert mode._execute_ray_benchmark().errors == ["remote failed"]
    monkeypatch.setattr(
        "Magpie.core.ray_executor.RayJobExecutor",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ray unavailable")),
    )
    assert "ray unavailable" in mode._execute_ray_benchmark().errors[0]


def test_cleanup_local_and_docker(monkeypatch, tmp_path):
    local = BenchmarkMode(make_config(tmp_path))
    cleaned = []
    monkeypatch.setattr(
        benchmarker, "stop_owned_processes", lambda *a, **kw: cleaned.append(a)
    )
    local.cleanup()
    assert not cleaned
    docker = BenchmarkMode(
        make_config(tmp_path, run_mode="docker", docker_image="image")
    )
    docker._task_id = "task"
    calls = []
    monkeypatch.setattr(
        benchmarker.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd)
    )
    docker.cleanup()
    assert calls[0][-1] == "magpie-benchmark-task"
