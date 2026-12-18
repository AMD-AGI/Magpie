import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from Magpie.modes.benchmark import tracelens_inference, tracelens_roi
from Magpie.modes.benchmark.config import BenchmarkConfig
from Magpie.modes.benchmark.profilelens_request import TraceWindow, tracelens_ranking
from Magpie.modes.benchmark.result import BenchmarkResult


def test_tracelens_pools_ranks_before_selecting_top_k(monkeypatch, tmp_path):
    config = BenchmarkConfig(
        framework="vllm",
        model="demo",
        run_mode="local",
        envs={"TP": 2},
        profiler={
            "tracelens": {"enabled": True, "analysis_mode": "inference"},
            "profilelens": {"enabled": True, "top_k": 1},
        },
    )
    exports = {rank: tmp_path / f"rank{rank}.json" for rank in range(2)}
    for rank, path in exports.items():
        path.write_text(json.dumps({"rank": rank}))

    def from_file(trace, **kwargs):
        rank = json.loads(Path(trace).read_text())["rank"]
        # Each rank has a different 9 us leader. The shared kernel wins with 12 us.
        rows = [(f"local{rank}", 9, None)] + [("gemm", 3, [[8, 16]])] * 2
        frame = MagicMock(columns=["Kernel name", "Kernel duration (us)", "Input dims"])
        frame.__len__.return_value = len(rows)
        frame.itertuples.return_value = rows
        return SimpleNamespace(get_df_kernels=lambda **kw: frame)

    def run(argv, **kwargs):
        if argv[1] == "-c":
            return subprocess.CompletedProcess(argv, 0, stdout='{"version": "1.0"}')
        trace, output = argv[-2:]
        Path(output).write_text(json.dumps(tracelens_roi._dispatches(trace)))
        return subprocess.CompletedProcess(argv, 0)

    reporter = tmp_path / tracelens_inference.CLI_INFERENCE_REPORT
    reporter.write_text(f"#!{sys.executable}\n")
    reporter.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    analyzer = SimpleNamespace(from_file=from_file)
    module = SimpleNamespace(TreePerfAnalyzer=analyzer)
    monkeypatch.setitem(sys.modules, "TraceLens", module)
    monkeypatch.setattr(subprocess, "run", run)

    window = TraceWindow("run", "worker_hook_record", exports)
    result = BenchmarkResult()
    args = config, result, window, tmp_path, {"boundary": "profiler_start_stop"}
    status, target = tracelens_ranking(*args)
    assert status["status"] == "ok"
    assert result.tracelens_analysis["whole_roi"]["top_kernels"] == ["gemm"]
    data = json.loads((tmp_path / target).read_text())
    top = data["rows"][0]
    assert (top["kernel"], top["original_gpu_us"], top["share_pct"]) == ("gemm", 12, 40)
    assert (top["dispatches"], top["ranks"]) == (4, 2)
    assert [row["rank"] for row in data["shape_rows"]] == [0, 1]

    exports[1].unlink()
    status, path = tracelens_ranking(*args)
    assert status["status"] == "failed" and path is None
    assert not (tmp_path / target).exists()
