"""Magpie selects TraceLens capabilities without reading framework versions."""

import json
import os
import sys
from pathlib import Path

import pytest

from Magpie.modes.benchmark import tracelens_layer as tl


def _result(**layer):
    return tl.validate_result({"ready": True, "summary": "stub", "layer": layer})


def test_validate_result_fills_missing_layer_keys():
    result = _result(args=["--flag"])
    assert result["layer"] == {
        "args": ["--flag"],
        "env": {},
        "env_prepend": {},
        "profiler_config": {},
        "profiler_config_dirs": {},
        "profile_request": {},
    }
    assert result["degraded"] == []
    assert tl.summary(result) == {
        "ready": True,
        "summary": "stub",
        "enabled": [],
        "degraded": [],
        "patch_status": None,
        "tracelens_commit": None,
    }


@pytest.mark.parametrize(
    "out",
    [
        None,
        {"ready": True},
        {"ready": "yes", "layer": {}},
        {"ready": True, "degraded": "x", "layer": {}},
        {"ready": True, "layer": {"args": "--flag"}},
        {"ready": True, "layer": {"args": [1]}},
        {"ready": True, "layer": {"env": {"A": 1}}},
        {"ready": True, "layer": {"env_prepend": {"PATH": "/bin"}}},
        {"ready": True, "layer": {"profiler_config_dirs": {"x": "/abs"}}},
        {"ready": True, "layer": {"profiler_config_dirs": {"x": "a/../../b"}}},
        {"ready": True, "layer": {"profiler_config_dirs": {"x": ""}}},
        {"ready": True, "enabled": "x", "layer": {}},
        {"ready": True, "unavailable": ["x"], "layer": {}},
    ],
)
def test_validate_result_rejects_malformed_output(out):
    with pytest.raises(tl.TraceLensToolError):
        tl.validate_result(out)


def _report(available, unavailable=None, **extra):
    return {
        "schema": 1,
        "kind": "tracelens_patch.receipt",
        "summary": "sglang 0.5.18: patch applied",
        "patch": {"status": "applied"},
        "available": available,
        "unavailable": unavailable or {},
        **extra,
    }


def test_select_merges_only_requested_available_capabilities():
    report = _report(
        {
            "graph_capture_trace": {
                "source": "patch",
                "server_args": ["--enable-profile-cuda-graph"],
                "env": {"SGLANG_GRAPH_BATCH_CAPTURE": "True"},
            },
            "with_stack": {
                "source": "upstream",
                "env": {"SGLANG_PROFILE_WITH_STACK": "True"},
                "profile_request": {"with_stack": True},
            },
            "kernel_shapes": {
                "source": "tool",
                "env_prepend": {"PYTHONPATH": ["/tools/shape"]},
            },
        },
        {"detailed_annotations": "needs the TraceLens patch"},
        site="/ws/site",
    )
    result = tl.select(
        report, ["with_stack", "kernel_shapes", "detailed_annotations", "trace_markers"]
    )
    assert result["enabled"] == ["with_stack", "kernel_shapes"]
    assert result["unavailable"] == {
        "detailed_annotations": "needs the TraceLens patch"
    }
    assert result["ready"] is False
    assert result["patch_status"] == "applied"
    assert result["layer"]["args"] == []
    assert result["layer"]["env"] == {"SGLANG_PROFILE_WITH_STACK": "True"}
    assert result["layer"]["env_prepend"] == {
        "PYTHONPATH": ["/ws/site", "/tools/shape"]
    }
    assert result["layer"]["profile_request"] == {"with_stack": True}


@pytest.mark.parametrize(
    "out,match",
    [
        ({"schema": 1, "kind": "other"}, "unexpected object"),
        ({"schema": 2, "kind": "tracelens_patch.detect"}, "schema 2"),
        ({"schema": 1, "kind": "tracelens_patch.detect"}, "no capabilities"),
        (_report({"x": "flag"}), "malformed"),
    ],
)
def test_select_rejects_malformed_reports(out, match):
    with pytest.raises(tl.TraceLensToolError, match=match):
        tl.select(out, ["x"])


def test_require_names_what_is_unavailable():
    result = tl.select(
        _report({"with_stack": {}}, {"detailed_annotations": "no patch"}),
        ["detailed_annotations", "with_stack"],
    )
    with pytest.raises(
        RuntimeError,
        match=r"cannot provide detailed_annotations for X: .*"
        r"\(detailed_annotations: no patch\)",
    ):
        tl.require_ready(result, "X")
    tl.require(result, ["with_stack"], "X")
    with pytest.raises(RuntimeError, match="graph_capture_trace: not requested"):
        tl.require(result, ["graph_capture_trace"], "X")
    tl.require_ready(_result(), "X")


def test_merge_args_skips_flags_the_user_already_set():
    layer = _result(args=["--enable-profile-cuda-graph", "--mark-trace", "--x=1"])[
        "layer"
    ]
    argv = ["--tp", "8", "--mark_trace", "--x=2"]
    assert tl.merge_args(argv, layer) == ["--enable-profile-cuda-graph"]


def test_merge_env_keeps_user_values_and_reports_them():
    layer = _result(env={"A": "1", "B": "2", "C": "3"})["layer"]
    env = {"A": "user", "B": "2"}
    assert tl.merge_env(env, layer) == ["A"]
    assert env == {"A": "user", "B": "2", "C": "3"}


def test_prepend_env_goes_ahead_of_the_inherited_value():
    layer = _result(env_prepend={"PYTHONPATH": ["/tool", "/site"]})["layer"]
    env = {}
    tl.prepend_env(env, layer, {"PYTHONPATH": "/image:/site"})
    assert env["PYTHONPATH"] == "/tool:/site:/image"
    env = {"PYTHONPATH": "/user"}
    tl.prepend_env(env, layer, {"PYTHONPATH": "/image"})
    assert env["PYTHONPATH"] == "/tool:/site:/user"


def test_profiler_config_places_dirs_and_keeps_owned_keys():
    layer = _result(
        profiler_config={"detailed_trace_annotation": True, "max_iterations": 1},
        profiler_config_dirs={"capture_torch_profiler_dir": "capture_traces"},
    )["layer"]
    options, clashes = tl.profiler_config(layer, "/trace", owned={"max_iterations"})
    assert options == {
        "detailed_trace_annotation": True,
        "capture_torch_profiler_dir": "/trace/capture_traces",
    }
    assert clashes == ["max_iterations"]


def test_profile_request_drops_owned_keys():
    layer = _result(profile_request={"record_shapes": True, "num_steps": 1})["layer"]
    assert tl.profile_request(layer, {"num_steps"}) == {"record_shapes": True}


def _tool(tmp_path, body):
    script = tmp_path / "tool.py"
    script.write_text(body)
    return [sys.executable, str(script)]


def test_run_tool_reports_the_tool_error(tmp_path):
    command = _tool(
        tmp_path,
        "import json, sys\n"
        "print(json.dumps({'schema': 1, 'error': 'sglang is not importable'}))\n"
        "sys.exit(4)\n",
    )
    with pytest.raises(tl.TraceLensToolError, match="exit 4.*sglang is not importable"):
        tl.run_tool(command, timeout=30)


def test_run_tool_rejects_another_schema_and_non_json(tmp_path):
    with pytest.raises(tl.TraceLensToolError, match="schema 2"):
        tl.run_tool(_tool(tmp_path, "print('{\"schema\": 2}')"), timeout=30)
    with pytest.raises(tl.TraceLensToolError, match="Traceback"):
        tl.run_tool(_tool(tmp_path, "raise SystemExit('Traceback: boom')"), timeout=30)


def test_run_tool_returns_the_output(tmp_path):
    out = {"schema": 1, "kind": "tracelens_patch.detect", "available": {}}
    command = _tool(tmp_path, f"print({json.dumps(json.dumps(out))})")
    assert tl.run_tool(command, timeout=30) == out


def test_commands():
    assert tl.detect_command("vllm") == [
        "-m",
        "tracelens_patch",
        "detect",
        "--framework",
        "vllm",
    ]
    assert tl.detect_command("vllm", "/tools")[-2:] == ["--tools-dir", "/tools"]
    assert tl.apply_command("sglang", "copy", "/r", "/site") == [
        "-m",
        "tracelens_patch",
        "apply",
        "--framework",
        "sglang",
        "--mode",
        "copy",
        "--site",
        "/site",
        "--receipt",
        "/r",
    ]
    assert "--site" not in tl.apply_command("sglang", "in-place", "/r")


@pytest.mark.skipif(
    not os.environ.get("TRACELENS_REPO_PATH"),
    reason="needs a TraceLens checkout in TRACELENS_REPO_PATH",
)
def test_stock_rules_match_tracelens_manifests():
    manifests = Path(os.environ["TRACELENS_REPO_PATH"], "tracelens_patch", "manifests")
    for framework, rules in tl.STOCK_RULES.items():
        manifest = json.loads((manifests / f"{framework}.json").read_text())
        for name, options in rules.items():
            expected = [
                option
                for option in manifest["capabilities"][name]
                if not any("tool" in need for need in option.get("requires", []))
            ]
            assert options == expected, (framework, name)


def test_stock_command_runs_with_only_the_standard_library(tmp_path):
    package = tmp_path / "vllm"
    (package / "config").mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('imported')\n")
    (package / "config" / "profiler.py").write_text(
        "class ProfilerConfig:\n    torch_profiler_record_shapes: bool = False\n"
    )
    out = tl.run_tool(
        [sys.executable, "-S", *tl.stock_command("vllm")],
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert out["kind"] == "magpie.stock"
    assert out["available"] == {
        "record_shapes": {
            "source": "upstream",
            "profiler_config": {"torch_profiler_record_shapes": True},
        }
    }
    assert set(out["unavailable"]) == {
        "detailed_annotations",
        "graph_capture_trace",
        "with_stack",
    }


def test_stock_command_looks_past_a_source_checkout_in_the_working_directory(
    tmp_path,
):
    (tmp_path / "work" / "vllm" / "vllm").mkdir(parents=True)
    site = tmp_path / "site"
    (site / "vllm" / "config").mkdir(parents=True)
    (site / "vllm" / "__init__.py").write_text("")
    (site / "vllm" / "config" / "profiler.py").write_text(
        "class ProfilerConfig:\n    torch_profiler_with_stack: bool = True\n"
    )
    out = tl.run_tool(
        [sys.executable, *tl.stock_command("vllm")],
        timeout=30,
        env={**os.environ, "PYTHONPATH": str(site)},
        cwd=tmp_path / "work",
    )
    assert list(out["available"]) == ["with_stack"]


def test_stock_command_rejects_an_unknown_framework():
    with pytest.raises(ValueError, match="no stock profiling options"):
        tl.stock_command("xdit")


def test_tool_pythonpath_puts_the_checkout_first(tmp_path):
    tool = tmp_path / "TraceLens" / "tracelens_patch"
    assert tl.tool_pythonpath(tool) == str(tmp_path / "TraceLens")
    assert tl.tool_pythonpath(tool, "/serving") == os.pathsep.join(
        [str(tmp_path / "TraceLens"), "/serving"]
    )
