"""Magpie merges TraceLens's launch layer without reading framework versions."""

import json
import sys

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
    ],
)
def test_validate_result_rejects_malformed_output(out):
    with pytest.raises(tl.TraceLensToolError):
        tl.validate_result(out)


def test_validate_launch_requires_the_launch_kind():
    with pytest.raises(tl.TraceLensToolError, match="unexpected object"):
        tl.validate_launch({"ready": True, "layer": {}})


def test_require_ready_names_what_is_degraded():
    result = tl.validate_result(
        {
            "ready": False,
            "summary": "sglang 0.5.18",
            "degraded": ["graph capture"],
            "layer": {},
        }
    )
    with pytest.raises(
        RuntimeError, match=r"not ready for X: sglang 0\.5\.18 \(graph capture\)"
    ):
        tl.require_ready(result, "X")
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
    out = {"schema": 1, "kind": "tracelens_patch.launch", "ready": True, "layer": {}}
    command = _tool(tmp_path, f"print({json.dumps(json.dumps(out))})")
    assert tl.run_tool(command, timeout=30) == out


def test_commands_put_server_args_after_the_separator():
    assert tl.launch_command("tool", "vllm", ["--x"], receipt="/r") == [
        "tool",
        "launch",
        "--framework",
        "vllm",
        "--receipt",
        "/r",
        "--",
        "--x",
    ]
    assert tl.prepare_command("tool", "sglang", "copy", "/r", "/site") == [
        "tool",
        "prepare",
        "--framework",
        "sglang",
        "--mode",
        "copy",
        "--site",
        "/site",
        "--receipt",
        "/r",
    ]
