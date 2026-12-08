"""TraceLens's tracelens_patch runs with the server's interpreter, never Magpie's."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from Magpie.modes.benchmark import agentx_profile_capabilities as capabilities

STUB_TOOL = r"""
import importlib.util, json, os, sys, time
args = sys.argv[1:]
command, framework = args[0], args[args.index("--framework") + 1]
if os.environ.get("STUB_SLEEP"):
    time.sleep(float(os.environ["STUB_SLEEP"]))
if os.environ.get("STUB_OUTPUT") is not None:
    sys.stdout.write(os.environ["STUB_OUTPUT"])
    sys.exit(int(os.environ.get("STUB_EXIT", "0")))
found = importlib.util.find_spec(framework) is not None
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps({
        "command": command, "argv": args, "executable": sys.executable,
        "no_site": sys.flags.no_site, "found": found,
    }) + "\n")
available = {
    "graph_capture_trace": {"source": "patch",
                            "server_args": ["--enable-profile-cuda-graph"]},
    "with_stack": {"source": "upstream", "env": {"A": "1"},
                   "env_prepend": {"PYTHONPATH": ["/tool"]}},
}
unavailable = {}
if found:
    available["detailed_annotations"] = {"source": "patch",
                                         "profile_request": {"x": True}}
else:
    unavailable["detailed_annotations"] = "missing"
kind = "receipt" if command == "apply" else "detect"
print(json.dumps({
    "schema": 1, "kind": f"tracelens_patch.{kind}", "summary": f"{framework}: stub",
    "patch": {"status": "applied" if command == "apply" else "not_applied"},
    "available": available, "unavailable": unavailable,
}))
"""


def _tool(root):
    tool = root / "tracelens_patch"
    tool.mkdir()
    (tool / "__main__.py").write_text(STUB_TOOL)
    return tool


def _package(root, name):
    (root / name).mkdir(parents=True)
    (root / name / "__init__.py").write_text("raise RuntimeError('must not import')\n")


def _log(root):
    path = root / "log.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def _environment(root, **extra):
    return {
        **os.environ,
        "PYTHONPATH": str(root),
        "STUB_LOG": str(root / "log.jsonl"),
        **extra,
    }


def _select(root, framework="vllm", argv=None, env=None, timeout=5, **tracelens):
    tracelens.setdefault("tool", str(root / "tracelens_patch"))
    return capabilities.tracelens_capabilities(
        framework,
        argv or [sys.executable, "-S", "-m", framework],
        env or _environment(root),
        root,
        timeout,
        tracelens,
    )


def test_detect_selects_the_requested_capabilities(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "sglang")
    result = _select(
        tmp_path,
        "sglang",
        [sys.executable, "-m", "sglang.launch_server", "--disable-cuda-graph"],
        capabilities=["detailed_annotations", "with_stack"],
    )
    assert result["ready"] is True
    assert result["enabled"] == ["detailed_annotations", "with_stack"]
    assert result["layer"]["args"] == []
    assert result["layer"]["env_prepend"] == {"PYTHONPATH": ["/tool"]}
    assert result["layer"]["profile_request"] == {"x": True}
    [record] = _log(tmp_path)
    assert record["command"] == "detect"
    assert record["argv"] == ["detect", "--framework", "sglang"]


def test_stock_adds_capabilities_the_unpatched_framework_has(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "vllm")
    result = _select(tmp_path, capabilities=["detailed_annotations"], stock=True)
    assert result["enabled"] == ["detailed_annotations", "with_stack"]


def test_detect_looks_for_tools_in_the_given_directory(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "vllm")
    _select(tmp_path, tools_dir="/opt/tracelens/tools")
    [record] = _log(tmp_path)
    assert record["argv"][-2:] == ["--tools-dir", "/opt/tracelens/tools"]


def test_missing_requested_capability_is_reported(tmp_path):
    _tool(tmp_path)
    result = _select(tmp_path, env=_environment(tmp_path, PYTHONPATH=""))
    assert result["ready"] is False
    assert result["unavailable"] == {"detailed_annotations": "missing"}
    assert result["layer"]["args"] == ["--enable-profile-cuda-graph"]


def test_local_runtime_applies_a_copy(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "vllm")
    result = _select(
        tmp_path,
        receipt=str(tmp_path / "r.json"),
        site=str(tmp_path / "site"),
        prepare=True,
    )
    [apply] = _log(tmp_path)
    assert apply["command"] == "apply"
    assert apply["argv"][apply["argv"].index("--mode") + 1] == "copy"
    assert apply["argv"][apply["argv"].index("--site") + 1] == str(tmp_path / "site")
    assert result["patch_status"] == "applied"


def test_an_existing_receipt_is_read_without_running_the_tool(tmp_path):
    _tool(tmp_path)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema": 1,
                "kind": "tracelens_patch.receipt",
                "summary": "image",
                "patch": {"status": "applied"},
                "available": {"with_stack": {"env": {"B": "1"}}},
                "unavailable": {},
            }
        )
    )
    result = _select(tmp_path, receipt=str(receipt), capabilities=["with_stack"])
    assert result["layer"]["env"] == {"B": "1"}
    assert _log(tmp_path) == []


@pytest.mark.parametrize("kind", ["absolute", "env", "env_split"])
def test_console_script_selects_its_shebang_python(tmp_path, kind):
    _tool(tmp_path)
    _package(tmp_path, "vllm")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    interpreter = bindir / "python3"
    interpreter.symlink_to(sys.executable)
    script = bindir / "vllm"
    shebang = {
        "absolute": f"#!{interpreter} -S",
        "env": "#!/usr/bin/env python3",
        "env_split": "#!/usr/bin/env -S python3 -S",
    }[kind]
    script.write_text(shebang + "\nraise RuntimeError('server must not be executed')\n")
    script.chmod(0o755)
    env = {**_environment(tmp_path), "PATH": "bin"}
    assert _select(tmp_path, argv=["vllm", "serve", "model"], env=env)["ready"] is True
    [record] = _log(tmp_path)
    assert record["executable"] == str(interpreter)
    assert record["no_site"] == (kind != "env")


def test_console_script_import_path_matches_server(tmp_path):
    _tool(tmp_path)
    script_root = tmp_path / "runtime"
    _package(script_root, "vllm")
    script = script_root / "serve"
    script.write_text(
        f"#!{sys.executable} -S\nraise RuntimeError('must not execute')\n"
    )
    script.chmod(0o755)
    env = _environment(tmp_path, PYTHONPATH="")
    assert _select(tmp_path, argv=[str(script)], env=env)["ready"] is True


def test_python_script_preserves_startup_options_and_import_path(tmp_path):
    _tool(tmp_path)
    script_root = tmp_path / "runtime"
    _package(script_root, "vllm")
    script = script_root / "serve.py"
    script.write_text("raise RuntimeError('must not execute')\n")
    result = _select(
        tmp_path,
        argv=[sys.executable, "-S", "-W", "ignore", str(script), "--model", "x"],
        env=_environment(tmp_path, PYTHONPATH=""),
    )
    assert result["ready"] is True
    [record] = _log(tmp_path)
    assert record["no_site"] == 1
    assert record["argv"] == ["detect", "--framework", "vllm"]


@pytest.mark.parametrize("flag", ["-I", "-E", "-P", "-SE"])
def test_tool_is_found_when_the_server_hides_its_import_path(tmp_path, flag):
    checkout = tmp_path / "TraceLens"
    checkout.mkdir()
    _tool(checkout)
    _package(tmp_path / "ignored", "vllm")
    result = _select(
        tmp_path,
        argv=[sys.executable, flag, "-m", "vllm.entrypoints.openai.api_server"],
        env=_environment(tmp_path, PYTHONPATH=str(tmp_path / "ignored")),
        tool=str(checkout / "tracelens_patch"),
    )
    [record] = _log(tmp_path)
    assert record["no_site"] == ("S" in flag)
    assert record["found"] is (flag == "-P")
    assert result["ready"] is (flag == "-P")


def _vllm_source(root):
    """vLLM source the stock check can read; importing it would fail."""
    _package(root, "vllm")
    (root / "vllm" / "config").mkdir()
    (root / "vllm" / "config" / "profiler.py").write_text(
        "class ProfilerConfig:\n"
        "    detailed_trace_annotation: bool = False\n"
        "    torch_profiler_with_stack: bool = True\n"
    )


def test_builtin_check_needs_no_tracelens(tmp_path):
    _vllm_source(tmp_path / "serving")
    result = _select(
        tmp_path,
        env=_environment(tmp_path / "serving"),
        tool=None,
        builtin=True,
        capabilities=["detailed_annotations", "graph_capture_trace", "with_stack"],
    )
    assert result["enabled"] == ["detailed_annotations", "with_stack"]
    assert result["unavailable"] == {
        "graph_capture_trace": "the installed vllm does not support it"
    }
    assert result["layer"]["profiler_config"] == {
        "detailed_trace_annotation": True,
        "torch_profiler_with_stack": True,
    }


@pytest.mark.parametrize("hidden", [False, True])
def test_builtin_check_reports_a_framework_the_server_cannot_import(tmp_path, hidden):
    _vllm_source(tmp_path / "serving")
    flag = ["-I"] if hidden else []
    env = _environment(tmp_path / "serving" if hidden else tmp_path / "empty")
    with pytest.raises(RuntimeError, match="stock profiling check.*not importable"):
        _select(
            tmp_path,
            argv=[sys.executable, *flag, "-m", "vllm.entrypoints.openai.api_server"],
            env=env,
            tool=None,
            builtin=True,
            capabilities=["detailed_annotations"],
        )


def test_missing_shebang_interpreter_never_falls_back_to_host(tmp_path):
    _tool(tmp_path)
    script = tmp_path / "serve"
    script.write_text("#!/missing/runtime/python3\n")
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="/missing/runtime/python3"):
        _select(tmp_path, argv=[str(script)])
    assert _log(tmp_path) == []


def test_non_python_shebang_is_rejected(tmp_path):
    _tool(tmp_path)
    script = tmp_path / "serve"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="Unsupported server Python shebang"):
        _select(tmp_path, argv=[str(script)])


def test_missing_tool_is_explicit(tmp_path):
    with pytest.raises(RuntimeError, match="tracelens_patch"):
        _select(tmp_path, tool=str(tmp_path / "absent"))


@pytest.mark.parametrize(
    "extra,expected",
    [
        (
            {
                "STUB_OUTPUT": '{"schema": 1, "error": "vllm is not importable"}',
                "STUB_EXIT": "4",
            },
            "vllm is not importable",
        ),
        ({"STUB_SLEEP": "10"}, "timed out"),
        ({"STUB_OUTPUT": "not json"}, "failed"),
        ({"STUB_OUTPUT": '{"schema": 2}'}, "schema"),
        ({"STUB_OUTPUT": '{"schema": 1, "kind": "other"}'}, "unexpected"),
    ],
)
def test_tool_failures_name_the_interpreter(tmp_path, extra, expected):
    _tool(tmp_path)
    with pytest.raises(RuntimeError) as error:
        _select(tmp_path, env=_environment(tmp_path, **extra), timeout=0.5)
    assert expected in str(error.value)
    assert sys.executable in str(error.value)


def test_modules_import_with_python_no_site_packages():
    directory = Path(capabilities.__file__).parent
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import agentx_profile_capabilities, tracelens_layer; print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(directory)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
