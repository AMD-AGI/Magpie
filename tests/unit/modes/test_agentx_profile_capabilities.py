"""TraceLens's launch runs with the server's interpreter, never Magpie's."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from Magpie.modes.benchmark import agentx_profile_capabilities as capabilities

# Stands in for TraceLens's tracelens_patch: records how it was run and
# answers like ``launch`` does, ready when the framework is importable.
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
if command == "prepare":
    print(json.dumps({"schema": 1, "summary": "prepared"}))
    sys.exit(0)
print(json.dumps({
    "schema": 1, "kind": "tracelens_patch.launch", "ready": found,
    "summary": f"{framework}: stub", "degraded": [] if found else ["missing"],
    "layer": {"args": ["--enable-profile-cuda-graph"], "env": {"A": "1"},
              "env_prepend": {"PYTHONPATH": ["/tool"]}, "profiler_config": {},
              "profiler_config_dirs": {}, "profile_request": {"x": True}},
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


def _launch(root, framework="vllm", argv=None, env=None, timeout=5, **tracelens):
    tracelens.setdefault("tool", str(root / "tracelens_patch"))
    return capabilities.tracelens_launch(
        framework,
        argv or [sys.executable, "-S", "-m", framework],
        env or _environment(root),
        root,
        timeout,
        tracelens,
    )


def test_launch_returns_validated_layer_and_passes_server_args(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "sglang")
    result = _launch(
        tmp_path,
        "sglang",
        [sys.executable, "-m", "sglang.launch_server", "--disable-cuda-graph"],
        receipt="/opt/tracelens/receipt.json",
    )
    assert result["ready"] is True
    assert result["layer"]["args"] == ["--enable-profile-cuda-graph"]
    assert result["layer"]["env_prepend"] == {"PYTHONPATH": ["/tool"]}
    [record] = _log(tmp_path)
    assert record["command"] == "launch"
    assert record["argv"][-3:] == ["-m", "sglang.launch_server", "--disable-cuda-graph"]
    assert (
        record["argv"][record["argv"].index("--receipt") + 1]
        == "/opt/tracelens/receipt.json"
    )


def test_local_runtime_prepares_a_copy_before_launch(tmp_path):
    _tool(tmp_path)
    _package(tmp_path, "vllm")
    _launch(
        tmp_path,
        receipt=str(tmp_path / "r.json"),
        site=str(tmp_path / "site"),
        prepare=True,
    )
    prepare, launch = _log(tmp_path)
    assert prepare["command"] == "prepare" and launch["command"] == "launch"
    assert prepare["argv"][prepare["argv"].index("--mode") + 1] == "copy"
    assert prepare["argv"][prepare["argv"].index("--site") + 1] == str(
        tmp_path / "site"
    )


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
    assert _launch(tmp_path, argv=["vllm", "serve", "model"], env=env)["ready"] is True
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
    assert _launch(tmp_path, argv=[str(script)], env=env)["ready"] is True


def test_python_script_preserves_startup_options_and_import_path(tmp_path):
    _tool(tmp_path)
    script_root = tmp_path / "runtime"
    _package(script_root, "vllm")
    script = script_root / "serve.py"
    script.write_text("raise RuntimeError('must not execute')\n")
    result = _launch(
        tmp_path,
        argv=[sys.executable, "-S", "-W", "ignore", str(script), "--model", "x"],
        env=_environment(tmp_path, PYTHONPATH=""),
    )
    assert result["ready"] is True
    [record] = _log(tmp_path)
    assert record["no_site"] == 1
    assert record["argv"][-3:] == [str(script), "--model", "x"]


def test_missing_shebang_interpreter_never_falls_back_to_host(tmp_path):
    _tool(tmp_path)
    script = tmp_path / "serve"
    script.write_text("#!/missing/runtime/python3\n")
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="/missing/runtime/python3"):
        _launch(tmp_path, argv=[str(script)])
    assert _log(tmp_path) == []


def test_non_python_shebang_is_rejected(tmp_path):
    _tool(tmp_path)
    script = tmp_path / "serve"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="Unsupported server Python shebang"):
        _launch(tmp_path, argv=[str(script)])


def test_missing_tool_is_explicit(tmp_path):
    with pytest.raises(RuntimeError, match="tracelens_patch"):
        _launch(tmp_path, tool=str(tmp_path / "absent"))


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
        _launch(tmp_path, env=_environment(tmp_path, **extra), timeout=0.5)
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
