###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.
###############################################################################
"""Ask TraceLens which capabilities the server's runtime has, using its interpreter.

Standard library only: it runs inside the serving image.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
from typing import Any

if __package__:
    from . import tracelens_layer
else:
    import tracelens_layer

_PYTHON_NAME = re.compile(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?(?:\.exe)?$")


def _resolve_executable(executable: str, env: dict[str, str], cwd: Path) -> str:
    if os.sep in executable:
        path = Path(executable)
        path = path if path.is_absolute() else cwd / path
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Server executable is unavailable: {path}")
        # Preserve virtualenv symlinks: resolving them can select another install.
        return str(path.absolute())
    search_path = os.pathsep.join(
        str(Path(part) if Path(part).is_absolute() else cwd / part)
        for part in env.get("PATH", os.defpath).split(os.pathsep)
    )
    resolved = shutil.which(executable, path=search_path)
    if resolved is None:
        raise ValueError(f"Server executable is unavailable on its PATH: {executable}")
    return resolved


def _python_prefix(
    argv: list[str], env: dict[str, str], cwd: Path
) -> tuple[list[str], str, bool]:
    executable = _resolve_executable(argv[0], env, cwd)
    arguments = argv[1:]
    script_directory = ""
    ignores_environment = False
    if not _PYTHON_NAME.fullmatch(Path(executable).name):
        with open(executable, "rb") as handle:
            line = handle.readline(4096)
        if not line.startswith(b"#!"):
            raise ValueError(f"Server executable has no Python shebang: {executable}")
        try:
            shebang = shlex.split(line[2:].decode("utf-8").strip())
        except (UnicodeError, ValueError) as exc:
            raise ValueError(f"Invalid server Python shebang: {executable}") from exc
        if shebang and Path(shebang[0]).name == "env":
            shebang = shebang[1:]
            if shebang[:1] == ["-S"]:
                shebang = shebang[1:]
        if not shebang or not _PYTHON_NAME.fullmatch(Path(shebang[0]).name):
            raise ValueError(f"Unsupported server Python shebang: {executable}")
        script_directory = str(Path(executable).parent)
        executable = _resolve_executable(shebang[0], env, cwd)
        arguments = shebang[1:]

    prefix = [executable]
    index = 0
    while index < len(arguments):
        arg = arguments[index]
        if arg in {"-m", "-c"}:
            break
        if arg == "--" or not arg.startswith("-"):
            if arg == "--" and index + 1 >= len(arguments):
                raise ValueError(f"Missing Python script after --: {executable}")
            script = arguments[index + 1] if arg == "--" else arg
            if script != "-":
                path = Path(script)
                script_directory = str(
                    (path if path.is_absolute() else cwd / path).parent
                )
            break
        if arg in {"-W", "-X", "--check-hash-based-pycs"}:
            if index + 1 >= len(arguments):
                raise ValueError(f"Incomplete Python option {arg}: {executable}")
            prefix.extend(arguments[index : index + 2])
            index += 2
            continue
        if arg.startswith(("-W", "-X")):
            prefix.append(arg)
            index += 1
            continue
        if re.fullmatch(r"-[bBdEHiIOPqRsSuv]+", arg):
            # -i would leave the tool at an interactive prompt; -E, -I and -P
            # would hide the TraceLens checkout, which reaches the tool through
            # PYTHONPATH. -I also implies -s, which is kept.
            ignores_environment |= "E" in arg or "I" in arg
            retained = re.sub("[iEP]", "", arg.replace("I", "s"))
            if retained != "-":
                prefix.append(retained)
            index += 1
            continue
        raise ValueError(f"Unsupported server Python option {arg!r}: {executable}")
    return prefix, script_directory, ignores_environment


def tracelens_capabilities(
    framework: str,
    argv: list[str],
    env: dict[str, str],
    cwd: str | Path,
    timeout: float,
    tracelens: dict[str, Any],
) -> dict[str, Any]:
    if framework not in {"sglang", "vllm"}:
        raise ValueError("AgentX detailed profiling supports SGLang and vLLM")
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(arg, str) or "\0" in arg for arg in argv)
        or not argv[0]
    ):
        raise ValueError("AgentX TraceLens launch requires the resolved server argv")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("AgentX TraceLens launch timeout must be positive and finite")
    builtin = bool((tracelens or {}).get("builtin"))
    tool = (tracelens or {}).get("tool")
    if not builtin and (
        not isinstance(tool, str) or not Path(tool, "__main__.py").is_file()
    ):
        raise RuntimeError(
            f"AgentX detailed annotations need TraceLens's tracelens_patch; not found: {tool!r}"
        )
    location = Path(cwd).absolute()
    try:
        prefix, script_directory, ignores_environment = _python_prefix(
            argv, env, location
        )
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot select the TraceLens interpreter for {argv[0]!r}: {exc}"
        ) from exc
    server_path = "" if ignores_environment else env.get("PYTHONPATH", "")
    pythonpath = os.pathsep.join(
        part for part in (script_directory, server_path) if part
    )
    if not builtin:
        pythonpath = tracelens_layer.tool_pythonpath(tool, pythonpath)
    tool_env = dict(env)
    if pythonpath:
        tool_env["PYTHONPATH"] = pythonpath
    else:
        tool_env.pop("PYTHONPATH", None)
    receipt = tracelens.get("receipt")
    capabilities = tracelens.get("capabilities", tracelens_layer.DEFAULT_CAPABILITIES)
    try:
        if builtin:
            out = tracelens_layer.run_tool(
                [*prefix, *tracelens_layer.stock_command(framework)],
                timeout=timeout,
                env=tool_env,
                cwd=location,
                label=f"{shlex.join(prefix)} <Magpie stock profiling check> {framework}",
            )
        elif receipt and Path(receipt).is_file() and not tracelens.get("prepare"):
            try:
                out = json.loads(Path(receipt).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise tracelens_layer.TraceLensToolError(
                    f"cannot read TraceLens receipt {receipt}: {exc}"
                ) from exc
        else:
            if tracelens.get("prepare"):
                args = tracelens_layer.apply_command(
                    framework, "copy", receipt, tracelens.get("site")
                )
            else:
                args = tracelens_layer.detect_command(
                    framework, tracelens.get("tools_dir")
                )
            out = tracelens_layer.run_tool(
                [*prefix, *args], timeout=timeout, env=tool_env, cwd=location
            )
        if tracelens.get("stock"):
            capabilities = tracelens_layer.stock(out, capabilities)
        return tracelens_layer.select(out, capabilities)
    except tracelens_layer.TraceLensToolError as exc:
        step = "stock profiling check" if builtin else "TraceLens"
        raise RuntimeError(
            f"AgentX {framework} {step} failed using {shlex.join(prefix)}: {exc}"
        ) from exc
