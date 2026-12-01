###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.
###############################################################################
"""Ask TraceLens what a profiled launch needs, using the server's interpreter.

TraceLens's ``tracelens_patch`` reads the framework that this interpreter
would import, so it must run with the server's Python, never Magpie's. This
module uses only the standard library: it runs inside the serving image.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shlex
import shutil
import time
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
) -> tuple[list[str], str]:
    executable = _resolve_executable(argv[0], env, cwd)
    arguments = argv[1:]
    script_directory = ""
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
        if re.fullmatch(r"-[bBdEHiIOPqRsSuv]+", arg) or arg.startswith(("-W", "-X")):
            # -i would leave the tool at an interactive prompt. Imports are unchanged.
            retained = arg.replace("i", "") if not arg.startswith(("-W", "-X")) else arg
            if retained != "-":
                prefix.append(retained)
            index += 1
            continue
        raise ValueError(f"Unsupported server Python option {arg!r}: {executable}")
    return prefix, script_directory


def tracelens_launch(
    framework: str,
    argv: list[str],
    env: dict[str, str],
    cwd: str | Path,
    timeout: float,
    tracelens: dict[str, Any],
) -> dict[str, Any]:
    """Run TraceLens's launch for the resolved server argv in its runtime.

    ``tracelens`` names the ``tool`` directory, the ``receipt`` and, for a
    runtime Magpie prepares itself, ``prepare: true`` with a ``site`` for the
    patched copy. Never substitutes the Magpie interpreter.
    """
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
    tool = (tracelens or {}).get("tool")
    if not isinstance(tool, str) or not Path(tool, "__main__.py").is_file():
        raise RuntimeError(
            f"AgentX detailed annotations need TraceLens's tracelens_patch; not found: {tool!r}"
        )
    location = Path(cwd).absolute()
    try:
        prefix, script_directory = _python_prefix(argv, env, location)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot select the TraceLens interpreter for {argv[0]!r}: {exc}"
        ) from exc
    tool_env = dict(env)
    if script_directory:
        # The server script's directory is first on its sys.path.
        tool_env["PYTHONPATH"] = os.pathsep.join(
            part for part in (script_directory, env.get("PYTHONPATH", "")) if part
        )
    deadline = time.monotonic() + timeout
    receipt = tracelens.get("receipt")
    try:
        if tracelens.get("prepare"):
            tracelens_layer.run_tool(
                [
                    *prefix,
                    *tracelens_layer.prepare_command(
                        tool, framework, "copy", receipt, tracelens.get("site")
                    ),
                ],
                timeout=max(0.001, deadline - time.monotonic()),
                env=tool_env,
                cwd=location,
            )
        out = tracelens_layer.run_tool(
            [
                *prefix,
                *tracelens_layer.launch_command(
                    tool, framework, argv[1:], receipt=receipt
                ),
            ],
            timeout=max(0.001, deadline - time.monotonic()),
            env=tool_env,
            cwd=location,
        )
        return tracelens_layer.validate_launch(out)
    except tracelens_layer.TraceLensToolError as exc:
        raise RuntimeError(
            f"AgentX {framework} TraceLens launch failed using {shlex.join(prefix)}: {exc}"
        ) from exc
