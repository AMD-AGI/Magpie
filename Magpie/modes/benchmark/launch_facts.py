# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Collect the original workload and framework details for the kernel report."""

from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

_DTYPE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,31}")


def _script_python(executable: str, path: str | None = None) -> str | None:
    """Resolve a console script's interpreter from its shebang."""
    try:
        with open(executable, "rb") as stream:
            first = stream.readline(512).decode("utf-8", "replace").strip()
    except OSError:
        return None
    if not first.startswith("#!"):
        return None
    try:
        parts = shlex.split(first[2:])
    except ValueError:
        return None
    if not parts:
        return None
    if Path(parts[0]).name == "env" and len(parts) > 1:
        return shutil.which(parts[-1], path=path)
    return parts[0]


def framework_identity(python: str, package: str,
                       env: Mapping[str, str] | None = None) -> dict[str, str | None]:
    """Read package metadata with the interpreter and environment used by the engine."""
    code = (
        "import importlib.metadata as m\n"
        f"print(m.version({package!r}))"
    )
    try:
        version = subprocess.run(
            [python, "-c", code], capture_output=True, text=True, timeout=120, check=False,
            env=None if env is None else {str(name): str(value) for name, value in env.items()},
        ).stdout.strip().splitlines()[-1]
    except (OSError, subprocess.SubprocessError, IndexError):
        version = None
    return {"name": package, "installed_version": version or None, "python": python}


def client_settings(workspace: Path, env: Mapping) -> dict:
    """Return client settings only when all matching log entries agree."""
    keys = {"model", "backend", "base_url", "num_prompts", "num_warmups", "seed", "max_concurrency"}
    facts = []
    try:
        with (Path(workspace) / "benchmark_stdout.log").open(errors="replace") as stream:
            for line in stream:
                if not line.lstrip().startswith("Namespace("):
                    continue
                try:
                    call = ast.parse(line.strip(), mode="eval").body
                    values = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords if kw.arg in keys}
                    url = urlsplit(values.get("base_url") or "")
                    if (values.get("model") != env.get("MODEL") or values.get("backend") != "vllm"
                            or url.hostname not in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
                            or (env.get("PORT") and str(url.port) != str(env["PORT"]))
                            or any(env.get(key) is not None and str(values.get(name)) != str(env[key])
                                   for key, name in (("NUM_PROMPTS", "num_prompts"), ("CONC", "max_concurrency")))):
                        continue
                except (AttributeError, RecursionError, SyntaxError, TypeError, ValueError):
                    continue
                facts.append({key: values[option] for key, option in (
                    ("seed", "seed"), ("warmup_prompts", "num_warmups"), ("requests", "num_prompts"))
                    if type(values.get(option)) is int})
    except OSError:
        return {}
    return facts[0] if facts and all(item == facts[0] for item in facts) else {}


def report_facts(config, workspace: Path, preprocess, command) -> dict:
    """Collect model precision, framework version and client settings when available."""
    env = {**os.environ, **{str(k).upper(): str(v) for k, v in config.envs.items()}}
    facts = {}
    if command:
        python = command["argv"][0]
    else:
        env.update({str(key): str(value) for key, value in ((preprocess or {}).get("server_env") or {}).items()})
        args = env.get(f"EXTRA_{config.framework.upper()}_ARGS", "").split()
        if not getattr(config, "client_command", None):
            facts.update(client_settings(workspace, {**env, "MODEL": str(config.model)}))
        if config.framework == "vllm":
            tool = shutil.which("vllm", path=env.get("PATH"))
            python = _script_python(tool, env.get("PATH")) if tool else None
        else:
            python = shutil.which("python3", path=env.get("PATH"))
        for index, arg in enumerate(args):
            name, sep, value = arg.partition("=")
            if name == "--dtype":
                value = value if sep else next(iter(args[index + 1:]), "")
                if _DTYPE_NAME.fullmatch(value):
                    facts["dtype"] = value
    if python and re.fullmatch(r"python[\d.]*", Path(python).name):
        version = framework_identity(python, config.framework, env).get("installed_version")
        if version:
            facts["framework_version"] = version
    return facts
