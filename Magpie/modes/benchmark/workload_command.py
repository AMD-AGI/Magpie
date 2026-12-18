# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Launch both workload passes with the same Python interpreter and arguments."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_PYTHON_NAME = re.compile(r"python(\d+(\.\d+)*)?")
_TERMINATE_GRACE_SECONDS = 30.0


def words(value: Any) -> list[str]:
    """Parse the workload command without shell expansion."""
    if isinstance(value, str):
        try:
            parts = shlex.split(value)
        except ValueError as exc:
            raise ValueError(f"workload_command cannot be split into words: {exc}") from exc
    elif isinstance(value, (list, tuple)) and all(isinstance(word, str) for word in value):
        parts = list(value)
    else:
        raise ValueError("workload_command must be a list of words (strings: quote a number) or one command line")
    if not parts or not parts[0].strip():
        raise ValueError("workload_command must name a command")
    if not _PYTHON_NAME.fullmatch(Path(parts[0]).name):
        raise ValueError(
            "workload_command must start with the Python interpreter that runs the engine (python, python3, "
            f"python3.12, or a path to one). Got {parts[0]!r}.")
    return parts


def resolved(parts: Sequence[str], env: Mapping[str, str], cwd: str) -> list[str]:
    """Resolve the interpreter path without following virtualenv symlinks."""
    name = parts[0]
    found = name if os.sep in name else shutil.which(name, path=env.get("PATH", os.defpath))
    path = os.path.abspath(os.path.join(cwd, found)) if found else None
    if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
        where = f"at {path}" if os.sep in name else "on the PATH of the run (the inherited one, or the one of envs)"
        raise ValueError(f"workload_command: no executable {name!r} {where}")
    return [path, *parts[1:]]


def _signal_group(pid: int, signum: int) -> None:
    try:
        os.killpg(pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def run(argv: Sequence[str], env: Mapping[str, str], cwd: str, timeout: float | None) -> dict[str, Any]:
    """Run the command in a new session and clean up remaining workers on exit."""
    started, clock = time.time(), time.monotonic()
    process = subprocess.Popen(list(argv), cwd=cwd, env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, errors="replace", start_new_session=True)
    timed_out, stdout, stderr = False, "", ""
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _signal_group(process.pid, signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(timeout=_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _signal_group(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate()
    finally:
        if process.poll() is None:
            _signal_group(process.pid, signal.SIGKILL)
            process.wait()
        _signal_group(process.pid, signal.SIGTERM)
    return {"returncode": process.returncode, "timed_out": timed_out, "started_unix": started,
            "seconds": round(time.monotonic() - clock, 3), "stdout": stdout or "", "stderr": stderr or ""}
