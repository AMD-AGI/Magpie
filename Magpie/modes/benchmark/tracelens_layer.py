###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Run TraceLens's ``tracelens_patch`` and merge its launch layer.

TraceLens decides what detail a trace needs for the installed framework and
returns it as a launch layer: server ``args``, ``env``, ``env_prepend`` path
entries, vLLM ``profiler_config`` fields, ``profiler_config_dirs`` (fields
that take a directory, named relative to the trace directory) and
``profile_request`` fields. Magpie merges the layer without reading framework
versions: the user's own settings and Magpie's capture-window and output keys
always win.

Standard library only: AgentX imports this module inside the serving image.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

SCHEMA = 1
TOOL_DIR_NAME = "tracelens_patch"
IMAGE_RECEIPT = "/opt/tracelens/receipt.json"
CONTAINER_TOOL = f"/opt/tracelens/tool/{TOOL_DIR_NAME}"

_LAYER_KEYS = {
    "args": list,
    "env": dict,
    "env_prepend": dict,
    "profiler_config": dict,
    "profiler_config_dirs": dict,
    "profile_request": dict,
}


class TraceLensToolError(RuntimeError):
    """``tracelens_patch`` could not run or returned output Magpie cannot use."""


def run_tool(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Run a ``tracelens_patch`` command and return its JSON output."""
    label = " ".join(command[:6])
    try:
        proc = subprocess.run(
            command,
            env=env,
            cwd=cwd,
            timeout=timeout,
            text=True,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TraceLensToolError(f"{label} timed out after {timeout:g}s") from exc
    except OSError as exc:
        raise TraceLensToolError(f"{label} failed to start: {exc}") from exc
    try:
        out = json.loads(proc.stdout)
    except ValueError:
        out = None
    if proc.returncode != 0 or not isinstance(out, dict):
        detail = out.get("error") if isinstance(out, dict) else None
        detail = detail or (proc.stderr or proc.stdout or "").strip()[-2000:]
        raise TraceLensToolError(f"{label} failed (exit {proc.returncode}): {detail}")
    if out.get("schema") != SCHEMA:
        raise TraceLensToolError(
            f"{label} returned schema {out.get('schema')!r}; Magpie supports {SCHEMA}. "
            "Use a TraceLens ref that matches this Magpie."
        )
    return out


def prepare_command(
    tool: str, framework: str, mode: str, receipt: str, site: str | None = None
) -> list[str]:
    command = [tool, "prepare", "--framework", framework, "--mode", mode]
    if site:
        command += ["--site", site]
    return command + ["--receipt", receipt]


def launch_command(
    tool: str,
    framework: str,
    server_args: Iterable[str],
    receipt: str | None = None,
    site: str | None = None,
) -> list[str]:
    command = [tool, "launch", "--framework", framework]
    if receipt:
        command += ["--receipt", receipt]
    if site:
        command += ["--site", site]
    return command + ["--", *server_args]


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def validate_launch(out: Any) -> dict[str, Any]:
    """Check ``launch`` output and return the fields Magpie keeps."""
    if not isinstance(out, dict) or out.get("kind") != "tracelens_patch.launch":
        raise TraceLensToolError("tracelens_patch launch returned an unexpected object")
    return validate_result(out)


def validate_result(out: Any) -> dict[str, Any]:
    """Check a launch result (fresh or recorded) and return it in canonical form."""
    if not isinstance(out, dict):
        raise TraceLensToolError("TraceLens launch result must be an object")
    layer = out.get("layer")
    if not isinstance(layer, dict):
        raise TraceLensToolError("tracelens_patch launch returned no layer")
    canonical: dict[str, Any] = {}
    for key, kind in _LAYER_KEYS.items():
        value = layer.get(key, kind())
        if not isinstance(value, kind):
            raise TraceLensToolError(
                f"tracelens_patch layer {key} must be a {kind.__name__}"
            )
        canonical[key] = value
    if not _strings(canonical["args"]):
        raise TraceLensToolError("tracelens_patch layer args must be strings")
    if not all(
        isinstance(k, str) and isinstance(v, str) for k, v in canonical["env"].items()
    ):
        raise TraceLensToolError(
            "tracelens_patch layer env must map strings to strings"
        )
    if not all(
        isinstance(k, str) and _strings(v) for k, v in canonical["env_prepend"].items()
    ):
        raise TraceLensToolError(
            "tracelens_patch layer env_prepend must map to string lists"
        )
    for key, name in canonical["profiler_config_dirs"].items():
        path = PurePosixPath(name) if isinstance(name, str) else None
        if path is None or path.is_absolute() or ".." in path.parts or not name:
            raise TraceLensToolError(
                f"tracelens_patch profiler_config_dirs.{key} must be a relative name"
            )
    if type(out.get("ready")) is not bool or not _strings(out.get("degraded", [])):
        raise TraceLensToolError(
            "tracelens_patch launch returned an invalid ready/degraded"
        )
    return {
        "ready": out["ready"],
        "summary": str(out.get("summary", "")),
        "degraded": list(out.get("degraded", [])),
        "notes": [str(note) for note in out.get("notes", [])],
        "patch_status": out.get("patch_status"),
        "tracelens_commit": out.get("tracelens_commit"),
        "receipt_sha256": out.get("receipt_sha256"),
        "layer": canonical,
    }


def summary(result: dict[str, Any]) -> dict[str, Any]:
    """The parts of a launch result worth recording next to a capture."""
    return {
        key: result[key]
        for key in ("ready", "summary", "degraded", "patch_status", "tracelens_commit")
    }


def require_ready(result: dict[str, Any], what: str) -> None:
    if not result["ready"]:
        degraded = "; ".join(result["degraded"]) or "no detail available"
        raise RuntimeError(
            f"TraceLens reports this runtime is not ready for {what}: "
            f"{result['summary']} ({degraded})"
        )


def _flag(token: str) -> str:
    return token.split("=", 1)[0].replace("_", "-")


def merge_args(argv: list[str], layer: dict[str, Any]) -> list[str]:
    """Server flags from the layer that ``argv`` does not already carry."""
    present = {_flag(token) for token in argv if token.startswith("-")}
    return [token for token in layer["args"] if _flag(token) not in present]


def merge_env(env: dict[str, Any], layer: dict[str, Any]) -> list[str]:
    """Set layer variables the user did not set; return the ones the user kept."""
    kept = []
    for name, value in layer["env"].items():
        if name in env and str(env[name]) != value:
            kept.append(name)
            continue
        env[name] = value
    return kept


def prepend_env(
    env: dict[str, Any], layer: dict[str, Any], base: dict[str, str] | None = None
) -> None:
    """Put layer path entries first, ahead of the value the server would see.

    ``base`` is the environment the server inherits (the image's or the
    host's) and is used for a variable ``env`` does not set itself.
    """
    for name, entries in layer["env_prepend"].items():
        current = env[name] if name in env else (base or {}).get(name, "")
        rest = [part for part in str(current or "").split(os.pathsep) if part]
        env[name] = os.pathsep.join(
            entries + [part for part in rest if part not in entries]
        )


def profiler_config(
    layer: dict[str, Any], trace_dir: str | Path, owned: Iterable[str]
) -> tuple[dict[str, Any], list[str]]:
    """vLLM ``--profiler-config`` fields from the layer, minus Magpie-owned keys."""
    owned = set(owned)
    options: dict[str, Any] = {}
    clashes = []
    for name, value in layer["profiler_config"].items():
        if name in owned:
            clashes.append(name)
        else:
            options[name] = value
    for name, directory in layer["profiler_config_dirs"].items():
        if name in owned:
            clashes.append(name)
        else:
            options[name] = str(PurePosixPath(str(trace_dir)) / directory)
    return options, clashes


def profile_request(layer: dict[str, Any], owned: Iterable[str]) -> dict[str, Any]:
    """``/start_profile`` fields from the layer, minus Magpie-owned keys."""
    owned = set(owned)
    return {k: v for k, v in layer["profile_request"].items() if k not in owned}
