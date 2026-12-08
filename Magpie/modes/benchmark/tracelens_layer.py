###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Run TraceLens's ``tracelens_patch`` and merge the capabilities Magpie selects.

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
IMAGE_TOOLS = "/opt/tracelens/tools"
CONTAINER_CHECKOUT = "/opt/tracelens/src"
DEFAULT_CAPABILITIES = (
    "detailed_annotations",
    "graph_capture_trace",
    "record_shapes",
    "with_stack",
    "kernel_shapes",
    "trace_markers",
)
_OUTPUT_KINDS = ("tracelens_patch.receipt", "tracelens_patch.detect")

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
    end = command.index("--framework") + 2 if "--framework" in command else 6
    label = " ".join(command[:end])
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


def tool_pythonpath(tool: str | Path, pythonpath: str | None = None) -> str:
    """``PYTHONPATH`` that lets ``python3 -m tracelens_patch`` import ``tool``."""
    checkout = str(Path(tool).resolve().parent)
    return os.pathsep.join(part for part in (checkout, pythonpath) if part)


def apply_command(
    framework: str, mode: str, receipt: str, site: str | None = None
) -> list[str]:
    command = ["-m", TOOL_DIR_NAME, "apply", "--framework", framework, "--mode", mode]
    if site:
        command += ["--site", site]
    return command + ["--receipt", receipt]


def detect_command(framework: str, tools_dir: str | None = None) -> list[str]:
    command = ["-m", TOOL_DIR_NAME, "detect", "--framework", framework]
    return command + ["--tools-dir", tools_dir] if tools_dir else command


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def stock(out: Any, requested: Iterable[str] = ()) -> list[str]:
    """``requested`` plus the capabilities the unpatched framework already has."""
    names = list(requested)
    available = out.get("available") if isinstance(out, dict) else None
    for name in DEFAULT_CAPABILITIES:
        spec = (available or {}).get(name)
        if isinstance(spec, dict) and spec.get("source") == "upstream":
            names += [name] if name not in names else []
    return names


def select(out: Any, capabilities: Iterable[str]) -> dict[str, Any]:
    """Merge the requested capabilities TraceLens reports available into a layer."""
    if not isinstance(out, dict) or out.get("kind") not in _OUTPUT_KINDS:
        raise TraceLensToolError("tracelens_patch returned an unexpected object")
    if out.get("schema") != SCHEMA:
        raise TraceLensToolError(
            f"tracelens_patch output has schema {out.get('schema')!r}; "
            f"Magpie supports {SCHEMA}"
        )
    available, unavailable = out.get("available"), out.get("unavailable")
    if not isinstance(available, dict) or not isinstance(unavailable, dict):
        raise TraceLensToolError("tracelens_patch returned no capabilities")
    layer: dict[str, Any] = {key: kind() for key, kind in _LAYER_KEYS.items()}
    if isinstance(out.get("site"), str) and out["site"]:
        layer["env_prepend"]["PYTHONPATH"] = [out["site"]]
    enabled, missing = [], {}
    for name in capabilities:
        if name in available:
            spec = available[name]
            if not isinstance(spec, dict):
                raise TraceLensToolError(
                    f"tracelens_patch capability {name} is malformed"
                )
            for arg in spec.get("server_args", []):
                if arg not in layer["args"]:
                    layer["args"].append(arg)
            for key, entries in (spec.get("env_prepend") or {}).items():
                merged = layer["env_prepend"].setdefault(key, [])
                merged += [entry for entry in entries if entry not in merged]
            for key in (
                "env",
                "profiler_config",
                "profiler_config_dirs",
                "profile_request",
            ):
                layer[key].update(spec.get(key) or {})
            enabled.append(name)
        elif name in unavailable:
            missing[name] = str(unavailable[name])
    patch = out.get("patch") or {}
    framework = out.get("framework") or {}
    return validate_result(
        {
            "ready": not missing,
            "summary": out.get("summary")
            or f"{framework.get('framework')} {framework.get('version')}: "
            f"patch {patch.get('status')}",
            "degraded": [f"{name}: {reason}" for name, reason in missing.items()],
            "patch_status": patch.get("status"),
            "tracelens_commit": out.get("tracelens_commit"),
            "enabled": enabled,
            "unavailable": missing,
            "layer": layer,
        }
    )


def validate_result(out: Any) -> dict[str, Any]:
    """Check a selection result (fresh or recorded) and return it in canonical form."""
    if not isinstance(out, dict):
        raise TraceLensToolError("TraceLens result must be an object")
    layer = out.get("layer")
    if not isinstance(layer, dict):
        raise TraceLensToolError("TraceLens result has no layer")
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
        raise TraceLensToolError("TraceLens result has an invalid ready/degraded")
    unavailable = out.get("unavailable", {})
    if not _strings(out.get("enabled", [])) or not isinstance(unavailable, dict):
        raise TraceLensToolError("TraceLens result has invalid capabilities")
    return {
        "ready": out["ready"],
        "summary": str(out.get("summary", "")),
        "degraded": list(out.get("degraded", [])),
        "patch_status": out.get("patch_status"),
        "tracelens_commit": out.get("tracelens_commit"),
        "enabled": list(out.get("enabled", [])),
        "unavailable": {str(k): str(v) for k, v in unavailable.items()},
        "layer": canonical,
    }


def summary(result: dict[str, Any]) -> dict[str, Any]:
    """The parts of a selection result worth recording next to a capture."""
    return {
        key: result[key]
        for key in (
            "ready",
            "summary",
            "enabled",
            "degraded",
            "patch_status",
            "tracelens_commit",
        )
    }


def require_ready(result: dict[str, Any], what: str) -> None:
    """Fail when any requested capability is unavailable."""
    require(result, list(result["unavailable"]), what)


def require(result: dict[str, Any], names: Iterable[str], what: str) -> None:
    missing = [name for name in names if name not in result["enabled"]]
    if missing:
        reasons = "; ".join(
            f"{name}: {result['unavailable'].get(name, 'not requested or not offered')}"
            for name in missing
        )
        raise RuntimeError(
            f"TraceLens cannot provide {', '.join(missing)} for {what}: "
            f"{result['summary']} ({reasons})"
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
    """Put layer path entries first; ``base`` is the environment the server inherits."""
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
