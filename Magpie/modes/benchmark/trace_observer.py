# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Prepare ProfileLens hooks for the original run and locate worker trace exports."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

OBSERVER_DIR = "profilelens_observer"
RECEIPT_NAME = "receipt.json"
SCRIPT_MARKER = 'env "${MAGPIE_SERVER_ENV[@]}"'
HOST_RUN_VARIABLE = "MAGPIE_OBSERVED_HOST_RUN"
SETUP_SCHEMA = "profilelens-trace-setup/1"
SETUP_RESULT_SCHEMA = "profilelens-trace-setup-result/1"
EXPORT_SCHEMA = "profilelens-trace-export/1"
_PREPARE_TIMEOUT_SECONDS = 300
_SERVER_SET = "MAGPIE_SERVER_ENV_"
_SERVER_UNSET = "MAGPIE_SERVER_UNSET_"


def trace_defaults(framework: str, env: MutableMapping[str, str]) -> None:
    """Apply vLLM trace defaults without overriding user settings."""
    if framework != "vllm":
        return
    # Inherited ROCprofiler registration can suppress GPU events in vLLM workers.
    env.setdefault("ROCPROFILER_SET_ROCPROFILER_REGISTER_LIBRARY", "0")
    # Queue interposition can stall vLLM workers at /start_profile.
    env.setdefault("ROCPROFILER_QUEUE_INTERPOSITION", "0")


def _hook_settings(
    env: Mapping[str, str], additions: Mapping[str, Any], *, server: bool
) -> tuple[list[str], dict[str, str]]:
    """Prepend hook paths to the search paths the engine will inherit."""
    unset = [str(name) for name in additions.get("unset") or ()]
    prepend = additions.get("prepend_path") or {}
    values = {name: str(value) for name, value in (additions.get("set") or {}).items()}
    for name in {*unset, *prepend, *values}:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"not a variable name: {name}")
    for name, entries in prepend.items():
        # The shell applies its server-only assignments after its removals.
        current = "" if name in unset else env.get(name, "")
        if server:
            current = env.get(_SERVER_SET + name, "" if _SERVER_UNSET + name in env else current)
        paths = [str(entry) for entry in entries]
        kept = [part for part in current.split(":") if part and part not in paths]
        values.setdefault(name, ":".join([*paths, *kept]))
    return unset, values


def _server_environment(
    env: MutableMapping[str, str], additions: Mapping[str, Any]
) -> tuple[dict[str, str], list[str]]:
    """Clear server overrides for variables the hooks explicitly unset."""
    unset, values = _hook_settings(env, additions, server=True)
    cleared = []
    for name in sorted(set(unset).difference(values)):
        if env.pop(_SERVER_SET + name, None) is not None:
            cleared.append(name)
    return {
        **{_SERVER_UNSET + name: "1" for name in unset},
        **{_SERVER_SET + name: value for name, value in values.items()},
    }, cleared


def wanted(config) -> bool:
    """Check whether the local run requests ProfileLens trace hooks."""
    settings = config.profiler.profilelens
    return bool(settings.enabled and getattr(settings, "original_trace_hooks", True)
                and getattr(config, "run_mode", "local") == "local")


def observer_dir(workspace: Path) -> Path:
    return Path(workspace).resolve() / OBSERVER_DIR


def read_receipt(workspace: Path) -> dict[str, Any] | None:
    try:
        receipt = json.loads((observer_dir(workspace) / RECEIPT_NAME).read_text())
    except (OSError, ValueError):
        return None
    return receipt if isinstance(receipt, dict) else None


def _write_receipt(workspace: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    directory = observer_dir(workspace)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / RECEIPT_NAME).write_text(json.dumps(receipt, indent=1) + "\n")
    except OSError as exc:
        receipt["receipt_error"] = str(exc)
    return receipt


def run_id_of(workspace: Path) -> str:
    """Use the original run ID even if the workspace was moved."""
    recorded = (read_receipt(workspace) or {}).get("run_id")
    if isinstance(recorded, str) and recorded:
        return recorded
    name = re.sub(r"[^A-Za-z0-9._-]", "-", Path(workspace).name).strip("-.") or "run"
    return name[:100]


def launcher_gap(script: Path | None, magpie_script: bool = True) -> str | None:
    """Check whether the launcher can isolate server hooks from the client."""
    if script is None or not Path(script).is_file():
        return f"the benchmark script was not found ({script})"
    if not magpie_script:
        return (f"{Path(script).name} is not one of Magpie's benchmark scripts, so the server-only "
                "environment is not applied to it: a custom launcher is not given the worker hooks, "
                "because its client and helpers would get them too")
    try:
        text = Path(script).read_text(errors="replace")
    except OSError as exc:
        return f"the benchmark script could not be read ({exc})"
    if SCRIPT_MARKER not in text:
        return (f"{Path(script).name} does not start its server behind {SCRIPT_MARKER} "
                "(Magpie's own benchmark scripts do): a custom launcher is not given the "
                "worker hooks, because its client and helpers would get them too")
    common = Path(script).parent / "magpie_bench_common.sh"
    try:
        if "magpie_server_env()" not in common.read_text(errors="replace"):
            return f"{common} does not define magpie_server_env"
    except OSError:
        return f"{common} is not next to the benchmark script"
    return None


def _ended_by_the_bound(seconds: float) -> str:
    return (f"`profilelens served prepare-trace` did not finish within the {_PREPARE_TIMEOUT_SECONDS:g} s "
            f"Magpie gives this step and was ended by Magpie after {seconds:.1f} s")


def _unobserved(workspace: Path, receipt: Mapping[str, Any]) -> None:
    """Warn when a served benchmark continues without worker hooks."""
    code = receipt.get("returncode")
    if receipt.get("status") == "unsupported_launcher":
        cause = "its benchmark script is not one that Magpie gives a server-only environment"
    elif receipt.get("timed_out"):
        cause = _ended_by_the_bound(receipt["seconds"])
    elif code not in (None, 0):
        cause = f"`profilelens served prepare-trace` exited with code {code}" + (
            " (the code of a command line this ProfileLens does not take)" if code == 2 else "")
    elif code == 0:
        cause = "the answer of `profilelens served prepare-trace` could not be used"
    else:
        cause = "`profilelens served prepare-trace` could not be run"
    logger.warning("ProfileLens: the worker hooks this run asked for were not prepared, so it goes on unobserved: "
                   "%s. The receipt has the detail: %s", cause, observer_dir(workspace) / RECEIPT_NAME)


def prepare(config, workspace: Path, *, launcher: str, applied_through: str) -> dict[str, Any]:
    """Request the worker environment from ProfileLens and save the setup result."""
    from .profilelens_request import (
        analysis_python,
        subprocess_environment,
        tensor_parallel_size,
    )

    workspace = Path(workspace).resolve()
    directory = observer_dir(workspace)
    settings = config.profiler.profilelens
    python = analysis_python(settings)
    receipt: dict[str, Any] = {
        "enabled": True, "status": "unavailable", "launcher": launcher, "applied_through": applied_through,
        "evidence_root": str(directory / "evidence"), "run_id": run_id_of(workspace),
        "profilelens_python": python,
    }
    try:
        directory.mkdir(parents=True, exist_ok=True)
        setup = {
            "schema": SETUP_SCHEMA, "run_id": receipt["run_id"], "evidence_root": receipt["evidence_root"],
            "framework": config.framework, "ranks": tensor_parallel_size(config),
            "profiler_settings": "preserve",
            "caller": {"name": "Magpie", "workspace": str(workspace), "launcher": launcher},
        }
        setup_path, result_path = directory / "setup.json", directory / "setup-result.json"
        setup_path.write_text(json.dumps(setup, indent=1) + "\n")
        argv = [python, "-m", "profilelens.cli", "served", "prepare-trace", str(setup_path),
                "--result", str(result_path)]
        receipt.update(setup=str(setup_path), argv=argv)
        started = time.monotonic()
        try:
            done = subprocess.run(argv, capture_output=True, text=True, timeout=_PREPARE_TIMEOUT_SECONDS,
                                  env=subprocess_environment(settings), cwd=str(directory), check=False)
        except subprocess.TimeoutExpired:
            seconds = round(time.monotonic() - started, 1)
            receipt.update(timed_out=True, seconds=seconds, reason=(
                f"{_ended_by_the_bound(seconds)} (the receipt of the step: {OBSERVER_DIR}/{RECEIPT_NAME})"))
            return _write_receipt(workspace, receipt)
        receipt["returncode"] = done.returncode
        if done.returncode != 0 or not result_path.is_file():
            tail = " ".join(((done.stderr or "") + " " + (done.stdout or "")).split())[-600:]
            receipt["reason"] = (f"`profilelens served prepare-trace` failed with exit code {done.returncode}"
                                 + (f": {tail}" if tail else ""))
            return _write_receipt(workspace, receipt)
        result = json.loads(result_path.read_text())
        environment = result.get("environment") if isinstance(result, dict) else None
        if (not isinstance(result, dict) or result.get("schema") != SETUP_RESULT_SCHEMA
                or result.get("status") != "ready" or not isinstance(environment, dict)):
            receipt["reason"] = f"{result_path.name} is not a ready {SETUP_RESULT_SCHEMA} result"
            return _write_receipt(workspace, receipt)
        receipt.update(
            status="prepared", result=str(result_path), environment=environment,
            instrumentation=result.get("instrumentation"), shim=result.get("shim"),
            profilelens=result.get("profilelens"))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        receipt["reason"] = f"{type(exc).__name__}: {exc}"
    return _write_receipt(workspace, receipt)


def command_environment(config, workspace: Path, env: MutableMapping[str, str]) -> dict[str, Any]:
    """Apply hooks directly to the native workload environment after successful setup."""
    receipt = prepare(config, workspace, launcher="workload_command",
                      applied_through="the environment of the workload command itself")
    additions = receipt.get("environment")
    if receipt.get("status") != "prepared" or not isinstance(additions, dict):
        return receipt
    try:
        unset, values = _hook_settings(env, additions, server=False)
    except ValueError as exc:
        receipt.update(status="unavailable", reason=f"the observer environment was not composed: {exc}")
        return _write_receipt(workspace, receipt)
    for name in unset:
        env.pop(name, None)
    env.update(values)
    trace_defaults(config.framework, env)
    return receipt


def export_records(workspace: Path) -> list:
    """Keep invalid hook records visible so they cannot trigger filename fallback."""
    directory = observer_dir(workspace) / "evidence" / "exports"
    found = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            record = None
        found.append((path.name, record if isinstance(record, dict) and record.get("schema") == EXPORT_SCHEMA
                      else None))
    return found


def fixed_launch_environment(config, workspace: Path, benchmark_script: str,
                             inferencex_path: str | None, env: MutableMapping[str, str],
                             magpie_script: bool = True) -> dict[str, str]:
    """Prepare server-only hooks once per workspace and reuse the saved settings."""
    if not wanted(config):
        return {}
    receipt = read_receipt(workspace)
    asked = receipt is None
    if receipt is None:
        script = Path(benchmark_script)
        if not script.is_absolute() and inferencex_path:
            script = Path(inferencex_path) / script
        gap = launcher_gap(script, magpie_script)
        if gap:
            _unobserved(workspace, _write_receipt(workspace, {
                "enabled": True, "status": "unsupported_launcher", "launcher": str(script), "reason": gap}))
            return {}
        receipt = prepare(config, workspace, launcher=str(script),
                          applied_through="the server-only environment of the script's server launch "
                                          "(MAGPIE_SERVER_ENV_<NAME>, MAGPIE_SERVER_UNSET_<NAME>)")
    if receipt.get("status") != "prepared" or not isinstance(receipt.get("environment"), dict):
        if asked:
            _unobserved(workspace, receipt)
        return {}
    try:
        composed, cleared = _server_environment(env, receipt["environment"])
    except ValueError as exc:
        receipt.update(status="unavailable", reason=f"the observer environment was not composed: {exc}")
        _unobserved(workspace, _write_receipt(workspace, receipt))
        return {}
    if receipt.get("server_environment") != composed or receipt.get("cleared_server_settings", []) != cleared:
        receipt.update(server_environment=composed, cleared_server_settings=cleared)
        _write_receipt(workspace, receipt)
    return {**composed, HOST_RUN_VARIABLE: "1"}
