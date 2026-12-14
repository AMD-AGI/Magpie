# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Replay the original workload with the ProfileLens counter prefix."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from . import workload_command
from .launch_facts import client_settings

logger = logging.getLogger(__name__)


def clear_launch_controls(env: dict[str, str]) -> None:
    """Prevent a child benchmark from reusing its parent's profiling window."""
    for name in ("PROFILELENS_OBSERVER_RUN_ID", "PROFILELENS_EXPORT_DIR",
                 "PROFILELENS_TRACE_OBSERVER", "PROFILELENS_AUDIT_DIR", "PROFILELENS_DTYPE_DIR",
                 "PROFILELENS_ARM_FILE", "PROFILELENS_PHASE2", "PROFILELENS_KINETO"):
        env.pop(name, None)


class Replay:
    """Prefix only the engine process, either in the server script or on the native command."""

    def __init__(self, argv: Sequence[str], env: Mapping[str, str], cwd: str | None = None):
        self.argv = tuple(argv)
        self.served = cwd is None
        self.cwd = cwd or os.getcwd()
        self.env = {key: value for key, value in env.items() if not key.startswith((
            "MAGPIE_COUNTER_", "MAGPIE_SERVER_ENV_PROFILELENS_", "MAGPIE_SERVER_UNSET_PROFILELENS_",
        ))}
        clear_launch_controls(self.env)

    def __call__(self, prefix: list[str], directory: Path, timeout: float) -> int:
        if not prefix or not prefix[0]:
            raise ValueError("Missing counter instrumentation")
        directory = directory.resolve()
        if self.served and any((directory / marker).exists() for marker in ("ready", "armed", "finish")):
            raise ValueError("The counter directory contains signals from an earlier workload")
        work = directory / "benchmark"
        work.mkdir(parents=True, exist_ok=False)
        env = self.env.copy()
        if self.served:
            trace = directory / "torch_trace"
            trace.mkdir(exist_ok=True)
            env.update(
                RESULT_DIR=str(work), SERVER_LOG=str(work / "server.log"),
                PROFILE="1", RUN_EVAL="false", EVAL_ONLY="false",
                MAGPIE_COUNTER_DIR=str(directory), MAGPIE_COUNTER_ARGC=str(len(prefix)),
                MAGPIE_OBSERVED_HOST_RUN="1", PROFILELENS_SHUTDOWN_SECONDS="360",
            )
            for framework in ("VLLM", "SGLANG", "ATOM"):
                env[f"{framework}_TORCH_PROFILER_DIR"] = str(trace)
            env.update({f"MAGPIE_COUNTER_ARG_{i}": arg for i, arg in enumerate(prefix)})
            argv = self.argv
        else:
            argv = [*prefix, *self.argv]

        try:
            done = workload_command.run(argv, env, self.cwd, timeout)
        finally:
            # The server runs in a separate session and needs an explicit shutdown signal.
            if self.served and not (directory / "finish").exists():
                (directory / "finish").touch()
        for stream in ("stdout", "stderr"):
            (work / f"benchmark_{stream}.log").write_text(done[stream], encoding="utf-8")

        if done["timed_out"]:
            return 124
        if done["returncode"]:
            return done["returncode"]
        if self.served and not all((directory / marker).is_file() for marker in ("ready", "armed")):
            raise ValueError("The benchmark launcher did not arm the counter window")
        if self.served and not env.get("MAGPIE_CLIENT_COMMAND"):
            try:
                self._check_client(work)
            except (ValueError, OSError, TypeError) as error:
                logger.warning("Counter pass client validation failed: %s", error)
                raise
        return 0

    def _check_client(self, work: Path) -> None:
        """Verify that the replay completed the original request load."""
        original = client_settings(Path(self.env["RESULT_DIR"]), self.env)
        repeated = client_settings(work, self.env)
        for key in original.keys() & repeated.keys():
            if original[key] != repeated[key]:
                raise ValueError(f"Counter pass changed the client's {key}")
        expected = original.get("requests", self.env.get("NUM_PROMPTS"))
        data = json.loads((work / "inferencex_result.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise TypeError("The counter pass did not return a client result object")
        completed = data.get("completed")
        if (type(completed) is not int or completed <= 0 or data.get("failed")
                or (expected is not None and completed != int(expected))):
            raise ValueError("The counter pass did not complete the original client load")
