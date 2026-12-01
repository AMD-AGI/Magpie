###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.
###############################################################################
"""Derive a diagnostic launch without mutating the accepted AgentX candidate."""

from __future__ import annotations

import copy
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Any


def profile_settings(config) -> dict[str, Any] | None:
    profiler = getattr(getattr(config, "profiler", None), "torch_profiler", None)
    if profiler is None or not profiler.enabled:
        return None
    return {
        "num_steps": profiler.num_steps,
        "num_profiles": profiler.num_profiles,
        "interval_seconds": profiler.interval_seconds,
        "start_seconds": profiler.start_seconds,
        "detailed_annotations": profiler.detailed_annotations,
        "capture_timeout_seconds": profiler.capture_timeout_seconds,
        "flush_timeout_seconds": profiler.flush_timeout_seconds,
    }


def profile_plan(
    settings: dict[str, Any], client_env: dict[str, str]
) -> dict[str, Any]:
    """Bound capture starts by the replay window, without predicting step cost."""
    count = settings.get("num_profiles", 1)
    if type(count) is not int or count <= 0:
        raise ValueError("AgentX num_profiles must be a positive integer")
    interval = settings.get("interval_seconds", 200.0)
    start = settings.get("start_seconds", 0.0)
    raw_duration = (
        1200
        if client_env.get("AIPERF_EXPERIMENTAL_FAST") == "1"
        else client_env.get("DURATION", 3600)
    )
    try:
        duration = float(raw_duration)
        valid = (
            not isinstance(raw_duration, bool)
            and math.isfinite(duration)
            and duration > 0
            and type(interval) in (int, float)
            and math.isfinite(interval)
            and interval >= 0
            and type(start) in (int, float)
            and math.isfinite(start)
            and start >= 0
        )
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        raise ValueError(
            "AgentX profiling needs a positive finite replay duration and nonnegative finite interval/start_seconds"
        )
    if start >= duration:
        raise ValueError(
            "AgentX profiler start_seconds must be less than the measurement duration"
        )
    maximum = None
    if interval > 0:
        # A start at exactly the end of measurement is too late. Decimal
        # rational arithmetic avoids overflow and ceil errors near multiples.
        remaining = Fraction(str(duration)) - Fraction(str(start))
        ratio = remaining / Fraction(str(interval))
        maximum = -(-ratio.numerator // ratio.denominator)
    return {
        "requested_profiles": count,
        "max_profiles": maximum,
        "planned_profiles": min(count, maximum) if maximum is not None else count,
        "measurement_duration_seconds": duration,
        "start_seconds": float(start),
    }


def profile_server_spec(
    spec: dict[str, Any],
    settings: dict[str, Any],
    workspace: Path,
    capture_id: str,
    *,
    tracelens: dict[str, Any] | None = None,
    launch_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind framework instrumentation and its output directory into launch evidence.

    ``tracelens`` is TraceLens's launch result for this runtime. Its layer is
    merged as is; Magpie's output directory and capture window always win.
    """
    if not isinstance(capture_id, str) or not re.fullmatch(r"[0-9a-f]{32}", capture_id):
        raise ValueError("AgentX profiler requires a unique capture id")
    if type(settings.get("num_steps")) is not int or settings["num_steps"] <= 0:
        raise ValueError("AgentX profiler num_steps must be a positive integer")
    annotations = settings.get("detailed_annotations", False)
    if type(annotations) is not bool:
        raise ValueError("AgentX profiler detailed_annotations must be a boolean")
    if tracelens is not None:
        if not annotations:
            raise ValueError("Unexpected AgentX TraceLens launch layer")
        if __package__:
            from . import tracelens_layer
            from .agentx_launch import apply_launch_args
        else:
            import tracelens_layer
            from agentx_launch import apply_launch_args
        tracelens = tracelens_layer.validate_result(tracelens)
        layer = tracelens["layer"]
        effective_args = apply_launch_args(
            spec["argv"], launch_overrides or {"version": 1}, spec["framework"]
        )
    count = settings.get("num_profiles", 1)
    if type(count) is not int or count <= 0:
        raise ValueError("AgentX profiler num_profiles must be a positive integer")
    interval = settings.get("interval_seconds", 200.0)
    try:
        valid_interval = (
            type(interval) in (int, float) and math.isfinite(interval) and interval >= 0
        )
    except OverflowError:
        valid_interval = False
    if not valid_interval:
        raise ValueError(
            "AgentX profiler interval_seconds must be nonnegative and finite"
        )
    start = settings.get("start_seconds", 0.0)
    try:
        valid_start = (
            type(start) in (int, float) and math.isfinite(start) and start >= 0
        )
    except OverflowError:
        valid_start = False
    if not valid_start:
        raise ValueError("AgentX profiler start_seconds must be nonnegative and finite")
    for name in ("capture_timeout_seconds", "flush_timeout_seconds"):
        value = settings.get(name)
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"AgentX profiler {name} must be positive and finite")
    derived = copy.deepcopy(spec)
    directory = workspace.resolve() / "torch_trace" / capture_id
    output_directory = directory / "active" if count > 1 else directory
    instrumentation = {
        **settings,
        "capture_id": capture_id,
        "trace_dir": str(directory),
    }
    if tracelens is not None:
        instrumentation["tracelens"] = tracelens
    if any(
        arg.replace("_", "-").startswith("--profiler-config") for arg in derived["argv"]
    ):
        raise ValueError("AgentX profiler configuration must be owned by Magpie")
    if tracelens is not None:
        derived["argv"] += tracelens_layer.merge_args(effective_args, layer)
    if derived["framework"] == "vllm":
        options = {
            "profiler": "torch",
            "torch_profiler_dir": str(output_directory),
            "max_iterations": settings["num_steps"],
            "ignore_frontend": True,
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": False,
        }
        if tracelens is not None:
            extra, _clashes = tracelens_layer.profiler_config(
                layer, output_directory, owned=options
            )
            options.update(extra)
        derived["argv"] += [
            "--profiler-config",
            json.dumps(
                options,
                sort_keys=True,
                separators=(",", ":"),
            ),
        ]
    elif derived["framework"] == "sglang":
        derived.setdefault("env", {})["SGLANG_TORCH_PROFILER_DIR"] = str(
            output_directory
        )
    else:
        raise ValueError("AgentX torch profiling supports SGLang and vLLM")
    if tracelens is not None:
        env = derived.setdefault("env", {})
        for name, value in layer["env"].items():
            env.setdefault(name, value)
    derived["torch_profiler"] = instrumentation
    return derived
