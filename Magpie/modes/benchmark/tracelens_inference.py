###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
TraceLens inference-mode integration for benchmark mode.

This module ports the Magpie-facing preprocess/postprocess workflow into
Magpie so TraceLens public inference analysis can be driven directly by
``magpie benchmark``. TL_EXTENSION is passed through to TraceLens without
Magpie interpreting the extension value.
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ...utils.gpu import detect_gpu
from .config import BenchmarkConfig
from .inferencex import resolve_benchmark_serving, resolve_inferencex_root
from .tracelens import ensure_tracelens_installed
from . import tracelens_layer
from .tracelens_layer import CONTAINER_CHECKOUT, IMAGE_RECEIPT, IMAGE_TOOLS
from .tracelens_runtime import resolve_tracelens_checkout

logger = logging.getLogger(__name__)

BACKUP_SUFFIX = ".tracelens.bak"
CLI_SPLIT_TRACE = "TraceLens_split_trace"
CLI_INFERENCE_REPORT = "TraceLens_generate_perf_report_pytorch_inference"
SGLANG_GRAPH_CAPTURE_DIR = "graph_capture_profile"
TRACELENS_TOOL_TIMEOUT_SECONDS = 300
# A TraceLens layer never overrides these.
VLLM_PROFILER_CONFIG_OWNED = {
    "profiler",
    "torch_profiler_dir",
    "delay_iterations",
    "max_iterations",
    "ignore_frontend",
    "torch_profiler_dump_cuda_time_total",
}
VLLM_WINDOW_FLAGS = {
    "--profiler-config.max_iterations": "max_iterations",
    "--profiler-config.delay_iterations": "delay_iterations",
}
SGLANG_PROFILE_REQUEST_OWNED = {
    "start_step",
    "num_steps",
    "merge_profiles",
    "profile_by_stage",
    "output_dir",
    "activities",
    "profile_prefix",
}
SGLANG_REQUEST_FIELD_OF_ENV = (
    ("SGLANG_PROFILE_WITH_STACK", "with_stack"),
    ("SGLANG_PROFILE_RECORD_SHAPES", "record_shapes"),
)
_FALSE_TEXT = ("false", "0", "no", "off")
TRACELENS_PLATFORM_PROBE_SCRIPT = (
    "import sys; "
    "from TraceLens.Agent.Analysis.utils.arch_utils import list_platforms; "
    "candidate = sys.argv[1]; "
    "platforms = list_platforms(); "
    "print('available=' + ','.join(platforms)); "
    "raise SystemExit(0 if candidate in platforms else 3)"
)

TRACELENS_SIMPLE_SUMMARY_COLUMNS = [
    "source_category",
    "op_name",
    "param_signature",
    "operation_count",
    "num_kernels",
    "kernel_time_ms_sum",
    "time_pct",
    "kernel_time_us_mean",
    "gflops",
    "data_moved_mb",
    "arithmetic_intensity_flops_per_byte",
    "achieved_tflops_mean",
    "achieved_tbps_mean",
    "compute_spec",
    "roofline_bound",
    "pct_roofline_mean",
    "roofline_time_us",
    "has_perf_model",
    "params_json",
    "input_dims",
    "input_type",
]

TRACELENS_ARCH_SIMPLE_SUMMARY_COLUMNS = {
    "roofline_bound": "Roofline Bound",
    "pct_roofline_mean": "Pct Roofline_mean",
    "roofline_time_us": "Roofline Time (µs)_first",
}

TRACELENS_GENERIC_REPORT_CSVS = {
    "gpu_timeline.csv",
    "ops_summary.csv",
    "ops_summary_by_category.csv",
    "ops_unique_args.csv",
    "unified_perf_summary.csv",
}


@dataclass
class InferencePhasePick:
    """Selected single-iteration trace for one inference phase."""

    stage: str
    csv_kind: str
    output_label: str
    batch_size: float
    trace_path: Optional[Path]
    row_index: Optional[int] = None
    phase_avg_conc: Optional[float] = None
    num_gpu_events: Optional[int] = None
    gpu_duration: Optional[float] = None
    gpu_busy_duration: Optional[float] = None
    selection_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "csv_kind": self.csv_kind,
            "output_label": self.output_label,
            "batch_size": self.batch_size,
            "trace_path": str(self.trace_path) if self.trace_path else None,
            "row_index": self.row_index,
            "phase_avg_conc": self.phase_avg_conc,
            "num_gpu_events": self.num_gpu_events,
            "gpu_duration": self.gpu_duration,
            "gpu_busy_duration": self.gpu_busy_duration,
            "selection_reason": self.selection_reason,
        }


@dataclass
class _TraceCandidate:
    kind: str
    path: Path
    batch_size: float
    row_index: int
    phase_avg_conc: Optional[float]
    num_gpu_events: Optional[int]
    gpu_duration: Optional[float]
    gpu_busy_duration: Optional[float]


def resolve_tl_extension(envs: Dict[str, Any]) -> Optional[str]:
    """Merge host and benchmark TL_EXTENSION modules without duplicates."""
    values = [
        os.environ.get("TL_EXTENSION", "").strip(),
        str(envs.get("TL_EXTENSION", "") or "").strip(),
    ]
    modules: List[str] = []
    for value in values:
        for module in value.split(":"):
            if module and module not in modules:
                modules.append(module)
    return ":".join(modules) or None


def docker_image_env(image: str) -> Dict[str, str]:
    """The environment a container of ``image`` starts with."""
    proc = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Env}}", image],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return {}
    try:
        entries = json.loads(proc.stdout) or []
    except ValueError:
        return {}
    return dict(entry.split("=", 1) for entry in entries if "=" in entry)


def compute_steady_state_iters(
    osl: Any,
    conc: Any,
    random_range_ratio: Any = 1.0,
) -> Tuple[int, int]:
    """Compute TraceLens-friendly steady-state profiler iteration bounds."""
    osl_i = int(float(osl))
    conc_i = int(float(conc))
    ratio = float(random_range_ratio)
    if osl_i <= 0 or conc_i <= 0:
        raise ValueError(
            f"OSL and CONC must be positive, got OSL={osl}, CONC={conc}"
        )

    max_iters = min(1024, max(256, (osl_i * 16) // conc_i))
    delay_iters = int(osl_i * (ratio + 1.0) * 3 - max_iters / 2)
    return int(max_iters), max(0, delay_iters)


ROI_LABEL = "roi"


def roi_record(delay_iters: int | None, max_iters: int | None, *, configured: bool) -> dict[str, Any]:
    """Describe the profiling window using iteration bounds or client start and stop calls."""
    delay, steps = int(delay_iters or 0), int(max_iters or 0)
    bounded = delay > 0 or steps > 0
    return {
        "label": ROI_LABEL,
        "boundary": "iteration_bounds" if bounded else "profiler_start_stop",
        "delay_steps": delay,
        "steps": steps or None,
        "source": "configured" if bounded or configured else "measured_load_after_warmup",
    }


def fit_window_to_run(
    max_iters: int,
    delay_iters: int,
    osl: Any,
    conc: Any,
    num_prompts: Any,
    random_range_ratio: Any = 1.0,
) -> Tuple[int, int, Optional[str]]:
    """Move a profiler window that would start after the benchmark ends."""
    try:
        waves = -(-int(float(num_prompts)) // int(float(conc)))
        mean_output = float(osl) * (float(random_range_ratio) + 1.0) / 2.0
    except (TypeError, ValueError, ZeroDivisionError):
        return max_iters, delay_iters, None
    run_steps = int(waves * mean_output)
    if run_steps <= 0 or delay_iters < run_steps:
        return max_iters, delay_iters, None

    fitted_max = max(1, min(max_iters, run_steps // 2))
    fitted_delay = max(0, min(delay_iters, (run_steps - fitted_max) // 2))
    warning = (
        f"Steady-state profiler window (steps {delay_iters}..{delay_iters + max_iters}) "
        f"starts after this run of about {run_steps} decode steps "
        f"(NUM_PROMPTS={num_prompts}, CONC={conc}); "
        f"using steps {fitted_delay}..{fitted_delay + fitted_max}. "
        "Raise NUM_PROMPTS to profile steady state."
    )
    return fitted_max, fitted_delay, warning


def append_flag_value_args(
    envs: Dict[str, Any],
    key: str,
    pairs: Sequence[Tuple[str, Any]],
) -> None:
    """Append flag/value pairs to an EXTRA_*_ARGS env without duplicating flags."""
    current = str(envs.get(key, "") or "").strip()
    parts = current.split()
    appended: List[str] = []
    for flag, value in pairs:
        if flag in appended or any(
            part == flag or part.startswith(flag + "=") for part in parts
        ):
            continue
        appended.append(flag)
        if value not in (None, ""):
            appended.append(str(value))

    if not appended:
        return

    addition = " ".join(appended)
    envs[key] = f"{current} {addition}".strip() if current else addition


def profiler_flag_values(extra_args: Any) -> dict[str, str]:
    """Read --profiler-config flags in either --flag value or --flag=value form."""
    parts = str(extra_args or "").split()
    found: dict[str, str] = {}
    for index, part in enumerate(parts):
        name, separator, attached = part.partition("=")
        if name.startswith("--profiler-config."):
            if separator:
                found[name] = attached
            elif index + 1 < len(parts):
                found[name] = parts[index + 1]
    return found


def installed_tracelens(search_path: str | None = None) -> dict[str, Any]:
    """Read TraceLens package metadata using the reporter's interpreter."""
    from .launch_facts import _script_python

    cli = shutil.which(CLI_INFERENCE_REPORT, path=search_path)
    python = _script_python(cli) if cli else None
    if not python:
        return {"installed": False, "command": cli}
    code = (
        "import importlib.metadata as m, json\n"
        "d = m.distribution('TraceLens')\n"
        "u = json.loads(d.read_text('direct_url.json') or '{}')\n"
        "print(json.dumps({'version': d.version, 'vcs_info': u.get('vcs_info'), 'dir_info': u.get('dir_info'),"
        " 'archive_info': u.get('archive_info')}))"
    )
    try:
        found = json.loads(subprocess.run(
            [python, "-c", code], capture_output=True, text=True, timeout=120, check=False
        ).stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        found = {}
    vcs = found.get("vcs_info") or {}
    archive = ((found.get("archive_info") or {}).get("hashes") or {}).get("sha256")
    return {
        "installed": bool(found), "command": cli, "python": python, "version": found.get("version"),
        "commit": vcs.get("commit_id"), "requested_revision": vcs.get("requested_revision"),
        **({"local_directory": True} if found.get("dir_info") is not None else {}),
        **({"archive_sha256": archive} if archive else {}),
    }


def trace_arch_platform_from_runner(runner_type: Optional[str]) -> Optional[str]:
    """Map Magpie runner/GPU architecture naming to TraceLens platform names."""
    if runner_type:
        runner = runner_type.lower()
        if runner in {"gfx11", "gfx1100", "gfx12", "gfx1201"}:
            return None
        aliases = {
            "mi300": "MI300X",
            "mi300x": "MI300X",
            "mi325": "MI325X",
            "mi325x": "MI325X",
            "mi350": "MI350X",
            "mi350x": "MI350X",
            "mi355": "MI355X",
            "mi355x": "MI355X",
            "mi455": "MI455X",
            "mi455x": "MI455X",
            "r9700": "R9700",
        }
        return aliases.get(runner, runner_type.upper())

    try:
        _, arch = detect_gpu()
    except Exception as exc:
        logger.warning("Could not auto-detect GPU arch for TraceLens: %s", exc)
        return None

    arch_map = {
        "gfx942": "MI300X",
        "gfx950": "MI355X",
    }
    return arch_map.get(arch)


class TraceLensInferencePipeline:
    """Preprocess and postprocess TraceLens inference benchmark traces."""

    def __init__(self, benchmark_config: BenchmarkConfig):
        self.config = benchmark_config
        self.tl_config = benchmark_config.profiler.tracelens
        self.tl_extension = resolve_tl_extension(benchmark_config.envs)
        self._created_backups: List[Path] = []

    def _select_gpu_arch_platform(
        self,
        runner_type: Optional[str],
        probe: Callable[[str], subprocess.CompletedProcess[str]],
        runtime_label: str,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Use an inferred platform only when the selected TraceLens supports it."""
        target_gpu_type = self.config.envs.get("TARGET_GPU_TYPE") or os.environ.get("TARGET_GPU_TYPE")
        candidate = trace_arch_platform_from_runner(target_gpu_type or runner_type)
        if self.tl_config.gpu_arch_config:
            return candidate, None, None

        if not candidate:
            return (
                None,
                None,
                (
                    "Could not infer a TraceLens GPU architecture platform; "
                    "running without architecture-specific roofline data"
                ),
            )

        try:
            proc = probe(candidate)
        except Exception as exc:
            return (
                candidate,
                None,
                (
                    f"Could not verify auto-detected TraceLens platform {candidate} "
                    f"in {runtime_label}: {exc}. Running without "
                    "--gpu_arch_platform."
                ),
            )

        if proc.returncode == 0:
            logger.info(
                "Auto-detected TraceLens GPU platform %s is supported in %s",
                candidate,
                runtime_label,
            )
            return candidate, candidate, None

        detail = (proc.stderr or proc.stdout or "").strip()
        if len(detail) > 500:
            detail = detail[-500:]
        suffix = f" ({detail})" if detail else ""
        return (
            candidate,
            None,
            (
                f"Auto-detected TraceLens platform {candidate} is not supported "
                f"in {runtime_label}{suffix}; running without "
                "--gpu_arch_platform. Set tracelens.gpu_arch_config for an "
                "explicit architecture JSON."
            ),
        )

    def _probe_local_gpu_arch_platform(
        self,
        candidate: str,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                TRACELENS_PLATFORM_PROBE_SCRIPT,
                candidate,
            ],
            capture_output=True,
            text=True,
            timeout=min(self.tl_config.cli_timeout_seconds, 60),
            env=self._subprocess_env(),
        )

    def _probe_container_gpu_arch_platform(
        self,
        docker_image: str,
        workspace: Path,
        candidate: str,
    ) -> subprocess.CompletedProcess[str]:
        return self._run_container_command(
            docker_image,
            workspace,
            [
                "python3",
                "-c",
                TRACELENS_PLATFORM_PROBE_SCRIPT,
                candidate,
            ],
            timeout_seconds=min(self.tl_config.cli_timeout_seconds, 60),
        )

    def prepare(
        self,
        workspace: Path,
        runtime: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Patch config/envs and mutable InferenceX files before benchmark."""
        result: Dict[str, Any] = {
            "enabled": True,
            "analysis_mode": self.tl_config.analysis_mode,
            "tl_extension": self.tl_extension,
            "patched_files": [],
            "env_updates": {},
            "warnings": [],
        }

        envs = self.config.envs
        self.config.profiler.torch_profiler.enabled = True
        if self.tl_extension:
            envs["TL_EXTENSION"] = self.tl_extension

        configured_window = self.config.framework == "vllm" and bool(
            VLLM_WINDOW_FLAGS.keys() & profiler_flag_values(envs.get("EXTRA_VLLM_ARGS")).keys()
        )
        max_iters: int | None = None
        delay_iters: int | None = None
        if self.config.profiler.profilelens.enabled:
            # ProfileLens uses the full client window unless the caller supplies bounds.
            if not configured_window:
                logger.info("Profiling the measured load between the client's start and stop calls")
        else:
            max_iters, delay_iters = compute_steady_state_iters(
                envs.get("OSL", 512),
                envs.get("CONC", 32),
                envs.get("RANDOM_RANGE_RATIO", 1.0),
            )
        # Preserve the usual prompt count even when PROFILE=1 shortens the run.
        if "NUM_PROMPTS" not in envs:
            envs["NUM_PROMPTS"] = str(int(float(envs.get("CONC", 32))) * 10)
        if max_iters is not None and self.config.framework in ("vllm", "sglang"):
            max_iters, delay_iters, window_warning = fit_window_to_run(
                max_iters,
                delay_iters,
                envs.get("OSL", 512),
                envs.get("CONC", 32),
                envs["NUM_PROMPTS"],
                envs.get("RANDOM_RANGE_RATIO", 1.0),
            )
            if window_warning:
                logger.warning(window_warning)
                result["warnings"].append(window_warning)
        result["max_iterations"] = max_iters
        result["delay_iterations"] = delay_iters

        before = dict(envs)
        try:
            tracelens, server_base_env = self._tracelens_capabilities(
                workspace, runtime
            )
            result["tracelens"] = tracelens
            layer = tracelens["layer"]
            result["server_env"] = self._apply_layer(
                envs, layer, result, server_base_env
            )

            # ATOM ships its own runner and does not source InferenceX benchmark_lib.sh.
            if self.config.framework != "atom" and not self.config.client_command:
                self._patch_benchmark_lib(result)

            if self.config.framework == "vllm":
                # Zero bounds let the client start and stop profiling.
                self._prepare_vllm_env(
                    envs, max_iters or 0, delay_iters or 0, layer, result, workspace
                )
                # Caller-supplied bounds take precedence over appended defaults.
                effective = profiler_flag_values(envs.get("EXTRA_VLLM_ARGS"))
                result["server_profiler_flags"] = effective
                for flag, key in VLLM_WINDOW_FLAGS.items():
                    try:
                        result[key] = int(effective[flag])
                    except (KeyError, TypeError, ValueError):
                        pass
            elif self.config.framework == "sglang":
                profile_request = tracelens_layer.profile_request(layer, SGLANG_PROFILE_REQUEST_OWNED)
                for name, field in SGLANG_REQUEST_FIELD_OF_ENV:
                    # Preserve explicit capture opt-outs in the SGLang request.
                    if field in profile_request and str(envs.get(name, "")).strip().lower() in _FALSE_TEXT:
                        profile_request[field] = False
                body = {
                    **profile_request,
                    # Omit step limits when the client controls the window.
                    **({} if max_iters is None else {"start_step": delay_iters, "num_steps": max_iters}),
                    "merge_profiles": False, "profile_by_stage": False,
                }
                if self.config.client_command:
                    # Magpie sends this request on behalf of the custom client.
                    envs["MAGPIE_START_WINDOW_BODY"] = json.dumps(body)
                else:
                    self._patch_sglang_benchmark_serving(max_iters, delay_iters, result, profile_request)
                result["start_profile_body"] = body
            if getattr(self, "_tracelens_tool", None):
                result["tracelens_tool"] = self._tracelens_tool
        except Exception:
            self.restore()
            raise

        result["roi"] = roi_record(
            result.get("delay_iterations"), result.get("max_iterations"), configured=configured_window
        )
        result["roi_placed_by"] = (
            "configuration" if configured_window
            else "tracelens_steady_state" if max_iters is not None
            else "client_profile_calls"
        )

        result["env_updates"] = {
            key: envs.get(key)
            for key in sorted(envs)
            if key == "NUM_PROMPTS" or before.get(key) != envs.get(key)
        }
        return result

    def _tracelens_capabilities(
        self, workspace: Path, runtime: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """Select TraceLens capabilities and return the server's inherited env."""
        framework = self.config.framework
        run_mode = self.config.run_mode
        patches = self.tl_config.patches(run_mode)
        requested = self.tl_config.requested_capabilities(run_mode)
        add_stock = self.tl_config.adds_stock_capabilities(run_mode)
        if self.tl_config.stock_only(run_mode):
            return self._stock_capabilities(workspace)
        if (not requested and not add_stock) or not self.tl_config.enabled:
            summary = (
                "TraceLens left the framework as installed: auto_patch_runtime is "
                "off and capabilities is empty"
            )
            logger.info(summary)
            nothing = {"ready": True, "summary": summary, "layer": {}}
            return tracelens_layer.validate_result(nothing), {}
        tool = (runtime or {}).get("tracelens_tool")
        if not tool:
            tool = str(
                resolve_tracelens_checkout(
                    self.tl_config.tracelens_repo_path, self.tl_config.tracelens_ref
                ).tool
            )
        self._tracelens_tool = str(tool)
        state = workspace / "tracelens"
        state.mkdir(parents=True, exist_ok=True)

        tool_env = None
        if self.config.is_local:
            server_base_env, tool_env, python = self._local_tool_env()
            tool_env["PYTHONPATH"] = tracelens_layer.tool_pythonpath(
                tool, tool_env.get("PYTHONPATH")
            )
            if patches:
                args = tracelens_layer.apply_command(
                    framework,
                    "copy",
                    str(state / "receipt.json"),
                    str(state / "site"),
                )
            else:
                args = tracelens_layer.detect_command(framework)
            command = [python, *args]
        else:
            image = str(self.config.docker_image)
            command = ["docker", "run", "--rm", "--network", "none", "--entrypoint"]
            if patches:
                command += ["cat", image, IMAGE_RECEIPT]
            else:
                checkout = Path(tool).resolve().parent
                command += [
                    "python3",
                    "-v",
                    f"{checkout}:{CONTAINER_CHECKOUT}:ro",
                    "-w",
                    CONTAINER_CHECKOUT,
                    image,
                    *tracelens_layer.detect_command(framework, IMAGE_TOOLS),
                ]
            server_base_env = docker_image_env(image)

        out = tracelens_layer.run_tool(
            command, timeout=TRACELENS_TOOL_TIMEOUT_SECONDS, env=tool_env
        )
        (state / "patch.json").write_text(json.dumps(out, indent=2) + "\n")
        if add_stock:
            requested = tracelens_layer.stock(out, requested)
        return self._select(out, requested), server_base_env

    def _local_tool_env(self) -> Tuple[Dict[str, str], Dict[str, str], str]:
        """The server's inherited env, the env it runs with, and its ``python3``."""
        server_base_env = dict(os.environ)
        tool_env = {
            **server_base_env,
            **{
                name: str(value)
                for name, value in self.config.get_env_vars().items()
                if value is not None
            },
        }
        python = shutil.which("python3", path=tool_env.get("PATH")) or sys.executable
        return server_base_env, tool_env, python

    def _stock_capabilities(
        self, workspace: Path
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """Turn on the installed framework's own profiling options, without TraceLens."""
        framework = self.config.framework
        if not tracelens_layer.stock_capabilities(framework):
            summary = f"Magpie knows no stock profiling options for {framework}"
            logger.info(summary)
            nothing = {"ready": True, "summary": summary, "layer": {}}
            return tracelens_layer.validate_result(nothing), {}
        server_base_env, tool_env, python = self._local_tool_env()
        out = tracelens_layer.run_tool(
            [python, *tracelens_layer.stock_command(framework)],
            timeout=TRACELENS_TOOL_TIMEOUT_SECONDS,
            env=tool_env,
            label=f"{python} <Magpie stock profiling check> {framework}",
        )
        state = workspace / "tracelens"
        state.mkdir(parents=True, exist_ok=True)
        (state / "stock.json").write_text(json.dumps(out, indent=2) + "\n")
        return (
            self._select(out, tracelens_layer.stock_capabilities(framework)),
            server_base_env,
        )

    def _select(self, out: Dict[str, Any], requested: List[str]) -> Dict[str, Any]:
        tracelens = tracelens_layer.select(out, requested)
        logger.info("TraceLens: %s", tracelens["summary"])
        logger.info(
            "TraceLens capabilities enabled: %s", ", ".join(tracelens["enabled"])
        )
        for item in tracelens["degraded"]:
            logger.warning("TraceLens capability unavailable: %s", item)
        if self.tl_config.require_ready and self.tl_config.enabled:
            tracelens_layer.require_ready(tracelens, "TraceLens inference analysis")
        return tracelens

    def _apply_layer(
        self,
        envs: Dict[str, Any],
        layer: Dict[str, Any],
        result: Dict[str, Any],
        server_base_env: Dict[str, str],
    ) -> Dict[str, str]:
        """Add the layer's server flags; return the environment only the server gets."""
        extra_key = f"EXTRA_{self.config.framework.upper()}_ARGS"
        server_args = shlex.split(str(envs.get(extra_key, "") or ""))
        flags = tracelens_layer.merge_args(server_args, layer)
        append_flag_value_args(envs, extra_key, [(flag, None) for flag in flags])
        server_env = dict(envs)
        for name in tracelens_layer.merge_env(server_env, layer):
            warning = f"Keeping the configured {name}; TraceLens asked for {layer['env'][name]!r}"
            logger.warning(warning)
            result["warnings"].append(warning)
        tracelens_layer.prepend_env(server_env, layer, server_base_env)
        return {
            name: str(value)
            for name, value in server_env.items()
            if name not in envs or str(envs[name]) != str(value)
        }

    def analyze(
        self,
        torch_trace_dir: Path,
        output_dir: Path,
        runner_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Split inference traces and run TraceLens perf reports per stage."""
        results: Dict[str, Any] = {
            "enabled": True,
            "analysis_mode": "inference",
            "analysis_stages": self.tl_config.analysis_stages,
            "tl_extension": self.tl_extension,
            "trace_dir": str(torch_trace_dir),
            "output_files": [],
            "stage_results": {},
            "errors": [],
            "warnings": [],
        }

        if not ensure_tracelens_installed():
            results["errors"].append("TraceLens is not installed")
            return results

        missing_cli = [
            name
            for name in (CLI_SPLIT_TRACE, CLI_INFERENCE_REPORT)
            if shutil.which(name) is None
        ]
        if missing_cli:
            results["errors"].append(
                "Required TraceLens CLI command(s) not found on PATH: "
                + ", ".join(missing_cli)
                + ". Upgrade to the latest TraceLens release."
            )
            return results

        split_dir = torch_trace_dir / "trace_split"
        output_csvs_dir = output_dir / "tracelens"
        (
            gpu_arch_platform_candidate,
            gpu_arch_platform,
            platform_warning,
        ) = self._select_gpu_arch_platform(
            runner_type,
            self._probe_local_gpu_arch_platform,
            "the local TraceLens installation",
        )
        if platform_warning:
            logger.warning(platform_warning)
            results["warnings"].append(platform_warning)

        results["split_dir"] = str(split_dir)
        results["output_dir"] = str(output_csvs_dir)
        results["gpu_arch_platform_candidate"] = gpu_arch_platform_candidate
        results["gpu_arch_platform"] = gpu_arch_platform

        rank0_trace = self._locate_rank0_trace(torch_trace_dir)
        if rank0_trace is None:
            results["errors"].append(
                f"Could not locate rank-0 trace for framework={self.config.framework} "
                f"in {torch_trace_dir}"
            )
            return results
        results["rank0_trace"] = str(rank0_trace)
        capture_folder = self._capture_folder(torch_trace_dir, rank0_trace)
        results["capture_folder"] = str(capture_folder)

        split_error = self._run_splitter(rank0_trace, split_dir)
        if split_error:
            results["errors"].append(split_error)
            return results

        validation_warnings = self._validate_trace_layout(capture_folder, split_dir)
        results["warnings"].extend(validation_warnings)

        execution_csv = split_dir / "execution_details.csv"
        if not execution_csv.exists():
            if self.config.framework == "sglang":
                fallback_warning = (
                    "TraceLens splitter did not produce execution_details.csv; "
                    "trying SGLang step marker fallback"
                )
                logger.warning(fallback_warning)
                results["warnings"].append(fallback_warning)
                results["warnings"].extend(
                    self._split_sglang_step_markers(rank0_trace, split_dir)
                )

        execution_csv = split_dir / "execution_details.csv"
        if not execution_csv.exists():
            results["errors"].append(f"Missing TraceLens split CSV: {execution_csv}")
            return results

        picks = self._pick_largest_batch_traces(execution_csv)
        results["phase_picks"] = {
            stage: pick.to_dict()
            for stage, pick in picks.items()
        }

        for stage in self.tl_config.analysis_stages:
            pick = picks.get(stage)
            if pick is None or pick.trace_path is None:
                warning = f"{stage}: no candidate trace found; skipping perf report"
                logger.warning(warning)
                results["warnings"].append(warning)
                continue

            stage_result = self._run_perf_report(
                stage=stage,
                trace_path=pick.trace_path,
                capture_folder=capture_folder,
                output_root=output_csvs_dir,
                output_label=pick.output_label,
                gpu_arch_platform=gpu_arch_platform,
            )
            stage_result["phase_pick"] = pick.to_dict()
            results["stage_results"][stage] = stage_result
            results["output_files"].extend(stage_result.get("files", []))
            if stage_result.get("error"):
                results["errors"].append(stage_result["error"])

        return results

    def whole_roi_targets(
        self,
        traces: Mapping[int, Path],
        *,
        out_dir: Path,
        top_k: int,
        roi: Mapping[str, Any],
        missing_ranks: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Rank kernels across all ranks independently of the rank-zero phase reports."""
        from . import tracelens_roi

        path = out_dir / "targets.json"
        try:
            path.unlink(missing_ok=True)
            if not traces:
                raise ValueError("no rank has an original export")
            installed = installed_tracelens()
            if not installed.get("command"):
                raise ValueError(f"{CLI_INFERENCE_REPORT} is not on PATH")
            if not installed.get("python"):
                raise ValueError(f"Cannot identify the interpreter of {installed['command']}")

            root = out_dir / "tracelens_roi"
            root.mkdir(parents=True, exist_ok=True)
            env = self._subprocess_env()

            def analyze_rank(rank: int) -> tracelens_roi.Rank:
                return tracelens_roi.analyze_rank(
                    rank, traces[rank], root, installed["python"], env,
                    self.tl_config.cli_timeout_seconds,
                )

            # Each worker holds a full trace tree in memory.
            with ThreadPoolExecutor(max_workers=min(4, len(traces))) as pool:
                ranks = list(pool.map(analyze_rank, sorted(traces)))
            targets = tracelens_roi.build_targets(
                ranks, missing_ranks, top_k, roi, installed, out_dir
            )
            path.write_text(json.dumps(targets, indent=1) + "\n", encoding="utf-8")
        except (OSError, ValueError) as exc:
            logger.warning("TraceLens whole-ROI analysis failed: %s", exc)
            return {"status": "failed", "reason": str(exc)}
        return {"status": "ok", "path": path, "targets": targets}

    def analyze_in_container(
        self,
        torch_trace_dir: Path,
        output_dir: Path,
        runner_type: Optional[str],
        docker_image: str,
        workspace: Path,
    ) -> Dict[str, Any]:
        """Run TraceLens inference postprocess inside a TraceLens-ready image.

        Docker benchmark traces are produced inside the runtime container, so
        the matching TraceLens CLI should be resolved from that same runtime
        image instead of the host environment. This method starts short-lived,
        CPU-only containers after the benchmark container has exited and writes
        all outputs back to the mounted benchmark workspace.
        """
        results = self._base_analysis_result(torch_trace_dir)
        results["postprocess_runtime"] = {
            "mode": "docker",
            "image": docker_image,
            "workspace_mount": "/workspace",
        }

        if not docker_image:
            results["errors"].append("TraceLens Docker image is not configured")
            return results

        workspace = workspace.resolve()
        torch_trace_dir = torch_trace_dir.resolve()
        output_dir = output_dir.resolve()

        split_dir = torch_trace_dir / "trace_split"
        output_csvs_dir = output_dir / "tracelens"
        (
            gpu_arch_platform_candidate,
            gpu_arch_platform,
            platform_warning,
        ) = self._select_gpu_arch_platform(
            runner_type,
            lambda candidate: self._probe_container_gpu_arch_platform(
                docker_image,
                workspace,
                candidate,
            ),
            f"TraceLens image {docker_image}",
        )
        if platform_warning:
            logger.warning(platform_warning)
            results["warnings"].append(platform_warning)

        results["split_dir"] = str(split_dir)
        results["output_dir"] = str(output_csvs_dir)
        results["gpu_arch_platform_candidate"] = gpu_arch_platform_candidate
        results["gpu_arch_platform"] = gpu_arch_platform

        rank0_trace = self._locate_rank0_trace(torch_trace_dir)
        if rank0_trace is None:
            results["errors"].append(
                f"Could not locate rank-0 trace for framework={self.config.framework} "
                f"in {torch_trace_dir}"
            )
            return results
        results["rank0_trace"] = str(rank0_trace)
        capture_folder = self._capture_folder(torch_trace_dir, rank0_trace)
        results["capture_folder"] = str(capture_folder)

        split_error = self._run_splitter_in_container(
            docker_image=docker_image,
            workspace=workspace,
            rank0_trace=rank0_trace.resolve(),
            split_dir=split_dir,
        )
        if split_error:
            results["errors"].append(split_error)
            return results

        self._rewrite_container_split_paths(
            split_dir / "execution_details.csv",
            workspace,
        )

        validation_warnings = self._validate_trace_layout(capture_folder, split_dir)
        results["warnings"].extend(validation_warnings)

        execution_csv = split_dir / "execution_details.csv"
        if not execution_csv.exists():
            if self.config.framework == "sglang":
                fallback_warning = (
                    "TraceLens splitter did not produce execution_details.csv; "
                    "trying SGLang step marker fallback"
                )
                logger.warning(fallback_warning)
                results["warnings"].append(fallback_warning)
                results["warnings"].extend(
                    self._split_sglang_step_markers(rank0_trace, split_dir)
                )

        execution_csv = split_dir / "execution_details.csv"
        if not execution_csv.exists():
            results["errors"].append(f"Missing TraceLens split CSV: {execution_csv}")
            return results

        picks = self._pick_largest_batch_traces(execution_csv)
        results["phase_picks"] = {
            stage: pick.to_dict()
            for stage, pick in picks.items()
        }

        for stage in self.tl_config.analysis_stages:
            pick = picks.get(stage)
            if pick is None or pick.trace_path is None:
                warning = f"{stage}: no candidate trace found; skipping perf report"
                logger.warning(warning)
                results["warnings"].append(warning)
                continue

            stage_result = self._run_perf_report_in_container(
                docker_image=docker_image,
                workspace=workspace,
                stage=stage,
                trace_path=pick.trace_path.resolve(),
                capture_folder=capture_folder,
                output_root=output_csvs_dir,
                output_label=pick.output_label,
                gpu_arch_platform=gpu_arch_platform,
            )
            stage_result["phase_pick"] = pick.to_dict()
            results["stage_results"][stage] = stage_result
            results["output_files"].extend(stage_result.get("files", []))
            if stage_result.get("error"):
                results["errors"].append(stage_result["error"])

        return results

    def _patch_purpose(self, what: str) -> str:
        return f"TraceLens {what}" if is_tracelens_inference_enabled(self.config) else "profiler window"

    def restore(self) -> Dict[str, Any]:
        """Restore files backed up during prepare()."""
        result = {"restored_files": [], "warnings": []}
        if not self.tl_config.restore_patches:
            result["warnings"].append("restore_patches=false; leaving patched files in place")
            return result

        # Preparation failure and benchmark cleanup can both trigger restore.
        while self._created_backups:
            path = self._created_backups[-1]
            backup = Path(str(path) + BACKUP_SUFFIX)
            if not backup.exists():
                result["warnings"].append(f"backup missing for restore: {backup}")
                self._created_backups.pop()
                continue
            shutil.move(str(backup), str(path))
            self._created_backups.pop()
            result["restored_files"].append(str(path))
            logger.info("Restored %s patch: %s", self._patch_purpose("preprocess"), path)
        return result

    def _prepare_vllm_env(
        self,
        envs: Dict[str, Any],
        max_iters: int,
        delay_iters: int,
        layer: Dict[str, Any],
        result: Dict[str, Any],
        workspace: Path,
    ) -> None:
        trace_dir = (
            workspace / "torch_trace" if self.config.is_local else Path("/workspace/torch_trace")
        )
        options, clashes = tracelens_layer.profiler_config(
            layer, trace_dir, VLLM_PROFILER_CONFIG_OWNED
        )
        for name in clashes:
            warning = f"Ignoring TraceLens profiler-config {name}: Magpie owns it"
            logger.warning(warning)
            result["warnings"].append(warning)
        append_flag_value_args(
            envs,
            "EXTRA_VLLM_ARGS",
            [
                *((f"--profiler-config.{name}", value) for name, value in options.items()),
                ("--profiler-config.delay_iterations", delay_iters),
                ("--profiler-config.max_iterations", max_iters),
                ("--profiler-config.ignore_frontend", "True"),
                # Magpie does not read vLLM's per-kernel totals table.
                ("--profiler-config.torch_profiler_dump_cuda_time_total", "False"),
            ],
        )
        envs.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "1200")

    def _patch_benchmark_lib(self, result: Dict[str, Any]) -> None:
        path = (
            Path(resolve_inferencex_root(self.config.inferencex_path))
            / "benchmarks"
            / "benchmark_lib.sh"
        )

        if not path.is_file():
            return  # Modern clients preserve NUM_PROMPTS without a shell patch.
        old = 'num_prompts="$max_concurrency"'
        new = 'num_prompts="$num_prompts"'
        self._recover_interrupted_patch(path, result, re.escape(old), re.escape(new))
        text = path.read_text(encoding="utf-8")
        if new in text:
            return
        if text.count(old) != 1:
            raise RuntimeError(
                f"Unsupported TraceLens benchmark_lib.sh profile anchor: {path}"
            )

        self._backup_file(path)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
        result["patched_files"].append(str(path))
        logger.info("Patched benchmark_lib.sh for %s", self._patch_purpose("inference profiling"))

    def _patch_sglang_benchmark_serving(
        self,
        max_iters: int | None,
        delay_iters: int | None,
        result: Dict[str, Any],
        profile_request: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Put TraceLens's request fields and Magpie's window into /start_profile."""
        path = resolve_benchmark_serving(self.config.inferencex_path)
        # Legacy clients keep this dict on one line; packaged infx clients use
        # multiple lines. Match the known request fields, not source formatting.
        common_anchor = (
            r'"num_steps"\s*:\s*1,\s*"merge_profiles"\s*:\s*True,'
            r'\s*"profile_by_stage"\s*:\s*True'
        )
        bounds = '"start_step": %s, "num_steps": %s, '
        unmerged = '"merge_profiles": False, "profile_by_stage": False'
        fields = "".join(
            f"{json.dumps(name)}: {value!r}, "
            for name, value in sorted((profile_request or {}).items())
        )
        steady_repl = fields + ("" if max_iters is None else bounds % (delay_iters, max_iters)) + unmerged
        earlier = (
            r'(?:"\w+": [^,{}]+, )*(?:' + re.escape(bounds) % (r"\d+", r"\d+") + ")?" + re.escape(unmerged)
        )
        self._recover_interrupted_patch(path, result, common_anchor, earlier)
        text = path.read_text(encoding="utf-8")
        if steady_repl in text:
            return
        if len(re.findall(common_anchor, text)) != 1:
            raise RuntimeError(
                f"Unsupported SGLang TraceLens profile request anchor: {path}"
            )
        self._backup_file(path)
        text = re.sub(common_anchor, lambda _match: steady_repl, text, count=1)
        path.write_text(text, encoding="utf-8")
        result["patched_files"].append(str(path))
        logger.info("Patched SGLang benchmark_serving.py for %s", self._patch_purpose("inference profiling"))

    def _recover_interrupted_patch(
        self, path: Path, result: Dict[str, Any], anchor: str, patched: str
    ) -> None:
        """Restore a file that an earlier run left patched beside its backup."""
        backup = Path(str(path) + BACKUP_SUFFIX)
        if path in self._created_backups or not backup.exists():
            return
        current = path.read_text(encoding="utf-8")
        original = backup.read_text(encoding="utf-8")
        if current == original:
            backup.unlink()
            return
        matches = list(re.finditer(anchor, original))
        if len(matches) == 1 and re.fullmatch(
            re.escape(original[: matches[0].start()])
            + patched
            + re.escape(original[matches[0].end() :]),
            current,
        ):
            shutil.move(str(backup), str(path))
            warning = f"Restored {path} from {backup.name} left by an earlier run"
        else:
            warning = (
                f"Left {path} unchanged: leftover {backup.name} does not match it"
            )
        logger.warning(warning)
        result.setdefault("warnings", []).append(warning)

    def _backup_file(self, path: Path) -> None:
        if path in self._created_backups:
            return
        backup = Path(str(path) + BACKUP_SUFFIX)
        if backup.exists():
            raise RuntimeError(
                f"Cannot patch {path}: remove {backup.name}, which does not match it"
            )
        shutil.copy2(path, backup)
        self._created_backups.append(path)

    def _locate_rank0_trace(self, torch_trace_dir: Path) -> Optional[Path]:
        if self.config.framework == "atom":
            # ATOM keys the rank by directory, not by trace filename: rank_<tp>
            # for TP-only runs, dp<n>_tp<n> once data parallel is on, either form
            # prefixed with pp<n>_ under pipeline parallel.
            patterns = [
                f"{rank_dir}/*{suffix}"
                for rank_dir in ("rank_0", "dp0_tp0", "pp0_rank_0", "pp0_dp0_tp0")
                for suffix in (".pt.trace.json.gz", ".json.gz")
            ]
            patterns.append("*.pt.trace.json.gz")
        elif self.config.framework == "vllm":
            patterns = [
                "*-rank_0.*trace.json.gz",
                "*rank0*.pt.trace.json.gz",
                "*rank-0*.trace.json.gz",
                "*.trace.json.gz",
                "*.json.gz",
            ]
        else:
            patterns = [
                "merged-*.trace.json.gz",
                "*TP-0*.trace.json.gz",
                "*-TP-0-DECODE.trace.json.gz",
                "*-TP-0-EXTEND.trace.json.gz",
                "*.trace.json.gz",
                "*.json.gz",
            ]

        for pattern in patterns:
            matches = sorted(torch_trace_dir.glob(pattern))
            if matches:
                return matches[0]
        return None

    def _run_splitter(self, rank0_trace: Path, split_dir: Path) -> Optional[str]:
        envs = self.config.envs
        split_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            CLI_SPLIT_TRACE,
            str(rank0_trace),
            "-o",
            str(split_dir),
            "--find-steady-state",
            "--store-single-iteration",
            "--num-steps",
            str(self.tl_config.num_steps),
            "--CONC",
            str(envs.get("CONC", 32)),
            "--OSL",
            str(envs.get("OSL", 512)),
            "--R",
            str(envs.get("RANDOM_RANGE_RATIO", 1.0)),
        ]
        logger.info("Running TraceLens inference splitter: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.tl_config.cli_timeout_seconds,
            env=self._subprocess_env(),
        )
        if proc.returncode != 0:
            return f"TraceLens inference split failed: {proc.stderr or proc.stdout}"
        return None

    def _run_splitter_in_container(
        self,
        docker_image: str,
        workspace: Path,
        rank0_trace: Path,
        split_dir: Path,
    ) -> Optional[str]:
        envs = self.config.envs
        split_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            CLI_SPLIT_TRACE,
            self._container_path(rank0_trace, workspace),
            "-o",
            self._container_path(split_dir, workspace),
            "--find-steady-state",
            "--store-single-iteration",
            "--num-steps",
            str(self.tl_config.num_steps),
            "--CONC",
            str(envs.get("CONC", 32)),
            "--OSL",
            str(envs.get("OSL", 512)),
            "--R",
            str(envs.get("RANDOM_RANGE_RATIO", 1.0)),
        ]
        logger.info(
            "Running TraceLens inference splitter in container %s: %s",
            docker_image,
            " ".join(cmd),
        )
        proc = self._run_container_command(docker_image, workspace, cmd)
        if proc.returncode != 0:
            return (
                "TraceLens inference split failed in container "
                f"{docker_image}: {proc.stderr or proc.stdout}"
            )
        return None

    @staticmethod
    def _capture_folder(torch_trace_dir: Path, rank0_trace: Path) -> Path:
        """Capture traces sit beside the rank-0 trace; ATOM nests them under rank_<N>/."""
        nested = rank0_trace.parent / "capture_traces"
        flat = torch_trace_dir / "capture_traces"
        if nested != flat and nested.is_dir():
            return nested
        if not (flat.is_dir() and any(flat.iterdir())):
            source = torch_trace_dir / SGLANG_GRAPH_CAPTURE_DIR
            for trace in sorted(source.glob("*_rank0.json.gz")):
                flat.mkdir(exist_ok=True)
                link = flat / trace.name
                try:
                    link.symlink_to(os.path.relpath(trace, flat))
                except OSError:
                    shutil.copy2(trace, link)
        return flat

    def _validate_trace_layout(self, capture_dir: Path, split_dir: Path) -> List[str]:
        warnings: List[str] = []
        if not capture_dir.is_dir() or not any(capture_dir.iterdir()):
            warnings.append(f"capture_traces directory is missing or empty: {capture_dir}")
        if not (split_dir / "execution_details.csv").exists():
            warnings.append(f"execution_details.csv missing under split dir: {split_dir}")
        return warnings

    def _split_sglang_step_markers(
        self,
        rank0_trace: Path,
        split_dir: Path,
    ) -> List[str]:
        """Fallback split for SGLang traces annotated with step[...] spans."""
        warnings: List[str] = []
        split_dir.mkdir(parents=True, exist_ok=True)

        trace = self._load_trace(rank0_trace)
        events = trace.get("traceEvents", [])
        if not isinstance(events, list):
            return ["SGLang fallback splitter: traceEvents is not a list"]

        picks = self._pick_sglang_step_events(events)
        if not picks:
            return ["SGLang fallback splitter: no step[...] user annotations found"]

        rows: List[Dict[str, Any]] = []
        for kind, event in picks.items():
            stage, output_label = {
                "DECODE": ("decode", "decode_only"),
                "PREFILL": ("prefill", "prefill_only"),
                "PD": ("prefilldecode", "prefilldecode"),
            }[kind]
            marker_name = str(event.get("name", ""))
            ts = float(event.get("ts", 0.0) or 0.0)
            dur = float(event.get("dur", 0.0) or 0.0)
            if dur <= 0:
                warnings.append(
                    f"SGLang fallback splitter: {marker_name} has no duration"
                )
                continue

            end_ts = self._next_sglang_step_ts(events, ts) or (ts + dur)
            out_path = split_dir / f"{output_label}_step.trace.json.gz"
            self._write_trace_window(trace, out_path, ts, end_ts)
            rows.append(
                {
                    "output_path": str(out_path),
                    "num_steps": 1,
                    "phase_avg_bs": self._sglang_step_batch_size(marker_name),
                    "phase_num_prefilldecode": 1 if kind == "PD" else 0,
                    "phase_num_decode": 1 if kind == "DECODE" else 0,
                    "phase_num_prefill": 1 if kind == "PREFILL" else 0,
                    "stage": stage,
                    "source_marker": marker_name,
                    "start_ts": ts,
                    "end_ts": end_ts,
                }
            )

        if not rows:
            return warnings or ["SGLang fallback splitter: no trace windows written"]

        execution_csv = split_dir / "execution_details.csv"
        with execution_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        warnings.append(
            f"SGLang fallback splitter wrote {len(rows)} trace window(s) to {split_dir}"
        )
        return warnings

    @staticmethod
    def _load_trace(trace_path: Path) -> Dict[str, Any]:
        opener = gzip.open if trace_path.suffix == ".gz" else open
        with opener(trace_path, "rt", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _pick_sglang_step_events(
        events: Sequence[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        candidates: Dict[str, List[Tuple[float, float, Dict[str, Any]]]] = {
            "DECODE": [],
            "PREFILL": [],
            "PD": [],
        }
        for event in events:
            if str(event.get("cat", "")) != "user_annotation":
                continue
            marker_name = str(event.get("name", ""))
            if not marker_name.startswith("step["):
                continue
            kind = TraceLensInferencePipeline._classify_sglang_step_name(marker_name)
            if kind is None:
                continue
            batch_size = TraceLensInferencePipeline._sglang_step_batch_size(marker_name)
            ts = float(event.get("ts", 0.0) or 0.0)
            candidates[kind].append((batch_size, ts, event))

        picks: Dict[str, Dict[str, Any]] = {}
        for kind, kind_candidates in candidates.items():
            if not kind_candidates:
                continue
            max_bs = max(item[0] for item in kind_candidates)
            best_batch = [
                item for item in kind_candidates
                if item[0] == max_bs
            ]
            best_batch.sort(key=lambda item: item[1])
            picks[kind] = best_batch[len(best_batch) // 2][2]
        return picks

    @staticmethod
    def _classify_sglang_step_name(name: str) -> Optional[str]:
        upper = name.upper()
        if "DECODE" in upper:
            return "DECODE"
        if "PREFILLDECODE" in upper or "PREFILL_DECODE" in upper or "MIX" in upper:
            return "PD"
        if "EXTEND" in upper or "PREFILL" in upper:
            return "PREFILL"
        return None

    @staticmethod
    def _sglang_step_batch_size(name: str) -> float:
        match = re.search(r"\bbs=(\d+(?:\.\d+)?)", name)
        if match:
            return float(match.group(1))
        return 0.0

    @staticmethod
    def _next_sglang_step_ts(
        events: Sequence[Dict[str, Any]],
        start_ts: float,
    ) -> Optional[float]:
        next_ts: Optional[float] = None
        for event in events:
            if str(event.get("cat", "")) != "user_annotation":
                continue
            if not str(event.get("name", "")).startswith("step["):
                continue
            try:
                ts = float(event.get("ts", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if ts <= start_ts:
                continue
            if next_ts is None or ts < next_ts:
                next_ts = ts
        return next_ts

    @staticmethod
    def _write_trace_window(
        trace: Dict[str, Any],
        out_path: Path,
        start_ts: float,
        end_ts: float,
    ) -> None:
        window_events = []
        for event in trace.get("traceEvents", []):
            ts_raw = event.get("ts")
            if ts_raw is None:
                window_events.append(event)
                continue
            try:
                ts = float(ts_raw)
                dur = float(event.get("dur", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            event_end = ts + max(dur, 0.0)
            if ts <= end_ts and event_end >= start_ts:
                window_events.append(event)

        out_trace = dict(trace)
        out_trace["traceEvents"] = window_events
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_path, "wt", encoding="utf-8") as handle:
            json.dump(out_trace, handle)

    def _pick_largest_batch_traces(
        self,
        execution_csv: Path,
    ) -> Dict[str, InferencePhasePick]:
        by_kind: Dict[str, List[_TraceCandidate]] = {}
        split_dir = execution_csv.parent

        with execution_csv.open(newline="", encoding="utf-8") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                output_path = row.get("output_path", "")
                if not output_path or not self._is_single_iteration_row(row):
                    continue

                kind = self._classify_split_row(row)
                if kind is None:
                    continue

                try:
                    batch_size = float(row.get("phase_avg_bs") or 0.0)
                except ValueError:
                    batch_size = 0.0

                path = Path(output_path)
                if not path.is_absolute():
                    path = split_dir / path
                if not path.exists():
                    continue

                if not self._row_has_gpu_work(row):
                    continue

                by_kind.setdefault(kind, []).append(
                    _TraceCandidate(
                        kind=kind,
                        path=path,
                        batch_size=batch_size,
                        row_index=row_index,
                        phase_avg_conc=self._optional_float(row, "phase_avg_conc"),
                        num_gpu_events=self._optional_int(row, "num_gpu_events"),
                        gpu_duration=self._optional_float(row, "gpu_duration"),
                        gpu_busy_duration=self._optional_float(
                            row,
                            "gpu_busy_duration",
                        ),
                    )
                )

        kind_to_stage = {
            "PD": ("prefilldecode", "prefilldecode"),
            "DECODE": ("decode", "decode_only"),
            "PREFILL": ("prefill", "prefill_only"),
        }
        picks: Dict[str, InferencePhasePick] = {}
        for kind, (stage, output_label) in kind_to_stage.items():
            candidate = self._select_trace_candidate(stage, by_kind.get(kind, []))
            picks[stage] = InferencePhasePick(
                stage=stage,
                csv_kind=kind,
                output_label=output_label,
                batch_size=candidate.batch_size if candidate else 0.0,
                trace_path=candidate.path if candidate else None,
                row_index=candidate.row_index if candidate else None,
                phase_avg_conc=candidate.phase_avg_conc if candidate else None,
                num_gpu_events=candidate.num_gpu_events if candidate else None,
                gpu_duration=candidate.gpu_duration if candidate else None,
                gpu_busy_duration=candidate.gpu_busy_duration if candidate else None,
                selection_reason=(
                    self._selection_reason(stage, candidate)
                    if candidate
                    else "no valid single-iteration trace with GPU work"
                ),
            )
        return picks

    def _select_trace_candidate(
        self,
        stage: str,
        candidates: Sequence[_TraceCandidate],
    ) -> Optional[_TraceCandidate]:
        if not candidates:
            return None

        max_batch = max(candidate.batch_size for candidate in candidates)
        best_batch = [
            candidate
            for candidate in candidates
            if candidate.batch_size == max_batch
        ]

        target_conc = self._optional_float(self.config.envs, "CONC")
        if stage == "decode" and target_conc is not None:
            with_conc = [
                candidate
                for candidate in best_batch
                if candidate.phase_avg_conc is not None
            ]
            if with_conc:
                closest_delta = min(
                    abs(candidate.phase_avg_conc - target_conc)
                    for candidate in with_conc
                    if candidate.phase_avg_conc is not None
                )
                best_batch = [
                    candidate
                    for candidate in with_conc
                    if candidate.phase_avg_conc is not None
                    and abs(candidate.phase_avg_conc - target_conc) == closest_delta
                ]

        with_gpu_busy_duration = [
            candidate
            for candidate in best_batch
            if candidate.gpu_busy_duration is not None
        ]
        if with_gpu_busy_duration:
            with_gpu_busy_duration.sort(
                key=lambda candidate: (
                    candidate.gpu_busy_duration or 0.0,
                    candidate.row_index,
                )
            )
            return with_gpu_busy_duration[len(with_gpu_busy_duration) // 2]

        best_batch.sort(key=lambda candidate: candidate.row_index)
        return best_batch[len(best_batch) // 2]

    def _selection_reason(
        self,
        stage: str,
        candidate: _TraceCandidate,
    ) -> str:
        reason = (
            "largest phase_avg_bs among valid single-iteration traces with GPU work"
        )
        target_conc = self._optional_float(self.config.envs, "CONC")
        if (
            stage == "decode"
            and target_conc is not None
            and candidate.phase_avg_conc is not None
        ):
            reason += f"; closest phase_avg_conc to CONC={target_conc:g}"
        if candidate.gpu_busy_duration is not None:
            reason += "; median gpu_busy_duration tie-break"
        else:
            reason += "; median row_index tie-break"
        return reason

    @staticmethod
    def _optional_float(row: Dict[str, Any], key: str) -> Optional[float]:
        raw = row.get(key)
        if raw in (None, ""):
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _optional_int(row: Dict[str, Any], key: str) -> Optional[int]:
        value = TraceLensInferencePipeline._optional_float(row, key)
        if value is None:
            return None
        return int(value)

    @staticmethod
    def _row_has_gpu_work(row: Dict[str, str]) -> bool:
        metric_keys = ("num_gpu_events", "gpu_duration", "gpu_busy_duration")
        for key in metric_keys:
            raw = row.get(key)
            if raw in (None, ""):
                continue
            try:
                if float(raw) <= 0:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    @staticmethod
    def _is_single_iteration_row(row: Dict[str, str]) -> bool:
        base = os.path.basename(row.get("output_path", ""))
        if base.startswith(
            ("mixed_steady_state_", "prefilldecode_steady_state_", "decode_only_steady_state_")
        ):
            return False
        try:
            return int(float(row.get("num_steps") or 1)) <= 1
        except ValueError:
            return True

    @staticmethod
    def _classify_split_row(row: Dict[str, str]) -> Optional[str]:
        def col(name: str) -> int:
            try:
                return int(float(row.get(name) or 0))
            except ValueError:
                return 0

        if col("phase_num_prefilldecode") == 1:
            return "PD"
        if col("phase_num_decode") == 1:
            return "DECODE"
        if col("phase_num_prefill") == 1:
            return "PREFILL"
        return None

    def _simple_roofline_summary_filename(self, output_label: str) -> str:
        dims = "_".join(
            f"{key}{self._sanitize_summary_filename_value(self.config.envs.get(key))}"
            for key in ("ISL", "OSL", "CONC")
        )
        return f"{output_label}_{dims}_kernel_roofline_simple.csv"

    @staticmethod
    def _sanitize_summary_filename_value(value: Any) -> str:
        if value in (None, ""):
            return "unknown"

        text = str(value).strip()
        if not text:
            return "unknown"

        text = text.replace(".", "p")
        return re.sub(r"[^A-Za-z0-9]+", "", text) or "unknown"

    def _write_simple_roofline_summary(
        self,
        stage: str,
        output_dir: Path,
    ) -> Optional[Path]:
        """Write a compact stage-level roofline summary from TraceLens CSVs."""
        unified_csv = output_dir / "unified_perf_summary.csv"
        if not unified_csv.exists():
            return None

        params_by_key, params_by_name = self._load_stage_param_rows(output_dir)
        output_path = output_dir.parent / self._simple_roofline_summary_filename(
            output_dir.name
        )
        rows: List[Dict[str, str]] = []

        with unified_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            source_columns = set(reader.fieldnames or [])
            fieldnames = [
                column
                for column in TRACELENS_SIMPLE_SUMMARY_COLUMNS
                if column not in TRACELENS_ARCH_SIMPLE_SUMMARY_COLUMNS
                or TRACELENS_ARCH_SIMPLE_SUMMARY_COLUMNS[column] in source_columns
            ]
            for row in reader:
                source_category = row.get("op category", "")
                op_name = row.get("name", "")
                param_row = self._match_param_row(
                    source_category,
                    op_name,
                    params_by_key,
                    params_by_name,
                )
                params = self._extract_param_values(param_row)
                summary_row = {
                    "source_category": source_category,
                    "op_name": op_name,
                    "param_signature": self._format_param_signature(params),
                    "operation_count": row.get("operation_count", ""),
                    "num_kernels": (
                        param_row.get("num_kernels", "") if param_row else ""
                    ),
                    "kernel_time_ms_sum": self._microseconds_to_milliseconds(
                        row.get("Kernel Time (µs)_sum", "")
                    ),
                    "time_pct": row.get("Percentage (%)", ""),
                    "kernel_time_us_mean": row.get("Kernel Time (µs)_mean", ""),
                    "gflops": row.get("GFLOPS", ""),
                    "data_moved_mb": row.get("Data Moved (MB)", ""),
                    "arithmetic_intensity_flops_per_byte": row.get("FLOPS/Byte", ""),
                    "achieved_tflops_mean": row.get("TFLOPS/s_mean", ""),
                    "achieved_tbps_mean": row.get("TB/s_mean", ""),
                    "compute_spec": row.get("Compute Spec", ""),
                    "has_perf_model": row.get("has_perf_model", ""),
                    "params_json": (
                        json.dumps(params, sort_keys=True, separators=(",", ":"))
                        if params
                        else ""
                    ),
                    "input_dims": row.get("Input Dims", ""),
                    "input_type": row.get("Input type", ""),
                }
                for (
                    output_column,
                    source_column,
                ) in TRACELENS_ARCH_SIMPLE_SUMMARY_COLUMNS.items():
                    if source_column in source_columns:
                        summary_row[output_column] = row.get(source_column, "")
                rows.append(summary_row)

        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(rows)

        return output_path

    def _load_stage_param_rows(
        self,
        output_dir: Path,
    ) -> Tuple[
        Dict[Tuple[str, str], List[Dict[str, str]]],
        Dict[str, List[Dict[str, str]]],
    ]:
        by_key: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
        by_name: Dict[str, List[Dict[str, str]]] = {}
        for path in sorted(output_dir.glob("*.csv")):
            if path.name in TRACELENS_GENERIC_REPORT_CSVS:
                continue
            category = self._normalize_op_category(path.stem)
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if not any(key.startswith("param: ") for key in row):
                        continue
                    op_name = row.get("name", "")
                    by_key.setdefault((category, op_name), []).append(row)
                    by_name.setdefault(op_name, []).append(row)
        return by_key, by_name

    def _match_param_row(
        self,
        source_category: str,
        op_name: str,
        params_by_key: Dict[Tuple[str, str], List[Dict[str, str]]],
        params_by_name: Dict[str, List[Dict[str, str]]],
    ) -> Optional[Dict[str, str]]:
        key = (self._normalize_op_category(source_category), op_name)
        matches = params_by_key.get(key)
        if matches:
            return matches.pop(0)

        name_matches = params_by_name.get(op_name)
        if name_matches and len(name_matches) == 1:
            return name_matches.pop(0)
        return None

    @staticmethod
    def _extract_param_values(row: Optional[Dict[str, str]]) -> Dict[str, str]:
        if not row:
            return {}
        params: Dict[str, str] = {}
        for key, value in row.items():
            if not key.startswith("param: "):
                continue
            if value in (None, ""):
                continue
            params[key[len("param: ") :]] = value
        return params

    @staticmethod
    def _format_param_signature(params: Dict[str, str]) -> str:
        return ",".join(f"{key}={value}" for key, value in params.items())

    @staticmethod
    def _normalize_op_category(value: str) -> str:
        normalized = value.strip().lower()
        if normalized.endswith("_fwd"):
            normalized = normalized[:-4]
        return re.sub(r"[^a-z0-9]+", "", normalized)

    @staticmethod
    def _microseconds_to_milliseconds(value: str) -> str:
        if value in (None, ""):
            return ""
        try:
            return f"{float(value) / 1000.0:.6g}"
        except (TypeError, ValueError):
            return ""

    def _run_perf_report(
        self,
        stage: str,
        trace_path: Path,
        capture_folder: Path,
        output_root: Path,
        output_label: str,
        gpu_arch_platform: Optional[str],
    ) -> Dict[str, Any]:
        out_dir = output_root / output_label
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            CLI_INFERENCE_REPORT,
            "--profile_json_path",
            str(trace_path),
            "--output_csvs_dir",
            str(out_dir),
            "--group_by_parent_module",
            "--enable_pseudo_ops",
            "--group_by_num_kernels",
        ]
        if capture_folder.is_dir() and any(capture_folder.iterdir()):
            cmd.extend(["--capture_folder", str(capture_folder)])
        else:
            logger.warning(
                "TraceLens capture folder missing or empty; "
                "running report without it: %s",
                capture_folder,
            )
        if gpu_arch_platform:
            cmd.extend(["--gpu_arch_platform", gpu_arch_platform])
        if self.tl_config.gpu_arch_config:
            # Explicit JSON takes priority over auto-detected platform probing.
            cmd.extend(["--gpu_arch_json_path", str(self.tl_config.gpu_arch_config)])

        logger.info(
            "Running TraceLens inference perf report (%s): %s", stage, " ".join(cmd)
        )
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.tl_config.cli_timeout_seconds,
            env=self._subprocess_env(),
        )

        files = [str(path) for path in sorted(out_dir.glob("*.csv"))]
        simple_summary: Optional[Path] = None
        if proc.returncode == 0:
            try:
                simple_summary = self._write_simple_roofline_summary(stage, out_dir)
            except Exception as exc:  # Keep benchmark postprocess best-effort.
                logger.warning(
                    "Failed to write TraceLens simple roofline summary for %s: %s",
                    stage,
                    exc,
                )
                simple_summary = None
            if simple_summary:
                files.append(str(simple_summary))

        result: Dict[str, Any] = {
            "stage": stage,
            "trace_path": str(trace_path),
            "output_dir": str(out_dir),
            "files": files,
        }
        if simple_summary:
            result["simple_summary_file"] = str(simple_summary)
        if proc.returncode != 0:
            result["error"] = (
                f"TraceLens inference perf report failed for {stage}: "
                f"{proc.stderr or proc.stdout}"
            )
        return result

    def _run_perf_report_in_container(
        self,
        docker_image: str,
        workspace: Path,
        stage: str,
        trace_path: Path,
        capture_folder: Path,
        output_root: Path,
        output_label: str,
        gpu_arch_platform: Optional[str],
    ) -> Dict[str, Any]:
        out_dir = output_root / output_label
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            CLI_INFERENCE_REPORT,
            "--profile_json_path",
            self._container_path(trace_path, workspace),
            "--output_csvs_dir",
            self._container_path(out_dir, workspace),
            "--group_by_parent_module",
            "--enable_pseudo_ops",
            "--group_by_num_kernels",
        ]
        if capture_folder.is_dir() and any(capture_folder.iterdir()):
            cmd.extend(
                [
                    "--capture_folder",
                    self._container_path(capture_folder, workspace),
                ]
            )
        else:
            logger.warning(
                "TraceLens capture folder missing or empty; "
                "running report without it: %s",
                capture_folder,
            )
        if gpu_arch_platform:
            cmd.extend(["--gpu_arch_platform", gpu_arch_platform])
        if self.tl_config.gpu_arch_config:
            # Explicit JSON takes priority over auto-detected platform probing.
            gpu_arch_config = (
                Path(self.tl_config.gpu_arch_config).expanduser().resolve()
            )
            if not gpu_arch_config.is_file():
                raise FileNotFoundError(
                    f"TraceLens GPU architecture JSON not found: {gpu_arch_config}"
                )
            container_config = workspace / "tracelens" / gpu_arch_config.name
            if gpu_arch_config != container_config.resolve():
                container_config.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(gpu_arch_config, container_config)
            cmd.extend(
                [
                    "--gpu_arch_json_path",
                    self._container_path(container_config, workspace),
                ]
            )

        logger.info(
            "Running TraceLens inference perf report in container %s (%s): %s",
            docker_image,
            stage,
            " ".join(cmd),
        )
        proc = self._run_container_command(docker_image, workspace, cmd)

        files = [str(path) for path in sorted(out_dir.glob("*.csv"))]
        simple_summary: Optional[Path] = None
        if proc.returncode == 0:
            try:
                simple_summary = self._write_simple_roofline_summary(stage, out_dir)
            except Exception as exc:  # Keep benchmark postprocess best-effort.
                logger.warning(
                    "Failed to write TraceLens simple roofline summary for %s: %s",
                    stage,
                    exc,
                )
                simple_summary = None
            if simple_summary:
                files.append(str(simple_summary))

        result: Dict[str, Any] = {
            "stage": stage,
            "trace_path": str(trace_path),
            "output_dir": str(out_dir),
            "files": files,
        }
        if simple_summary:
            result["simple_summary_file"] = str(simple_summary)
        if proc.returncode != 0:
            result["error"] = (
                f"TraceLens inference perf report failed for {stage} in container "
                f"{docker_image}: {proc.stderr or proc.stdout}"
            )
        return result

    def _run_container_command(
        self,
        docker_image: str,
        workspace: Path,
        cmd: Sequence[str],
        timeout_seconds: Optional[int] = None,
    ) -> subprocess.CompletedProcess[str]:
        timeout = timeout_seconds or self.tl_config.cli_timeout_seconds
        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{workspace}:/workspace",
            "-w",
            "/workspace",
        ]
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            docker_cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        docker_cmd.extend(["-e", "HOME=/tmp", "-e", "PYTHONUNBUFFERED=1"])
        if self.tl_extension:
            docker_cmd.extend(["-e", f"TL_EXTENSION={self.tl_extension}"])
        docker_cmd.extend(
            ["--entrypoint", "/bin/bash", docker_image, "-lc", shlex.join(cmd)]
        )

        logger.debug("Running TraceLens container command: %s", " ".join(docker_cmd))
        try:
            return subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return subprocess.CompletedProcess(
                docker_cmd,
                124,
                stdout=exc.stdout or "",
                stderr=(
                    exc.stderr
                    or f"TraceLens container command timed out after {timeout}s"
                ),
            )
        except FileNotFoundError as exc:
            return subprocess.CompletedProcess(
                docker_cmd,
                127,
                stdout="",
                stderr=f"Docker command not found: {exc}",
            )

    def _base_analysis_result(self, torch_trace_dir: Path) -> Dict[str, Any]:
        return {
            "enabled": True,
            "analysis_mode": "inference",
            "analysis_stages": self.tl_config.analysis_stages,
            "tl_extension": self.tl_extension,
            "trace_dir": str(torch_trace_dir),
            "output_files": [],
            "stage_results": {},
            "errors": [],
            "warnings": [],
        }

    def _container_path(self, path: Path, workspace: Path) -> str:
        path = path.resolve()
        workspace = workspace.resolve()
        try:
            rel = path.relative_to(workspace)
        except ValueError as exc:
            raise ValueError(
                f"TraceLens container postprocess path must be inside workspace: "
                f"{path} (workspace={workspace})"
            ) from exc
        return "/workspace" if str(rel) == "." else f"/workspace/{rel.as_posix()}"

    @staticmethod
    def _rewrite_container_split_paths(execution_csv: Path, workspace: Path) -> None:
        if not execution_csv.exists():
            return
        with execution_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames = reader.fieldnames
        if not fieldnames:
            return

        changed = False
        for row in rows:
            output_path = row.get("output_path", "")
            if output_path == "/workspace":
                row["output_path"] = str(workspace)
                changed = True
            elif output_path.startswith("/workspace/"):
                rel = output_path[len("/workspace/"):]
                row["output_path"] = str(workspace / rel)
                changed = True

        if not changed:
            return
        with execution_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def _subprocess_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        if self.tl_extension:
            env["TL_EXTENSION"] = self.tl_extension
        return env


def rank_trace_patterns(framework: str, rank: int) -> list[str]:
    """Return framework-specific trace filename patterns for one rank."""
    if framework == "vllm":
        return [
            f"*-rank_{rank}.*trace.json.gz",
            f"*rank{rank}.*pt.trace.json.gz",
            f"*rank{rank}_*pt.trace.json.gz",
            f"*rank-{rank}.*trace.json.gz",
        ]
    return [f"*TP-{rank}.trace.json.gz", f"*TP-{rank}-*.trace.json.gz", f"*TP-{rank}.*trace.json.gz"]


def export_rank(framework: str, name: str, ranks: int) -> int | None:
    """Return the rank only when the trace filename identifies it unambiguously."""
    import fnmatch

    stated = [rank for rank in range(int(ranks))
              if any(fnmatch.fnmatchcase(name, pattern) for pattern in rank_trace_patterns(framework, rank))]
    return stated[0] if len(stated) == 1 else None


def is_tracelens_inference_enabled(config: BenchmarkConfig) -> bool:
    """Return True when benchmark config requests TraceLens inference mode."""
    tl_config = config.profiler.tracelens
    return bool(tl_config.enabled and tl_config.is_inference_mode)


def needs_trace_window_preparation(config: BenchmarkConfig) -> bool:
    """Prepare the server window for TraceLens inference or local ProfileLens runs."""
    if getattr(config, "workload_command", None) is not None:
        return False
    if is_tracelens_inference_enabled(config):
        return True
    return bool(config.profiler.profilelens.enabled and config.run_mode == "local"
                and config.framework in ("vllm", "sglang"))


__all__ = [
    "CLI_INFERENCE_REPORT",
    "CLI_SPLIT_TRACE",
    "InferencePhasePick",
    "TraceLensInferencePipeline",
    "append_flag_value_args",
    "compute_steady_state_iters",
    "docker_image_env",
    "fit_window_to_run",
    "is_tracelens_inference_enabled",
    "needs_trace_window_preparation",
    "resolve_tl_extension",
    "trace_arch_platform_from_runner",
]
