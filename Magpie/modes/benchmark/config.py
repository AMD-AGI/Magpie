###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""
Configuration classes for benchmark mode.
"""

import logging
import math
import os
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Dict, List, Optional

from .agentx_launch import validate_overrides
from .tracelens_layer import DEFAULT_CAPABILITIES as DEFAULT_TRACELENS_CAPABILITIES

logger = logging.getLogger(__name__)


class BenchmarkFramework(Enum):
    """Supported benchmark frameworks."""

    VLLM = "vllm"
    SGLANG = "sglang"
    ATOM = "atom"
    XDIT = "xdit"


class BenchmarkRunMode(Enum):
    """Benchmark execution mode."""

    DOCKER = "docker"
    LOCAL = "local"
    RAY = "ray"


# Server-less (scriptable) frameworks: a single-command bench script reports
# throughput plus an image-quality gate (LPIPS/SSIM/MSE) instead of running an
# OpenAI server + GSM8K eval. For these the quality gate is the only
# correctness signal, so a missing/un-passed gate must fail the benchmark
# (see result.py / benchmarker.py) rather than silently pass.
SCRIPTABLE_FRAMEWORKS = frozenset({"xdit"})


class TraceLensExportFormat(Enum):
    """TraceLens export format options."""

    CSV = "csv"
    EXCEL = "excel"


TRACELENS_INFERENCE_STAGES = ("prefilldecode", "decode", "prefill")


# Default root on Ray workers for HF cache, InferenceX, and benchmark results.
# Use the same mount on driver and workers (NFS, Lustre, parallel filesystem, etc.).
DEFAULT_SHARED_STORAGE_PATH = "/shared_nfs/magpie"


@dataclass
class TorchProfilerConfig:
    """
    PyTorch Profiler configuration.

    Attributes:
        enabled: Whether torch_profiler is enabled (default: True)
        num_steps: Framework steps captured in each AgentX diagnostic profile.
        capture_timeout_seconds: Maximum wait to start capture and see its first trace.
        flush_timeout_seconds: Maximum wait for all AgentX rank traces to finish.
        num_profiles: Number of sequential captures in the same AgentX replay.
        interval_seconds: Delay after complete trace flushing before the next capture.
        start_seconds: Delay from measurement start before the first capture.
        detailed_annotations: Require framework annotations and graph shape traces.
    """

    enabled: bool = True
    num_steps: int = 20
    capture_timeout_seconds: float = 300.0
    flush_timeout_seconds: float = 1800.0
    num_profiles: int = 1
    interval_seconds: float = 200.0
    start_seconds: float = 0.0
    detailed_annotations: bool = False

    def __post_init__(self):
        """Validate bounded AgentX diagnostic capture settings."""
        if type(self.detailed_annotations) is not bool:
            raise ValueError("torch_profiler.detailed_annotations must be a boolean")
        for name in ("num_steps", "num_profiles"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"torch_profiler.{name} must be a positive integer")
        for name in (
            "capture_timeout_seconds", "flush_timeout_seconds", "interval_seconds",
            "start_seconds",
        ):
            value = getattr(self, name)
            allow_zero = name in {"interval_seconds", "start_seconds"}
            requirement = "non-negative" if allow_zero else "positive"
            error = f"torch_profiler.{name} must be a finite {requirement} number"
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(error)
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(error) from exc
            if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
                raise ValueError(error)
            setattr(self, name, value)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "num_steps": self.num_steps,
            "capture_timeout_seconds": self.capture_timeout_seconds,
            "flush_timeout_seconds": self.flush_timeout_seconds,
            "num_profiles": self.num_profiles,
            "interval_seconds": self.interval_seconds,
            "start_seconds": self.start_seconds,
            "detailed_annotations": self.detailed_annotations,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TorchProfilerConfig":
        """Create from dictionary."""
        return cls(
            enabled=data.get("enabled", True),
            num_steps=data.get("num_steps", 20),
            capture_timeout_seconds=data.get("capture_timeout_seconds", 300.0),
            flush_timeout_seconds=data.get("flush_timeout_seconds", 1800.0),
            num_profiles=data.get("num_profiles", 1),
            interval_seconds=data.get("interval_seconds", 200.0),
            start_seconds=data.get("start_seconds", 0.0),
            detailed_annotations=data.get("detailed_annotations", False),
        )


@dataclass
class SystemProfilerConfig:
    """
    System-level profiler configuration (rocprof-compute / ncu).

    Attributes:
        enabled: Whether system profiler is enabled (default: False)
        profile_args: Additional arguments for profiler
    """

    enabled: bool = False
    profile_args: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "profile_args": self.profile_args,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SystemProfilerConfig":
        """Create from dictionary."""
        return cls(
            enabled=data.get("enabled", False),
            profile_args=data.get("profile_args", []),
        )


@dataclass
class TraceLensConfig:
    """
    TraceLens trace analysis configuration.

    Supports two CLI commands:
    - TraceLens_generate_perf_report_pytorch: Single rank performance report
    - TraceLens_generate_multi_rank_collective_report_pytorch: Multi-rank collective analysis

    Attributes:
        enabled: Master switch for TraceLens analysis (default: False)
        analysis_mode: TraceLens analysis mode: "inference" (default) or
            "pytorch"/"classic" for the legacy direct PyTorch report flow.
        analysis_stages: Inference stages to analyze. Accepts "all" or any
            combination of "prefilldecode"/"mixed", "decode", and "prefill".
        cli_timeout_seconds: Timeout for each TraceLens CLI postprocess command.
        auto_patch_runtime: Let tracelens_patch patch the framework (default:
            on for Docker runs, off for local runs).
        tracelens_repo_path: TraceLens checkout (default: $TRACELENS_REPO_PATH,
            then a cached clone).
        tracelens_ref: TraceLens ref for the cached clone (default: main).
        capabilities: TraceLens capabilities to turn on when the runtime has them
            (default: all that Magpie knows when patching; without patching,
            the stock ones, which local runs find without TraceLens).
        require_ready: Fail when a requested capability is unavailable.
        extension_wheel_path: Optional local TraceLens extension wheel to install
            as a final layer on the TraceLens-ready runtime image.
        runtime_patch_image_tag: Optional Docker tag for the derived image.
        runtime_patch_force_rebuild: Rebuild the derived image even if the tag exists.
        export_format: Export format - "csv" or "excel" (default: "csv")
        perf_report_enabled: Enable single-rank performance report (default: True)
        multi_rank_report_enabled: Enable multi-rank collective report (default: True)
        gpu_arch_config: Path to GPU architecture JSON config for roofline (optional)
    """

    enabled: bool = False
    analysis_mode: str = "inference"
    analysis_stages: List[str] = field(
        default_factory=lambda: list(TRACELENS_INFERENCE_STAGES)
    )
    num_steps: int = 32
    cli_timeout_seconds: int = 1800
    auto_patch_runtime: Optional[bool] = None
    tracelens_repo_path: Optional[str] = None
    tracelens_ref: str = "main"
    capabilities: Optional[List[str]] = None
    require_ready: bool = False
    extension_wheel_path: Optional[str] = None
    runtime_patch_image_tag: Optional[str] = None
    runtime_patch_force_rebuild: bool = False
    restore_patches: bool = True
    export_format: str = "csv"  # "csv" or "excel"

    # Command-specific enable/disable
    perf_report_enabled: bool = True
    multi_rank_report_enabled: bool = True

    # GPU architecture config (for roofline analysis)
    gpu_arch_config: Optional[str] = None

    def __post_init__(self):
        """Validate TraceLens config."""
        self.analysis_mode = (self.analysis_mode or "inference").lower()
        if self.analysis_mode == "classic":
            self.analysis_mode = "pytorch"
        if self.analysis_mode not in ["inference", "pytorch"]:
            raise ValueError(
                f"Invalid analysis_mode: {self.analysis_mode}. "
                "Use 'inference' or 'pytorch'."
            )
        self.analysis_stages = self._normalize_analysis_stages(
            self.analysis_stages
        )
        if self.auto_patch_runtime is not None:
            self.auto_patch_runtime = bool(self.auto_patch_runtime)
        if isinstance(self.capabilities, str):
            self.capabilities = [
                part.strip() for part in self.capabilities.split(",") if part.strip()
            ]
        if self.capabilities is not None:
            if not isinstance(self.capabilities, (list, tuple)) or not all(
                isinstance(name, str) for name in self.capabilities
            ):
                raise ValueError("capabilities must be a list of capability names")
            self.capabilities = list(dict.fromkeys(self.capabilities))
        if self.num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {self.num_steps}")
        if self.cli_timeout_seconds <= 0:
            raise ValueError(
                "cli_timeout_seconds must be positive, "
                f"got {self.cli_timeout_seconds}"
            )
        if self.export_format not in ["csv", "excel"]:
            raise ValueError(
                f"Invalid export_format: {self.export_format}. Use 'csv' or 'excel'."
            )

    @property
    def is_inference_mode(self) -> bool:
        """Check whether TraceLens should run inference-specific analysis."""
        return self.analysis_mode == "inference"

    def patches(self, run_mode: str) -> bool:
        """Whether tracelens_patch may patch the framework for this run mode."""
        if self.auto_patch_runtime is None:
            return run_mode != "local"
        return self.auto_patch_runtime

    def requested_capabilities(self, run_mode: str) -> List[str]:
        """Without patching, only the capabilities the user listed are turned on."""
        if self.capabilities is not None:
            return list(self.capabilities)
        if self.patches(run_mode):
            return list(DEFAULT_TRACELENS_CAPABILITIES)
        return []

    def adds_stock_capabilities(self, run_mode: str) -> bool:
        """Unpatched Docker runs still turn on what the stock framework has."""
        return (
            self.capabilities is None
            and not self.patches(run_mode)
            and run_mode != "local"
        )

    def stock_only(self, run_mode: str) -> bool:
        """Use Magpie's built-in capability check when a local run needs no TraceLens tools."""
        if self.enabled or run_mode != "local":
            return self.builtin_stock(run_mode)
        return self.capabilities != []

    def builtin_stock(self, run_mode: str) -> bool:
        """Unpatched local runs that list nothing use Magpie's own check, not TraceLens."""
        return (
            self.capabilities is None
            and not self.patches(run_mode)
            and run_mode == "local"
        )

    @staticmethod
    def _normalize_analysis_stages(value: Any) -> List[str]:
        """Normalize user stage aliases to canonical inference stage names."""
        if value in (None, "", "all"):
            return list(TRACELENS_INFERENCE_STAGES)

        if isinstance(value, str):
            raw_stages = [part.strip() for part in value.split(",")]
        elif isinstance(value, (list, tuple, set)):
            raw_stages = [str(part).strip() for part in value]
        else:
            raise ValueError(
                "analysis_stages must be 'all', a comma-separated string, "
                "or a list of stages"
            )

        aliases = {
            "all": list(TRACELENS_INFERENCE_STAGES),
            "pd": ["prefilldecode"],
            "mixed": ["prefilldecode"],
            "prefilldecode": ["prefilldecode"],
            "prefill_decode": ["prefilldecode"],
            "prefill-decode": ["prefilldecode"],
            "decode": ["decode"],
            "decode_only": ["decode"],
            "decode-only": ["decode"],
            "prefill": ["prefill"],
            "prefill_only": ["prefill"],
            "prefill-only": ["prefill"],
        }

        normalized: List[str] = []
        for raw in raw_stages:
            key = raw.lower()
            if not key:
                continue
            if key not in aliases:
                valid = ", ".join(["all", "prefilldecode", "decode", "prefill"])
                raise ValueError(f"Invalid analysis stage '{raw}'. Use one of: {valid}")
            for stage in aliases[key]:
                if stage not in normalized:
                    normalized.append(stage)

        return normalized or list(TRACELENS_INFERENCE_STAGES)

    @property
    def export_csv(self) -> bool:
        """Check if CSV export is enabled."""
        return self.export_format == "csv"

    @property
    def export_excel(self) -> bool:
        """Check if Excel export is enabled."""
        return self.export_format == "excel"

    # Internal defaults (not exposed to user config)
    # These follow TraceLens CLI defaults
    @property
    def collective_analysis(self) -> bool:
        """Collective analysis is enabled by default in TraceLens."""
        return True

    @property
    def short_kernel_study(self) -> bool:
        """Short kernel study is disabled by default in TraceLens."""
        return False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "analysis_mode": self.analysis_mode,
            "analysis_stages": self.analysis_stages,
            "num_steps": self.num_steps,
            "cli_timeout_seconds": self.cli_timeout_seconds,
            "auto_patch_runtime": self.auto_patch_runtime,
            "tracelens_repo_path": self.tracelens_repo_path,
            "tracelens_ref": self.tracelens_ref,
            "capabilities": (
                None if self.capabilities is None else list(self.capabilities)
            ),
            "require_ready": self.require_ready,
            "extension_wheel_path": self.extension_wheel_path,
            "runtime_patch_image_tag": self.runtime_patch_image_tag,
            "runtime_patch_force_rebuild": self.runtime_patch_force_rebuild,
            "restore_patches": self.restore_patches,
            "export_format": self.export_format,
            "perf_report_enabled": self.perf_report_enabled,
            "multi_rank_report_enabled": self.multi_rank_report_enabled,
            "gpu_arch_config": self.gpu_arch_config,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TraceLensConfig":
        """Create from dictionary."""
        # Handle legacy config format
        export_format = data.get("export_format", "csv")
        if "export_format" not in data and (
            "export_csv" in data or "export_excel" in data
        ):
            # Legacy: export_csv=True means csv, export_excel=True means excel
            if data.get("export_excel", False):
                export_format = "excel"
            else:
                export_format = "csv"

        return cls(
            enabled=data.get("enabled", False),
            analysis_mode=data.get("analysis_mode", "inference"),
            analysis_stages=data.get("analysis_stages", "all"),
            num_steps=int(data.get("num_steps", 32)),
            cli_timeout_seconds=int(data.get("cli_timeout_seconds", 1800)),
            auto_patch_runtime=data.get("auto_patch_runtime"),
            tracelens_repo_path=data.get("tracelens_repo_path"),
            tracelens_ref=str(data.get("tracelens_ref") or "main"),
            capabilities=data.get("capabilities"),
            require_ready=bool(data.get("require_ready", False)),
            extension_wheel_path=data.get("extension_wheel_path"),
            runtime_patch_image_tag=data.get("runtime_patch_image_tag"),
            runtime_patch_force_rebuild=bool(
                data.get("runtime_patch_force_rebuild", False)
            ),
            restore_patches=bool(data.get("restore_patches", True)),
            export_format=export_format,
            perf_report_enabled=data.get("perf_report_enabled", True),
            multi_rank_report_enabled=data.get("multi_rank_report_enabled", True),
            gpu_arch_config=data.get("gpu_arch_config"),
        )


@dataclass
class ProfileLensConfig:
    """ProfileLens kernel report settings for local vLLM or SGLang workloads."""

    enabled: bool = False
    python: str | None = None
    home: str | None = None
    # Install worker hooks before the original trace.
    original_trace_hooks: bool = True
    top_k: int = 3
    _managed_python: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("profilelens.top_k must be a positive integer")
        for name in ("python", "home"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"profilelens.{name} must be a nonempty path string")
        for name in ("enabled", "original_trace_hooks"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"profilelens.{name} must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the enabled flag and non-default options."""
        return {
            option.name: getattr(self, option.name)
            for option in fields(self)
            if option.init and (option.name == "enabled" or getattr(self, option.name) != option.default)
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfileLensConfig":
        if not isinstance(data, dict):
            raise TypeError("profiler.profilelens must be a mapping with an enabled switch")
        unknown = sorted(set(data) - {option.name for option in fields(cls) if option.init})
        if unknown:
            raise ValueError(f"Unknown profilelens keys: {', '.join(unknown)}")
        return cls(**data)


@dataclass
class GPUMonitorConfig:
    """
    GPU hardware monitoring configuration.

    Collects temperature, clock frequencies, and power consumption
    during benchmark execution.

    Attributes:
        enabled: Whether GPU monitoring is enabled (default: True)
        interval_sec: Sampling interval in seconds (default: 2.0)
        device_id: GPU device to monitor (default: 0, or auto from benchmark)
    """

    enabled: bool = True
    interval_sec: float = 2.0
    device_id: Optional[int] = None  # None = auto-detect from benchmark

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "interval_sec": self.interval_sec,
            "device_id": self.device_id,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GPUMonitorConfig":
        """Create from dictionary."""
        return cls(
            enabled=data.get("enabled", True),
            interval_sec=data.get("interval_sec", 2.0),
            device_id=data.get("device_id"),
        )


@dataclass
class ProfilerConfig:
    """
    Complete profiler configuration.

    Attributes:
        torch_profiler: PyTorch profiler settings (default enabled)
        system_profiler: System profiler settings (default disabled)
        tracelens: TraceLens trace analysis settings (default disabled)
        profilelens: Optional hardware-counter analysis (default disabled)
        gpu_monitor: GPU hardware monitoring settings (default enabled)
    """

    torch_profiler: TorchProfilerConfig = field(default_factory=TorchProfilerConfig)
    system_profiler: SystemProfilerConfig = field(default_factory=SystemProfilerConfig)
    tracelens: TraceLensConfig = field(default_factory=TraceLensConfig)
    gpu_monitor: GPUMonitorConfig = field(default_factory=GPUMonitorConfig)
    profilelens: ProfileLensConfig = field(default_factory=ProfileLensConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "torch_profiler": self.torch_profiler.to_dict(),
            "system_profiler": self.system_profiler.to_dict(),
            "tracelens": self.tracelens.to_dict(),
            "profilelens": self.profilelens.to_dict(),
            "gpu_monitor": self.gpu_monitor.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProfilerConfig":
        """Create from dictionary."""
        torch_cfg = data.get("torch_profiler", {})
        sys_cfg = data.get("system_profiler", {})
        tracelens_cfg = data.get("tracelens", {})
        profilelens_cfg = data.get("profilelens", {})
        gpu_monitor_cfg = data.get("gpu_monitor", {})
        return cls(
            torch_profiler=TorchProfilerConfig.from_dict(torch_cfg)
            if torch_cfg
            else TorchProfilerConfig(),
            system_profiler=SystemProfilerConfig.from_dict(sys_cfg)
            if sys_cfg
            else SystemProfilerConfig(),
            tracelens=TraceLensConfig.from_dict(tracelens_cfg)
            if tracelens_cfg
            else TraceLensConfig(),
            profilelens=ProfileLensConfig.from_dict(profilelens_cfg)
            if profilelens_cfg
            else ProfileLensConfig(),
            gpu_monitor=GPUMonitorConfig.from_dict(gpu_monitor_cfg)
            if gpu_monitor_cfg
            else GPUMonitorConfig(),
        )


@dataclass
class GapAnalysisConfig:
    """
    Gap analysis configuration for torch profiler trace analysis.

    Analyzes a time window of the trace to identify kernel-level bottlenecks.

    Attributes:
        enabled: Whether gap analysis is enabled (default: False)
        trace_start_pct: Start of analysis window as percentage of trace duration (0-100)
        trace_end_pct: End of analysis window as percentage of trace duration (0-100)
        top_k: Number of top bottleneck events to include in the report
        min_duration_us: Filter out events shorter than this (microseconds)
        categories: Event categories to include (e.g., ["kernel", "gpu"]). None = all.
        ignore_categories: Event categories to exclude (default: ["gpu_user_annotation", "user_annotation"])
        find_kernel_sources: Whether to find kernel source files and tests (default: False)
        kernel_source_repos: List of repository paths to search for kernel sources.
            If None and auto_clone_repos is True, repos are cloned on-demand based on kernel types.
        auto_clone_repos: Whether to auto-clone missing repositories (default: True).
            When enabled, required repos are detected from kernel names and cloned automatically.
        repos_base_dir: Base directory for auto-cloned repos. Defaults to ~/.cache/magpie/repos/
    """

    enabled: bool = False
    trace_start_pct: float = 0.0
    trace_end_pct: float = 100.0
    top_k: int = 20
    min_duration_us: float = 0.0
    categories: Optional[List[str]] = field(default_factory=lambda: ["kernel", "gpu"])
    ignore_categories: Optional[List[str]] = field(
        default_factory=lambda: ["gpu_user_annotation", "user_annotation"]
    )
    find_kernel_sources: bool = False
    kernel_source_repos: Optional[List[str]] = None
    auto_clone_repos: bool = True
    repos_base_dir: Optional[str] = None

    def __post_init__(self):
        """Validate percentage range."""
        if not (0.0 <= self.trace_start_pct <= 100.0):
            raise ValueError(
                f"trace_start_pct must be 0-100, got {self.trace_start_pct}"
            )
        if not (0.0 <= self.trace_end_pct <= 100.0):
            raise ValueError(f"trace_end_pct must be 0-100, got {self.trace_end_pct}")
        if self.trace_start_pct >= self.trace_end_pct:
            raise ValueError(
                f"trace_start_pct ({self.trace_start_pct}) must be less than "
                f"trace_end_pct ({self.trace_end_pct})"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "trace_start_pct": self.trace_start_pct,
            "trace_end_pct": self.trace_end_pct,
            "top_k": self.top_k,
            "min_duration_us": self.min_duration_us,
            "categories": self.categories,
            "ignore_categories": self.ignore_categories,
            "find_kernel_sources": self.find_kernel_sources,
            "kernel_source_repos": self.kernel_source_repos,
            "auto_clone_repos": self.auto_clone_repos,
            "repos_base_dir": self.repos_base_dir,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GapAnalysisConfig":
        """Create from dictionary."""
        return cls(
            enabled=data.get("enabled", False),
            trace_start_pct=data.get("trace_start_pct", 0.0),
            trace_end_pct=data.get("trace_end_pct", 100.0),
            top_k=data.get("top_k", 20),
            min_duration_us=data.get("min_duration_us", 0.0),
            categories=data.get("categories", ["kernel", "gpu"]),
            ignore_categories=data.get("ignore_categories", ["gpu_user_annotation", "user_annotation"]),
            find_kernel_sources=data.get("find_kernel_sources", False),
            kernel_source_repos=data.get("kernel_source_repos"),
            auto_clone_repos=data.get("auto_clone_repos", True),
            repos_base_dir=data.get("repos_base_dir"),
        )


@dataclass
class RayConfig:
    """
    Configuration for Ray remote execution.

    Tasks are dispatched to GPU workers via ``ray.init()`` +
    ``@ray.remote(num_gpus=...)``.  Only the Ray GCS (port 6379) or
    Ray Client (port 10001) is required — **no Dashboard needed**.

    Attributes:
        cluster_address: How to connect to the Ray cluster.
            ``"auto"`` — on the head node (connects via local GCS).
            ``"ray://<host>:10001"`` — from a remote machine via Ray Client.
        shared_storage_path: Shared filesystem path on **worker** nodes for HF
            model cache and InferenceX (same mount on driver + workers).
        entrypoint_num_gpus: GPU resources requested per task.
        entrypoint_num_cpus: CPU resources requested per task.
        multi_node: Whether the benchmark requires multiple nodes.
        total_num_gpus: Total GPUs needed across all nodes (multi-node).
        num_nodes: Number of nodes required (multi-node).
        gpus_per_node: GPUs per node (multi-node resource calculation).
        pip_packages: Extra pip packages for the Ray ``runtime_env``.
        env_vars: Extra environment variables for the Ray job.
        metadata: Metadata tags attached to the Ray job.
        install_magpie: Auto-install Magpie + requirements on workers.
        magpie_install_path: Explicit Magpie project root for pip install.
    """

    cluster_address: str = "auto"
    shared_storage_path: str = DEFAULT_SHARED_STORAGE_PATH
    entrypoint_num_gpus: int = 0
    entrypoint_num_cpus: int = 16
    multi_node: bool = False
    total_num_gpus: int = 8
    num_nodes: int = 1
    gpus_per_node: int = 8
    pip_packages: List[str] = field(default_factory=list)
    env_vars: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, str] = field(default_factory=dict)
    install_magpie: bool = True
    magpie_install_path: Optional[str] = None

    @property
    def results_dir(self) -> str:
        """Directory for benchmark results on the shared storage."""
        return f"{self.shared_storage_path}/results"

    @property
    def hf_cache_dir(self) -> str:
        """HuggingFace model cache on the shared storage."""
        return f"{self.shared_storage_path}/hf_cache"

    @property
    def inferencex_dir(self) -> str:
        """InferenceX installation on the shared storage."""
        return f"{self.shared_storage_path}/InferenceX"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "cluster_address": self.cluster_address,
            "shared_storage_path": self.shared_storage_path,
            "entrypoint_num_gpus": self.entrypoint_num_gpus,
            "entrypoint_num_cpus": self.entrypoint_num_cpus,
            "multi_node": self.multi_node,
            "total_num_gpus": self.total_num_gpus,
            "num_nodes": self.num_nodes,
            "gpus_per_node": self.gpus_per_node,
            "pip_packages": self.pip_packages,
            "env_vars": self.env_vars,
            "metadata": self.metadata,
            "install_magpie": self.install_magpie,
            "magpie_install_path": self.magpie_install_path,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RayConfig":
        """Create from dictionary."""
        return cls(
            cluster_address=data.get("cluster_address", "auto"),
            shared_storage_path=data.get(
                "shared_storage_path", DEFAULT_SHARED_STORAGE_PATH
            ),
            entrypoint_num_gpus=data.get("entrypoint_num_gpus", 0),
            entrypoint_num_cpus=data.get("entrypoint_num_cpus", 16),
            multi_node=data.get("multi_node", False),
            total_num_gpus=data.get("total_num_gpus", 8),
            num_nodes=data.get("num_nodes", 1),
            gpus_per_node=data.get("gpus_per_node", 8),
            pip_packages=data.get("pip_packages", []),
            env_vars=data.get("env_vars", {}),
            metadata=data.get("metadata", {}),
            install_magpie=data.get("install_magpie", True),
            magpie_install_path=data.get("magpie_install_path"),
        )


@dataclass
class GpuSelectionConfig:
    """
    Auto-select idle GPU(s) before launching the benchmark.

    When enabled, Magpie scans the host (rocm-smi / nvidia-smi) for GPUs
    with no compute/KFD processes and at least ``min_free_memory_gb`` of
    free VRAM, then injects ``HIP_VISIBLE_DEVICES`` /
    ``CUDA_VISIBLE_DEVICES`` / ``ROCR_VISIBLE_DEVICES`` into the benchmark
    environment so vLLM/SGLang/Atom only sees the chosen device(s).

    Attributes:
        auto: If True (default), perform the selection. Set to False to
            keep the legacy behaviour where every GPU on the host is
            visible and the framework picks device 0.
        min_free_memory_gb: Reject a GPU whose free VRAM is below this
            threshold. Default 8 GB (any almost-empty GPU is acceptable).
        count: Number of GPUs to select. ``None`` means use ``envs.TP``.
        candidates: Optional whitelist of physical GPU indices to consider,
            as numbered by rocm-smi / amd-smi / nvidia-smi.
    """
    auto: bool = True
    min_free_memory_gb: float = 8.0
    count: Optional[int] = None
    candidates: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "auto": self.auto,
            "min_free_memory_gb": self.min_free_memory_gb,
            "count": self.count,
            "candidates": self.candidates,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GpuSelectionConfig":
        return cls(
            auto=bool(data.get("auto", True)),
            min_free_memory_gb=float(data.get("min_free_memory_gb", 8.0)),
            count=data.get("count"),
            candidates=data.get("candidates"),
        )


@dataclass
class ServerLifecycleConfig:
    """
    Persist a benchmark inference server across multiple local or Docker runs.

    When enabled, ``timeout_seconds`` applies to the client (benchmark serving)
    phase only; server startup is gated by ``server_ready_timeout_s``.
    Server processes are only recycled when ``cleanup`` is True for a run.

    Intended for ``run_mode: local`` or ``run_mode: docker`` with Magpie built-in
    benchmark scripts
    (``vllm_*.sh`` / ``sglang_*.sh`` / ``atom_*.sh``) that honour
    ``MAGPIE_RUN_PHASE``.
    """

    enabled: bool = False
    cleanup: bool = False
    force_reuse: bool = False
    pid_dir: Optional[str] = None
    server_ready_timeout_s: int = 2700

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "cleanup": self.cleanup,
            "force_reuse": self.force_reuse,
            "pid_dir": self.pid_dir,
            "server_ready_timeout_s": self.server_ready_timeout_s,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ServerLifecycleConfig":
        if not data:
            return cls(enabled=False)
        return cls(
            enabled=bool(data.get("enabled", False)),
            cleanup=bool(data.get("cleanup", False)),
            force_reuse=bool(data.get("force_reuse", False)),
            pid_dir=data.get("pid_dir"),
            server_ready_timeout_s=int(data.get("server_ready_timeout_s", 2700)),
        )


@dataclass
class AgentXConfig:
    """Configuration for an InferenceX AgentX trace replay.

    The workload switch is simply ``agentx: enable``; ``docker_image`` and
    ``benchmark_script`` can override pins resolved from InferenceX. ``recipe``
    and ``selector`` are escape hatches for configurations that cannot be
    selected unambiguously from model, framework, precision, GPU, and
    concurrency.
    """

    enabled: bool = True
    mode: str = "canonical"
    recipe: Optional[str] = None
    concurrency: Optional[int] = None
    config_file: Optional[str] = None
    selector: Dict[str, Any] = field(default_factory=dict)
    failed_request_threshold: float = 0.10
    launch_overrides: Optional[Dict[str, Any]] = None
    resolved: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.recipe is not None:
            self.recipe = self.recipe.strip() or None
        if self.concurrency is not None and self.concurrency <= 0:
            raise ValueError("agentx.concurrency must be a positive integer")
        self.mode = self.mode.lower()
        if self.mode not in {"canonical", "fast"}:
            raise ValueError("agentx.mode must be 'canonical' or 'fast'")
        if not 0.0 <= self.failed_request_threshold <= 1.0:
            raise ValueError("agentx.failed_request_threshold must be between 0 and 1")
        if self.launch_overrides is not None:
            self.launch_overrides = validate_overrides(self.launch_overrides)

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "enabled": self.enabled,
            "mode": self.mode,
            "failed_request_threshold": self.failed_request_threshold,
        }
        if self.recipe is not None:
            result["recipe"] = self.recipe
        if self.concurrency is not None:
            result["concurrency"] = self.concurrency
        if self.config_file is not None:
            result["config_file"] = self.config_file
        if self.selector:
            result["selector"] = self.selector
        if self.resolved is not None:
            result["resolved"] = self.resolved
        if self.launch_overrides is not None:
            result["launch_overrides"] = self.launch_overrides
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentXConfig":
        raw_enabled = data.get("enabled", True)
        if isinstance(raw_enabled, str):
            normalized = raw_enabled.strip().lower()
            if normalized in {"true", "enabled", "enable", "yes", "1"}:
                enabled = True
            elif normalized in {"false", "disabled", "disable", "no", "0"}:
                enabled = False
            else:
                raise ValueError("agentx.enabled must be a boolean or enabled/disabled")
        else:
            enabled = bool(raw_enabled)
        return cls(
            enabled=enabled,
            mode=str(data.get("mode", "canonical")),
            recipe=(str(data["recipe"]) if data.get("recipe") else None),
            concurrency=(
                int(data["concurrency"])
                if data.get("concurrency") is not None
                else None
            ),
            config_file=data.get("config_file"),
            selector=dict(data.get("selector") or {}),
            failed_request_threshold=float(data.get("failed_request_threshold", 0.10)),
            launch_overrides=data.get("launch_overrides"),
        )

    @classmethod
    def from_value(cls, value: Any) -> Optional["AgentXConfig"]:
        if value is None or value is False:
            return None
        if value is True:
            return cls(enabled=True)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"", "false", "disabled", "disable", "no", "0"}:
                return None
            if normalized in {"true", "enabled", "enable", "yes", "1"}:
                return cls(enabled=True)
            raise ValueError(
                "agentx string value must be 'enabled'/'enable' or 'disabled'"
            )
        if isinstance(value, dict):
            return cls.from_dict(value)
        if isinstance(value, cls):
            return value
        raise ValueError("agentx must be a boolean, enabled/disabled, or an object")


@dataclass
class BenchmarkConfig:
    """
    Configuration for benchmark mode.

    Attributes:
        framework: Benchmark framework ("vllm", "sglang", or "atom")
        model: Model name or path (e.g., "meta-llama/Llama-2-7b-hf")
        precision: Model precision ("fp8", "fp16", "bf16", "fp4")
        run_mode: Execution mode - "docker" (default), "local", or "ray"
        envs: Environment variables for benchmark (TP, CONC, ISL, OSL, etc.)
        profiler: Profiler configuration
        docker_image: Override automatic image selection
        gpu_arch: GPU architecture (auto-detected if not specified)
        timeout_seconds: Benchmark timeout
        inferencex_path: Path to InferenceX installation
        hf_cache_path: HuggingFace cache directory
        runner_type: Hardware runner type for InferenceX (e.g., "mi300x", "h100")
        server_lifecycle: Optional persisted-server settings (local or Docker)
    """

    framework: str
    model: str
    precision: str = "fp8"

    # Execution mode: "docker", "local", or "ray"
    run_mode: str = "docker"

    # Environment variables for benchmark
    envs: Dict[str, Any] = field(default_factory=dict)

    # Profiler configuration
    profiler: Optional[ProfilerConfig] = None

    # Docker/execution settings
    docker_image: Optional[str] = None
    gpu_arch: Optional[str] = None
    timeout_seconds: float = 3600.0

    # Paths
    # Empty/None triggers auto-resolution in InferenceXManager:
    #   1) $MAGPIE_INFERENCEX_PATH  2) ./InferenceX next to Magpie repo
    #   3) ~/.cache/magpie/InferenceX
    inferencex_ref: Optional[str] = None
    inferencex_path: str = ""
    hf_cache_path: Optional[str] = None

    # Gap analysis
    gap_analysis: GapAnalysisConfig = field(default_factory=GapAnalysisConfig)

    # InferenceX specific
    runner_type: Optional[str] = None
    benchmark_script: Optional[str] = None

    # AgentX is a trace-replay workload on top of vLLM/SGLang/Atom.
    agentx: Optional[AgentXConfig] = None
    
    # GPU auto-selection (skip cards with running processes / low free VRAM)
    gpu_selection: GpuSelectionConfig = field(default_factory=GpuSelectionConfig)

    # Ray remote execution configuration (used when run_mode="ray")
    ray_config: Optional[RayConfig] = None

    # Persist inference server across local or Docker benchmark runs (opt-in).
    server_lifecycle: Optional[ServerLifecycleConfig] = None

    # Run a custom client against the server Magpie starts.
    client_command: str | None = None
    # Run a Python program that manages its own engine and profiling window.
    workload_command: str | list[str] | tuple[str, ...] | None = None

    def __post_init__(self):
        """Validate and set defaults."""
        self.agentx = AgentXConfig.from_value(self.agentx)

        # Normalize framework name
        # ``xdit`` is a server-less (scriptable) diffusion framework: it runs a
        # single-command bench script (no OpenAI server) and reports img/s plus
        # an image-quality gate.
        self.framework = self.framework.lower()
        if self.framework not in ["vllm", "sglang", "atom", "xdit"]:
            raise ValueError(
                f"Unsupported framework: {self.framework}. Use 'vllm', 'sglang', 'atom', or 'xdit'."
            )

        # Validate run_mode
        self.run_mode = self.run_mode.lower()
        if self.run_mode not in ("docker", "local", "ray"):
            raise ValueError(
                f"Unsupported run_mode: {self.run_mode}. Use 'docker', 'local', or 'ray'."
            )

        # ``xdit`` is server-less (scriptable) with no Docker image, so it must
        # run locally. Reject docker/ray here so benchmark_images.yaml stays a
        # pure Docker-image mapping and the scriptable contract is explicit.
        if self.framework == "xdit" and self.run_mode != "local":
            raise ValueError(
                "Framework 'xdit' is server-less (scriptable) and requires "
                f"run_mode='local', got run_mode='{self.run_mode}'."
            )

        if self.workload_command is not None:
            self._check_workload_command()

        if self.client_command is not None:
            if not isinstance(self.client_command, str) or not self.client_command.strip():
                raise ValueError("client_command must be a nonempty shell command")
            if self.is_agentx or self.framework not in {"vllm", "sglang", "atom"}:
                raise ValueError(
                    "client_command is the load of a fixed benchmark on a server Magpie starts "
                    "(framework 'vllm', 'sglang' or 'atom'); it cannot be combined with AgentX"
                )
            if self.effective_benchmark_base_url().strip():
                raise ValueError("client_command runs against the server Magpie starts; BENCHMARK_BASE_URL is unsupported")
            missing = [key for key in ("CONC", "ISL", "OSL") if str(self.envs.get(key, "")).strip() == ""]
            if missing:
                raise ValueError(
                    "client_command needs envs " + ", ".join(missing) + ": the concurrency and the input and "
                    "output tokens per request of your client. Magpie places the profile window from them "
                    "and passes them to the command"
                )
            self.envs.setdefault("RANDOM_RANGE_RATIO", 1)

        # AgentX keeps a default concurrency even when callers provide another
        # environment value such as MODEL_PATH. InferenceX supplies all other
        # deployment-specific values from the selected recipe arm.
        if self.is_agentx:
            fixed_sequence_keys = {"ISL", "OSL", "RANDOM_RANGE_RATIO"}
            ignored_keys = [
                key for key in self.envs if key.upper() in fixed_sequence_keys
            ]
            self.envs = {
                key: value
                for key, value in self.envs.items()
                if key not in ignored_keys
            }
            if ignored_keys:
                logger.warning(
                    "AgentX ignores benchmark.envs %s: request lengths are "
                    "determined by the replay trace; these settings apply only "
                    "to fixed-seq-len benchmarks.",
                    ", ".join(sorted(ignored_keys)),
                )
            self.envs.setdefault("CONC", 32)
        elif not self.envs and self.workload_command is None:
            self.envs = {
                "TP": 1,
                "CONC": 32,
                "ISL": 1024,
                "OSL": 512,
                "RANDOM_RANGE_RATIO": 0.5,
            }

        # Omitted AgentX sections cannot implicitly enable diagnostics.
        if self.profiler is None or isinstance(self.profiler, dict):
            profiler_data = dict(self.profiler or {})
            if self.is_agentx:
                for name in ("torch_profiler", "gpu_monitor"):
                    section = dict(profiler_data.get(name) or {})
                    section.setdefault("enabled", False)
                    profiler_data[name] = section
            self.profiler = ProfilerConfig.from_dict(profiler_data)

        if self.profiler.profilelens.enabled:
            # An AgentX replay may contain multiple independent profiling windows.
            if self.is_agentx:
                raise ValueError(
                    "The ProfileLens kernel report supports the fixed inference benchmark only, not an "
                    "AgentX replay. To run AgentX, remove profiler.profilelens (or set its enabled to "
                    "false): the replay, its torch profiler windows and TraceLens work as before. For a "
                    "kernel report, run the fixed benchmark of the model (a configuration without an "
                    "agentx section) with profiler.profilelens.enabled: true."
                )
            if self.run_mode != "local" or self.framework not in {"vllm", "sglang"}:
                raise ValueError(
                    "ProfileLens requires run_mode='local' and framework 'vllm' or 'sglang'"
                )
            if self.server_lifecycle:
                raise ValueError(
                    "Each profiling pass starts a fresh server. "
                    "server_lifecycle reuse is unsupported"
                )
            if self.effective_benchmark_base_url():
                raise ValueError(
                    "Magpie must start a local server for each pass. "
                    "BENCHMARK_BASE_URL is unsupported"
                )
            self.profiler.torch_profiler.enabled = True
            names = {str(name).upper() for name in self.envs}
            if {"ISL", "OSL"} <= names and "RANDOM_RANGE_RATIO" not in names and self.workload_command is None:
                # Preserve fixed input and output lengths across both passes.
                self.envs["RANDOM_RANGE_RATIO"] = 1

        # Convert gap_analysis dict to GapAnalysisConfig if needed
        if isinstance(self.gap_analysis, dict):
            self.gap_analysis = GapAnalysisConfig.from_dict(self.gap_analysis)

        if self.workload_command is not None:
            self._check_workload_command_needs()

        # Convert gpu_selection dict to GpuSelectionConfig if needed
        if isinstance(self.gpu_selection, dict):
            self.gpu_selection = GpuSelectionConfig.from_dict(self.gpu_selection)

        # Convert ray_config dict to RayConfig if needed
        if isinstance(self.ray_config, dict):
            self.ray_config = RayConfig.from_dict(self.ray_config)

        # Ensure ray_config exists when run_mode is "ray"
        if self.run_mode == "ray" and self.ray_config is None:
            self.ray_config = RayConfig()

        if isinstance(self.server_lifecycle, dict):
            self.server_lifecycle = ServerLifecycleConfig.from_dict(
                self.server_lifecycle
            )

        if self.is_agentx:
            if self.run_mode == "ray":
                raise ValueError(
                    "Magpie AgentX v1 supports run_mode='local' or 'docker'; "
                    "Ray and multi-node execution are not supported yet"
                )
            if self.is_server_lifecycle and (
                not self.server_lifecycle.cleanup or self.server_lifecycle.force_reuse
            ):
                raise ValueError(
                    "AgentX cannot be combined with server_lifecycle reuse: "
                    "set cleanup=true and force_reuse=false for a fresh server per point"
                )
            incompatible = []
            if self.profiler.system_profiler.enabled:
                incompatible.append("system_profiler")
            tracelens = self.profiler.tracelens
            if tracelens.enabled and tracelens.is_inference_mode:
                incompatible.append("tracelens.analysis_mode=inference")
            if self.gap_analysis.enabled:
                incompatible.append("gap_analysis")
            if incompatible:
                raise ValueError(
                    "AgentX v1 does not support Magpie profiling options: "
                    + ", ".join(incompatible)
                )
            if tracelens.enabled and not self.profiler.torch_profiler.enabled:
                raise ValueError(
                    "AgentX TraceLens analysis requires "
                    "profiler.torch_profiler.enabled=true and "
                    "profiler.tracelens.analysis_mode=pytorch"
                )

        if self.is_server_lifecycle:
            if self.run_mode not in {"local", "docker"}:
                raise ValueError(
                    "server_lifecycle.enabled requires run_mode='local' or "
                    "run_mode='docker'. Ray executions cannot reuse a server "
                    "across Magpie invocations."
                )
            if str(self.envs.get("BENCHMARK_BASE_URL", "")).strip():
                raise ValueError(
                    "server_lifecycle cannot be combined with BENCHMARK_BASE_URL. "
                    "The lifecycle owns a local server; use client-only remote "
                    "benchmark mode for an externally managed endpoint."
                )
            lc = self.server_lifecycle
            assert lc is not None
            if self.profiler.torch_profiler.enabled and not lc.cleanup:
                raise ValueError(
                    "server_lifecycle is incompatible with "
                    "profiler.torch_profiler.enabled=true when cleanup=false. "
                    "Disable torch_profiler for reuse runs or set cleanup=true "
                    "so the profiled server terminates with the benchmark."
                )

    def _check_workload_command(self) -> None:
        """Reject server settings when the workload starts its own engine."""
        from .workload_command import words

        words(self.workload_command)
        if not str(self.model or "").strip():
            raise ValueError("workload_command needs benchmark.model to identify the model in the report")
        for option, configured in (
            ("benchmark_script", self.benchmark_script),
            ("client_command", self.client_command is not None),
            ("agentx", self.is_agentx),
            ("server_lifecycle", self.server_lifecycle),
        ):
            if configured:
                raise ValueError(
                    f"workload_command cannot be combined with {option}. "
                    f"The program starts its own engine. Remove {option} to run it."
                )
        if self.effective_benchmark_base_url().strip():
            where = "envs" if any(str(key).upper() == "BENCHMARK_BASE_URL" for key in self.envs) else (
                "the environment Magpie is started in")
            raise ValueError(
                f"workload_command cannot be combined with BENCHMARK_BASE_URL (set in {where}). "
                "Remove BENCHMARK_BASE_URL to run the program with its own engine."
            )

    def _check_workload_command_needs(self) -> None:
        """Check profiler requirements after resolving profiler and gap settings."""
        settings = self.profiler.profilelens
        if not settings.enabled:
            raise ValueError("workload_command requires profiler.profilelens.enabled: true")
        if not settings.original_trace_hooks:
            raise ValueError(
                "workload_command needs profiler.profilelens.original_trace_hooks to identify "
                "the trace files the program exports"
            )
        for name, enabled in (("gap_analysis", self.gap_analysis.enabled),
                              ("profiler.system_profiler", self.profiler.system_profiler.enabled)):
            if enabled:
                raise ValueError(
                    f"workload_command cannot be combined with {name}.enabled. "
                    "This analysis requires a benchmark driven by Magpie."
                )

    def effective_benchmark_base_url(self) -> str:
        """An explicit BENCHMARK_BASE_URL overrides the inherited value, even when empty."""
        value = os.environ.get("BENCHMARK_BASE_URL", "")
        for key, configured in self.envs.items():
            if str(key).upper() == "BENCHMARK_BASE_URL":
                value = str(configured)
        return value

    def get_env_vars(self) -> Dict[str, str]:
        """
        Get environment variables for InferenceX.

        Returns:
            Dictionary of environment variable names to values
        """
        env = {
            "MODEL": self.model,
            "PRECISION": self.precision,
        }

        # Add all envs as environment variables
        for key, value in self.envs.items():
            env[key.upper()] = str(value)

        # Add runner type if specified
        if self.runner_type:
            env["RUNNER_TYPE"] = self.runner_type

        if self.client_command:
            # The benchmark script substitutes this command for the InferenceX client.
            env["MAGPIE_CLIENT_COMMAND"] = self.client_command
            env["MAGPIE_CLIENT_CWD"] = os.getcwd()
            env["MAGPIE_MODEL"] = self.served_model_name

        return env

    @property
    def served_model_name(self) -> str:
        """Return the configured server alias or the original model name."""
        for key in ("EXTRA_VLLM_ARGS", "EXTRA_SGLANG_ARGS", "EXTRA_ATOM_ARGS"):
            parts = str(self.envs.get(key) or "").split()
            for index, part in enumerate(parts):
                if part == "--served-model-name" and index + 1 < len(parts):
                    return parts[index + 1]
                if part.startswith("--served-model-name="):
                    return part.split("=", 1)[1]
        return str(self.model)

    def get_benchmark_script_name(self) -> str:
        """
        Determine the InferenceX benchmark script name.

        Returns:
            Script name like "dsr1_fp8_mi300x.sh"
        """
        if self.benchmark_script:
            return self.benchmark_script

        # Auto-generate based on config
        runner = self.runner_type or "mi300x"
        # Format: {exp_name}_{precision}_{runner}.sh
        # For now, use a generic experiment name
        return f"generic_{self.precision}_{runner}.sh"

    @property
    def is_local(self) -> bool:
        """Check if running in local mode (no Docker)."""
        return self.run_mode == "local"

    @property
    def is_scriptable(self) -> bool:
        """Check if the framework is server-less (scriptable), e.g. xDiT.

        Scriptable runs report an image-quality gate in place of a GSM8K eval,
        so a missing/un-passed gate must fail the benchmark.
        """
        return self.framework in SCRIPTABLE_FRAMEWORKS

    @property
    def is_agentx(self) -> bool:
        """Check whether this is an InferenceX AgentX trace replay."""
        return self.agentx is not None and self.agentx.enabled

    @property
    def scenario(self) -> str:
        """Canonical result/parser scenario name."""
        return "agentx" if self.is_agentx else "fixed-seq-len"

    @property
    def is_ray(self) -> bool:
        """Check if running in Ray remote execution mode."""
        return self.run_mode == "ray"

    @property
    def is_server_lifecycle(self) -> bool:
        """Reuse a shared inference server across local benchmark tasks."""
        return self.server_lifecycle is not None and bool(self.server_lifecycle.enabled)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d: Dict[str, Any] = {
            "framework": self.framework,
            "model": self.model,
            "precision": self.precision,
            "run_mode": self.run_mode,
            "envs": self.envs,
            "profiler": self.profiler.to_dict(),
            "gap_analysis": self.gap_analysis.to_dict(),
            "docker_image": self.docker_image,
            "gpu_arch": self.gpu_arch,
            "timeout_seconds": self.timeout_seconds,
            "inferencex_path": self.inferencex_path,
            "inferencex_ref": self.inferencex_ref,
            "hf_cache_path": self.hf_cache_path,
            "runner_type": self.runner_type,
            "benchmark_script": self.benchmark_script,
            "gpu_selection": self.gpu_selection.to_dict(),
        }
        if self.client_command is not None:
            d["client_command"] = self.client_command
        if self.workload_command is not None:
            d["workload_command"] = self.workload_command
        if self.ray_config is not None:
            d["ray_config"] = self.ray_config.to_dict()
        if self.server_lifecycle is not None:
            d["server_lifecycle"] = self.server_lifecycle.to_dict()
        if self.agentx is not None:
            d["agentx"] = self.agentx.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkConfig":
        """Create from dictionary."""
        agentx_data = data.get("agentx")
        legacy_scenario = data.get("scenario")
        if agentx_data is None and isinstance(legacy_scenario, dict):
            if str(legacy_scenario.get("type", "")).lower() in {
                "agentx",
                "agentic-coding",
            }:
                agentx_data = legacy_scenario
        agentx = AgentXConfig.from_value(agentx_data)

        profiler = data.get("profiler")

        gap_data = data.get("gap_analysis", {})
        gap_analysis = (
            GapAnalysisConfig.from_dict(gap_data) if gap_data else GapAnalysisConfig()
        )

        ray_data = data.get("ray_config")
        ray_config = RayConfig.from_dict(ray_data) if ray_data else None

        sl_raw = data.get("server_lifecycle")
        server_lifecycle = (
            ServerLifecycleConfig.from_dict(sl_raw)
            if isinstance(sl_raw, dict)
            else (sl_raw if isinstance(sl_raw, ServerLifecycleConfig) else None)
        )
        sweep_matrix = data.get("sweep_matrix")
        cases_forbidden = isinstance(sweep_matrix, dict) and bool(
            sweep_matrix.get("cases")
        )
        if server_lifecycle and server_lifecycle.enabled and cases_forbidden:
            raise ValueError(
                "server_lifecycle cannot be combined with sweep_matrix "
                "(non-empty sweep_matrix.cases)."
            )

        return cls(
            framework=data.get("framework", "sglang"),
            model=data.get("model", ""),
            precision=data.get("precision", "fp8"),
            run_mode=data.get("run_mode", "docker"),
            envs=data.get("envs", {}),
            profiler=profiler,
            gap_analysis=gap_analysis,
            docker_image=data.get("docker_image"),
            gpu_arch=data.get("gpu_arch"),
            timeout_seconds=data.get("timeout_seconds", 3600.0),
            inferencex_ref=data.get("inferencex_ref"),
            inferencex_path=(
                data.get("inferencex_path")
                or data.get("inferencemax_path")
                or ""
            ),
            hf_cache_path=data.get("hf_cache_path"),
            runner_type=data.get("runner_type"),
            benchmark_script=data.get("benchmark_script"),
            client_command=data.get("client_command"),
            agentx=agentx,
            gpu_selection=GpuSelectionConfig.from_dict(data.get("gpu_selection") or {}),
            ray_config=ray_config,
            server_lifecycle=server_lifecycle,
            workload_command=data.get("workload_command"),
        )
