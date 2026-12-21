---
myst:
    html_meta:
        "description": "Run framework-level benchmarks for vLLM, SGLang, and Atom with Magpie. Covers Docker and local run modes, TraceLens analysis, gap analysis, and GPU selection."
        "keywords": "Magpie, benchmark, vLLM, SGLang, Atom, TraceLens, gap analysis, ROCm, AMD Instinct, GPU, LLM inference"
---

# Benchmark frameworks with Magpie

Magpie's benchmark mode runs end-to-end performance tests against LLM inference frameworks—vLLM, SGLang, and Atom—and collects throughput and latency metrics in a structured JSON report. Benchmarks can run inside a Docker container, directly on the host, or on a remote Ray cluster, and optionally capture torch profiler traces for deeper analysis with TraceLens and gap analysis. 

TraceLens is an AMD tool for visualizing profiler traces; it installs automatically on first use, but can also be installed manually—see [TraceLens installation](../../reference/troubleshooting.md#benchmarking-mode) if the auto-install fails. 

Magpie uses [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) as its benchmarking backend; InferenceX is a collection of benchmark scripts for LLM inference frameworks and is cloned automatically on first run at commit `408c015be4b22d14c69518643609669405507077`. Existing user checkouts are preserved. Both the older repository layout and the new `inferencex-e2e/` layout are supported. Use this mode to measure inference performance on AMD Instinct™ GPUs or the Radeon 8060S (`gfx1151`) and identify the GPU kernels that dominate runtime.

Review these topics for more information:

- [Magpie benchmarking mode architecture](../../conceptual/benchmarking-architecture.md): how the benchmark pipeline is designed and how the components interact
- [Magpie benchmark mode configuration](../../reference/benchmark-config.md): full YAML schema with all available options and defaults
- [Magpie troubleshooting](../../reference/troubleshooting.md): solutions for common benchmark errors

```{toctree}
:maxdepth: 1
:hidden:

automatic-gpu
persistent-server-reuse
profiling-options
```

## Quick start

### Before you begin

- **Magpie installed**: see [Install Magpie](../../install/install.md).
- **Docker installed and running**: benchmark mode defaults to `run_mode: docker`. Verify with `docker info`.
- **ROCm-compatible GPU with sufficient VRAM**: the example configs target AMD Instinct™ GPUs (MI300X/MI355X). DeepSeek-R1 requires 8 GPUs at fp8; smaller models need less. Magpie [selects idle GPUs automatically](automatic-gpu.md).
- **HuggingFace token**: required for gated models. Set `HF_TOKEN` in your environment before running.
- **InferenceX**: cloned automatically on first run; no manual install needed.

In local mode, including on Ray workers, Magpie cleans up processes it launched
that retain its per-launch ownership marker. Processes with similar command lines
are unaffected. This cleanup uses Linux pidfds. A persistent server can stay
running when `server_lifecycle.cleanup` is false.

### Commands

The following commands cover the most common benchmark invocations. Examples use `python -m Magpie`; the `magpie` CLI entrypoint is equivalent—see [Install Magpie](../../install/install.md) for details.

```bash
# Basic vLLM benchmark (paths are under examples/benchmarks/)
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_vllm_dsr1.yaml

# vLLM with TraceLens analysis
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_vllm_tracelens.yaml

# vLLM with gap analysis (kernel bottleneck report)
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_vllm_kimi_k2.yaml

# Standalone gap analysis on existing traces
python -m Magpie benchmark --trace-dir results/benchmark_vllm_<timestamp>/

# SGLang benchmark
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_sglang_dsr1.yaml

# AgentX trace replay with a Magpie-managed server and InferenceX client
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_sglang_deepseek_v4_pro_fp4_mi355x_agentx.yaml

# Ad-hoc CLI without a YAML file (framework + model; optional torch profiler)
python -m Magpie benchmark vllm --model deepseek-ai/DeepSeek-R1-0528 --torch-profiler

# The equivalent one-shot AgentX CLI (assets remain explicitly pinned)
python -m Magpie benchmark sglang --model deepseek-ai/DeepSeek-V4-Pro-0813 --precision fp4 --agentx --tp 8 --concurrency 32 \
  --docker-image lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260926
```

For AgentX, `agentx: enable` selects trace replay. With the pinned checkout,
Magpie resolves a single-node YAML recipe, preserves its serving options and
golden acceptance settings, starts a fresh server, waits for health, and invokes
InferenceX's `benchmarks/srt_agentic.sh` client. The upstream client handles
warmup, replay, aggregation, and its measurement gates. Magpie cleans up the
server after each point, including failed runs. No Slurm deployment is required.

`inferencex_path` accepts the repository root or its `inferencex-e2e/` project
root. Older checkouts retain their existing launcher path and require an
explicit `benchmark_script` when no launcher manifest is available. An
existing checkout is never automatically reset to Magpie's default commit.
Ordinary benchmarks also support both client locations; the packaged client
runs as `python -m infx.bench_serving.benchmark_serving`. Its isolated Python
3.12 environment does not replace the serving framework's interpreter.

For candidate measurements, use `agentx.launch_overrides` to pass literal
server arguments, environment settings, and source hashes. Magpie records
verified launch evidence even without overrides on the managed path; see
[the launch contract](../../reference/benchmark-config.md#verified-server-launch-overrides).

AgentX gets input lengths and target output lengths from the trace dataset.
Omit `ISL`, `OSL`, and `RANDOM_RANGE_RATIO` from YAML and `--input-len` /
`--output-len` from the AgentX CLI; Magpie warns and discards these options
when supplied. Request concurrency remains configurable through `envs.CONC`
or `--concurrency`, with a default of 32.

AgentX's `aiperf profile` command measures the replay workload; it is not a
PyTorch profiler. To capture framework traces during replay, explicitly enable
`profiler.torch_profiler`; see [AgentX diagnostics](profiling-options.md#agentx-diagnostic-traces).
These runs are marked `benchmark_valid: false` and `publishable: false` and
cannot be used for candidate KEEP decisions. GPU execution of this diagnostic
path has not yet been validated.

### Radeon 8060S / Strix Halo images

For `gfx1151`, vLLM automatically selects `vllm/vllm-openai-rocm:v0.23.0`
and the `vllm_radeon8060s.sh` runner. Both Radeon runners accept a
semicolon-separated `PYTORCH_ROCM_ARCH` list containing `gfx1151` without
rewriting it. This variable describes build targets, not runtime GPU dispatch;
the runners continue to unset `HSA_OVERRIDE_GFX_VERSION`.

SGLang has no default upstream `gfx1151` image in `benchmark_images.yaml`.
Supply a compatible custom image with `--docker-image` (or `docker_image` in
the benchmark YAML), or use `run_mode: local` with a qualified installation.
The `sglang_radeon8060s.sh` runner uses Triton attention with CUDA graphs
disabled and AITER disabled; the MI30x/MI35x image mappings are not a gfx1151 fallback.
See the [compatibility matrix](../../reference/compatibility-matrix.md) for
the scope of the original custom-build qualification.

### Radeon PRO W7900 images

A `gfx1100` GPU uses the `gfx11` runner (`vllm_gfx11.sh`) and the same
`rocm/vllm` image as the R9700 (ROCm 10.0.0, vLLM 0.27). Only the Radeon PRO
W7900 is validated; on any other `gfx1100` board, such as a W7800 or an
RX 7900, Magpie logs a warning and runs anyway. SGLang and Atom are not
supported on the `gfx11` runner.

## Output structure

A successful benchmark run creates a timestamped workspace directory with the following layout.

```
results/benchmark_vllm_<timestamp>/
├── benchmark_report.json      # Main benchmark results
├── accuracy_report.json       # Stable accuracy summary (when enabled)
├── summary.txt                # Human-readable summary
├── config.yaml                # Snapshot of benchmark configuration
├── container_stdout.log       # Container stdout
├── container_stderr.log       # Container stderr
├── inferencex_result.json     # Raw InferenceX performance output
├── lm_eval/                   # Accuracy artifacts (when RUN_EVAL=true)
│   ├── results_*.json         # Raw lm-eval result
│   └── meta_env.json          # Evaluation environment metadata
├── torch_trace/               # Raw torch profiler traces
│   ├── *-rank-0.*.pt.trace.json.gz
│   ├── *-rank-1.*.pt.trace.json.gz
│   └── ...
├── gap_analysis/              # Gap analysis output (if enabled)
│   ├── gap_analysis.csv       # Merged kernel stats across all ranks
│   ├── gap_analysis_rank0.csv # Per-rank kernel stats
│   ├── gap_analysis_rank1.csv
│   └── ...
├── tracelens/                 # TraceLens inference reports (if enabled)
│   ├── prefilldecode/         # Full TraceLens CSVs for mixed prefill+decode
│   ├── decode_only/           # Full TraceLens CSVs for decode
│   ├── prefill_only/          # Full TraceLens CSVs for prefill, when available
│   ├── prefilldecode_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv
│   ├── decode_only_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv
│   └── prefill_only_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv
├── tracelens_rank0_csvs/      # Legacy/direct PyTorch single-rank report
└── tracelens_collective_csvs/ # Legacy/direct PyTorch multi-rank collective report
```

`accuracy_report.json` provides the selected task, metric, score,
effective sample count, and the path to the retained raw lm-eval result. It
reports evaluation execution status only; acceptance thresholds remain the
responsibility of the downstream qualification gate.

For TraceLens inference runs, the
`*_ISL*_OSL*_CONC*_kernel_roofline_simple.csv` files are the fastest starting
point for review. Each file covers one inference stage, encodes the benchmark
`ISL`, `OSL`, and `CONC` values in the filename, keeps the most important
roofline and timing columns, and includes both a compact `param_signature` and
machine-readable `params_json` for matched TraceLens `param:*` metadata.

## Benchmark report

The primary summary file is **`benchmark_report.json`**, written to the run workspace directory. It aggregates throughput, latency, and optional `gap_analysis` and `tracelens_analysis` sections. A typical shape (abbreviated, with `...` marking elided values):

```text
{
  "success": true,
  "framework": "vllm",
  "model": "amd/Kimi-K2-Thinking-MXFP4",
  "throughput": {
    "request_throughput": 0.16,
    "output_throughput": 1.13,
    "total_token_throughput": 1192.76,
    "completed_requests": 40
  },
  "latency": {
    "ttft": { "mean_ms": 1185.44, "p99_ms": 1969.59 },
    "tpot": { "mean_ms": 131.09, "p99_ms": 282.21 }
  },
  "gap_analysis": {
    "config": { "trace_start_pct": 50, "trace_end_pct": 80, "categories": ["kernel", "gpu"] },
    "csv_path": "results/.../gap_analysis/gap_analysis.csv",
    "top_kernels": [
      { "name": "rcclGenericKernel<...>", "calls": 19620, "self_cuda_total_us": 28999961.95, "pct_total": 44.0 },
      { "name": "kernel_moe_mxgemm_2lds<...>", "calls": 9360, "self_cuda_total_us": 12495324.68, "pct_total": 18.9 }
    ]
  },
  "tracelens_analysis": { "output_files": [...] }
}
```

## Related topics

See the following pages for related concepts, configuration, and reference material.

- [Automatic GPU selection in Magpie's benchmark mode](automatic-gpu.md): how Magpie picks idle GPUs before launching and how to override or disable selection
- [Persistent server reuse](persistent-server-reuse.md): keep a local process or
  Docker server container alive across runs to avoid model reload overhead
- [Profiling options](profiling-options.md) for Torch traces, TraceLens, ProfileLens, and gap analysis
- [Kernel report with ProfileLens](profilelens.md) for vLLM and SGLang workloads
- [Analyze and compare kernels with Magpie](../analyze-compare.md): kernel evaluation modes independent of benchmark mode
- [Run Magpie on a Ray cluster](../ray.md): optional remote benchmark scheduling
