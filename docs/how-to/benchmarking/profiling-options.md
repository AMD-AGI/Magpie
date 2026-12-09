---
myst:
    html_meta:
        "description": "Configure Magpie's profiling backends for benchmark mode: torch profiler for trace capture, TraceLens for inference analysis, and gap analysis for kernel bottleneck reporting."
        "keywords": "Magpie, profiling, torch profiler, TraceLens, gap analysis, benchmark, ROCm, vLLM, SGLang, kernel bottleneck"
---

# Profiling options in Magpie's benchmark mode

Magpie supports three profiling backends that can be enabled independently and combined in a single benchmark run: the torch profiler captures per-rank JSON traces, TraceLens runs inference-aware analysis on those traces to produce prefill/decode performance reports, and gap analysis aggregates kernel durations from the traces to identify the operations that dominate runtime. Each backend is configured under the `profiler:` key in your benchmark YAML and writes its output to a dedicated subdirectory in the benchmark workspace. Enable only the backends you need — torch profiler is a prerequisite for both TraceLens and gap analysis, but TraceLens and gap analysis are independent of each other.

```{note}
Profiling is an optional feature of Magpie's benchmark mode. For a full overview
of benchmark mode, including run modes, configuration, and output structure, see
[Benchmark frameworks with Magpie](benchmark.md).
```

## Torch profiler

When `torch_profiler.enabled: true`, Magpie takes the following actions.

- Sets `VLLM_TORCH_PROFILER_DIR` automatically
- Generates JSON trace files for each GPU rank
- Traces saved to: `results/benchmark_<framework>_<timestamp>/torch_trace/`

### AgentX diagnostic traces

Managed AgentX supports a separate diagnostic run that captures the real replay
workload. It requires a framework image with the profiling endpoint supported
by Magpie; GPU execution of this path has not yet been validated.
SGLang must support `num_steps` on `/start_profile`; vLLM must support
`--profiler-config` with `max_iterations` and `ignore_frontend`.

```yaml
benchmark:
  # Keep the model, image, and concurrency from your AgentX configuration.
  agentx: enable
  profiler:
    torch_profiler:
      enabled: true
      num_steps: 20
      num_profiles: 3
      interval_seconds: 200
      start_seconds: 0
      detailed_annotations: false
      capture_timeout_seconds: 300
      flush_timeout_seconds: 1800
    tracelens:
      enabled: true
      analysis_mode: pytorch
      auto_patch_runtime: false
```

Magpie waits until AIPerf enters its profiling (measurement) phase, then waits
`start_seconds` from that phase's start before requesting the first bounded
framework capture. Warmup is excluded from this delay. For one capture midway
through the default canonical replay, use `num_profiles: 1` and
`start_seconds: 1800`. The default start offset is zero; it must be finite,
non-negative, and strictly less than the actual measurement duration. An offset
with no capture window is rejected, and a replay ending before the first capture
fails explicitly. The framework stops after `num_steps`; Magpie waits for all
rank traces to finish. When `num_profiles` is greater than one, it then waits
`interval_seconds` before the next capture, using the same server and replay
client. Captures do not overlap. The interval begins after trace flushing;
`interval_seconds: 0` starts the next capture immediately. The defaults are one
capture and a 200-second interval. The two deadlines cover capture
startup through the first trace appearing, then complete trace flushing across
all ranks. `num_steps` counts server execution iterations, not requests, tokens,
or agent turns. These settings apply only to AgentX diagnostics.

A request for one capture writes its traces and `capture.json` directly under
`torch_trace/<capture_id>/`. A request for multiple captures uses `profile_001/`,
`profile_002/`, and so on within that directory, even if the available time
reduces it to one capture. Each has its own traces and `capture.json`.
The root `capture.json` records the requested, planned, effective, and completed
counts, the duration and theoretical maximum, any stop reason, the individual
`profiles`, and validated trace files. Each successful capture also includes
`rank_trace_files`, mapping global rank strings to validated trace paths, using
trace metadata for combined TP/EP layouts. Startup graph traces are excluded
from those measurement files. For repeated captures they are retained once
under the same capture ID, with relative links from each capture directory for
TraceLens; they are never shared across runs.

For direct CLI use:

```bash
python -m Magpie benchmark sglang --model MODEL --agentx \
  --torch-profiler --torch-profiler-steps 20 \
  --torch-profiler-count 3 --torch-profiler-interval 200 \
  --torch-profiler-start-seconds 30
```

With `--benchmark-config`, the entire profiler configuration comes from YAML;
these CLI profiler flags do not override it. The MCP `benchmark` tool
accepts `torch_profiler=true`, `torch_profiler_steps=20`,
`torch_profiler_count=3`, `torch_profiler_interval_seconds=200`,
`torch_profiler_start_seconds=30`, and
`torch_profiler_detailed_annotations=false`. These settings alone do not enable
AgentX profiling.

Ordinary torch traces and PyTorch TraceLens reports work with
`detailed_annotations: false` (the default). Enhanced shape and roofline
diagnostics require a framework runtime instrumented for those annotations.
Opt in with `detailed_annotations: true` or
`--torch-profiler-detailed-annotations`. Before launch, Magpie asks TraceLens's
`tracelens_patch`, run with the server's own Python interpreter, which
capabilities the runtime has. It reads the receipt of an image TraceLens has
patched, runs `apply` for a runtime Magpie patches itself, or runs `detect`.
Magpie turns on the capabilities listed in `profiler.tracelens.capabilities`
that TraceLens reports available; each comes with the server arguments,
environment variables, vLLM `--profiler-config` fields, or SGLang
`/start_profile` fields that enable it. Magpie does not read framework versions.
A local run with `auto_patch_runtime` off and no `capabilities` listed does not
use TraceLens or need a checkout: Magpie's own check turns on the installed
framework's stock options, as described under TraceLens analysis below.
With `detailed_annotations: true`, the run fails before launch when TraceLens
reports `detailed_annotations` unavailable. Other requested capabilities that
are unavailable are listed in the launch evidence and capture manifests.
Magpie does not patch the pinned InferenceX checkout; supply an image that
TraceLens has patched, or a local runtime, before enabling this option.

Arguments and environment variables already present in the server launch keep
their configured values. Magpie keeps ownership of the capture window, step
count, and trace output directories. Enhanced annotation support does not by
itself prove that a trace contains every shape needed for roofline analysis;
downstream analysis must still validate its inputs.

For repeated captures, the benchmark report records each kernel summary in
`agentx_metrics.profile_analyses`; its top-level `kernel_summary` and
`top_bottlenecks` describe the last capture, without merging the capture windows.
TraceLens can analyze the completed traces through its `pytorch` mode. Repeated
captures have separate output directories under the benchmark workspace:
`profile_001/`, `profile_002/`, and so on. Their results are grouped in
`tracelens_analysis.profiles`. The
`inference` mode is unavailable for AgentX because it preprocesses and modifies
the pinned InferenceX checkout. System profiling and gap analysis remain
unsupported, as does torch capture through legacy AgentX shell launchers.

Magpie automatically limits an oversized capture request to the replay's
measurement duration. For a positive interval, the theoretical maximum is
`ceil((duration - start_seconds) / interval_seconds)`: the first capture can
start at the configured offset,
and every capture must start strictly before measurement ends. With the default
200-second interval, canonical replay's default 3,600 seconds allows at most
18 starts; fast replay's 1,200 seconds allows at most 6. These are upper bounds,
not guaranteed counts, because capture and trace flushing also take time.
With `interval_seconds: 0`, there is no finite static upper bound
(`max_profiles: null`); the requested count and remaining runtime still limit
the captures.

Magpie reduces the remaining count when there is no time for the next interval
or measurement ends naturally. A series with completed valid captures can
therefore succeed with fewer captures than requested. Real capture, trace
flushing, server, or client errors still fail the run. The manifest preserves
the original `requested_profiles`, records the static `max_profiles` and
`planned_profiles`, and reports the final `effective_profiles`,
`completed_profiles`, `measurement_duration_seconds`, and `stop_reason`.

Magpie allows at least 7,200 seconds for the canonical client process and
2,400 seconds for fast mode, preserving a larger `timeout_seconds` if supplied.
Server readiness has a separate timeout. Increasing the client timeout does
not extend the replay's traffic duration; this feature does not add a duration
override. The count calculation uses the actual AIPerf measurement duration,
not the client timeout. Magpie preserves completed traces and does not restart
the client or extend replay automatically.
Once the effective captures finish, Magpie stops requesting profiles and lets
AIPerf continue its original measurement until it ends normally.

Profiling changes runtime performance. Every such AgentX run has
`benchmark_valid: false` and `publishable: false`, including a successful
capture. It is not a baseline or a candidate KEEP result; rerun without profiling
to measure an optimization. The ordinary AgentX example remains unprofiled.

```bash
python -m Magpie benchmark --benchmark-config examples/benchmarks/benchmark_sglang_deepseek_v4_pro_fp4_mi355x_agentx_profile.yaml
```

## TraceLens analysis

TraceLens provides automated analysis of torch profiler traces:

| Command | Description | Output |
|---------|-------------|--------|
| `TraceLens_`<br>`split_trace` | Split vLLM/SGLang inference traces into phase windows | `torch_trace/trace_split/` |
| `TraceLens_`<br>`generate_perf`<br>`_report_pytorch`<br>`_inference` | Inference-aware prefill/decode reports and compact roofline summaries | `tracelens/` |
| `TraceLens_`<br>`generate_perf`<br>`_report_pytorch` | Single-rank performance report | `tracelens_rank0_csvs/` |
| `TraceLens_`<br>`generate_multi`<br>`_rank_collective`<br>`_report_pytorch` | Multi-rank collective analysis | `tracelens_collective_csvs/` |

`analysis_mode` defaults to `inference`, which is the recommended mode for
vLLM/SGLang benchmarks. It automatically enables the torch profiler, patches the
needed InferenceX profiling helpers for the run, splits the rank-0 trace, and
runs reports for all inference stages. Use `analysis_mode: pytorch` to keep the
legacy direct PyTorch report flow.

`auto_patch_runtime` defaults to `true` for Docker runs and `false` for local
runs, where Magpie uses the framework you installed as it is. For Docker, Magpie
builds one derived image per base image, TraceLens commit, and framework. The
build runs TraceLens's `tracelens_patch apply` inside the image; TraceLens
decides whether the installed framework needs a patch set, applies it when it
does, adds its tools, and installs the TraceLens CLI for post-processing. Its
receipt, `/opt/tracelens/receipt.json`, records the patch status and the
capabilities the patched runtime has. The derived image is tagged locally as
`magpie-tracelens-<framework>:<digest>`, or `runtime_patch_image_tag` if set,
and reused on later runs. Before reusing an image, Magpie checks its labels
(TraceLens commit, framework and base image) and its receipt, and rebuilds it if
either does not match, for example an image an older Magpie left under a custom
tag. With `auto_patch_runtime: false`, the configured image is used unchanged.

Before each run, Magpie reads that receipt from the image. For a local run with
`auto_patch_runtime: true`, Magpie runs `tracelens_patch apply` in copy mode,
which mirrors the installed framework into `<workspace>/tracelens/site` and
patches the mirror, then launches the server with that site first on
`PYTHONPATH`. The installed packages are not modified.

Without patching, Magpie uses `tracelens_patch detect`, which reports what the
runtime already has without patching, and turns on the capabilities you list in
`capabilities`. With nothing listed, a Docker run turns on the ones the stock
framework provides (`source: upstream`); TraceLens tools such as the shape
profiler load only when you list them.

A local run with nothing listed keeps the profiling options local runs have
always had: `detailed_annotations`, `graph_capture_trace`, `record_shapes` and
`with_stack` (`detailed_annotations`, `record_shapes` and `trace_markers` for
ATOM), each only if the installed framework has it. Magpie checks this itself
by reading the installed framework's source with the server's Python. It needs
no TraceLens checkout, runs nothing from TraceLens, and writes its result to
`<workspace>/tracelens/stock.json`. `kernel_shapes` and patching stay opt-in.
Listing `capabilities` replaces this default; `capabilities: []` turns nothing
on. SGLang's `--enable-shape-discovery-for-cuda-graph-profile`, which local
runs used to add when the installed SGLang had it, is no longer added; list
`kernel_shapes` for kernel shapes.

On a local run, TraceLens's tool and Magpie's check run with the environment
the server gets, including `benchmark.envs` with names in upper case, so a
framework found through `benchmark.envs.PYTHONPATH` is detected.

Listing a capability does not patch the framework; it is turned on only if the
installed framework already has it. `kernel_shapes` loads TraceLens's shape
profiler into the server.

TraceLens reports each capability as available, with how to turn it on, or
unavailable, with why. Magpie turns on the ones listed in `capabilities`
(default when patching: `detailed_annotations`, `graph_capture_trace`,
`record_shapes`, `with_stack`, `kernel_shapes`, `trace_markers`); names a
framework does not define are skipped. Server flags go into the server's
arguments. Environment variables and `PYTHONPATH` entries go only to the
server process: Magpie's benchmark scripts receive them as
`MAGPIE_SERVER_ENV_<NAME>`, so the benchmark client and the rest of the script
are unchanged. Custom scripts get them in their whole environment instead.
The `MAGPIE_SERVER_ENV_` and `MAGPIE_SERVER_UNSET_` prefixes are reserved for
this. `MAGPIE_SERVER_UNSET_<NAME>=1` keeps `NAME` out of the server's
environment. A script or tool that adds to the server's environment sets more
`MAGPIE_SERVER_ENV_<NAME>` variables, or calls
`magpie_server_env_prepend NAME VALUE` for path lists such as `PYTHONPATH`, and
then `magpie_server_env`, both from `magpie_bench_common.sh`. A second `env`
prefix on the server's launch line would replace those values instead.

TraceLens's output is written to `<workspace>/tracelens/patch.json`. The
benchmark report's `tracelens_analysis.preprocess` records what was enabled and
the layer TraceLens asked for (`tracelens`), and the environment Magpie gave the
server (`server_env`). Set `require_ready: true` to fail the run when a
requested capability is unavailable; otherwise Magpie warns and continues.
AgentX profiling checks `require_ready` too, before it starts the server. When
AgentX `launch_overrides` set `PYTHONPATH`, the TraceLens entries go in front of
the override, and the launch evidence records the final value
(`prepended_env`).

If no TraceLens source path is configured, Magpie keeps a clone at
`$XDG_CACHE_HOME/magpie/TraceLens` (or `~/.cache/magpie/TraceLens`) and
fetches `profiler.tracelens.tracelens_ref` (default `main`) into it before use.
Each fetched commit gets its own checkout under `TraceLens-commits/<commit>`
next to the clone, so switching refs never changes a checkout already in use.
Without network access, Magpie reuses the commit last fetched for that ref.
It does not scan other local directories for TraceLens. Set
`profiler.tracelens.tracelens_repo_path` or `TRACELENS_REPO_PATH` to use a
specific checkout instead. A checkout without `tracelens_patch/` is reported as
an error and does not fall back to the cache. Local changes in an explicit
checkout produce a new image tag.

To install an optional local TraceLens extension in the derived image, set
`extension_wheel_path`:

```yaml
profiler:
  tracelens:
    enabled: true
    auto_patch_runtime: true
    extension_wheel_path: /secure/path/to/TraceLens_extension.whl
```

Magpie infers the extension's import module from its wheel layout, installs the
wheel with `--no-deps` as a final image layer, and adds the module to
`TL_EXTENSION`. The wheel SHA-256 is included in the derived image tag, so a
changed wheel creates a new image instead of silently reusing an older one.
The wheel remains in a temporary Docker build context and is not copied into
the public TraceLens checkout. This option also works when `docker_image`
already names a TraceLens-ready image.

For `run_mode: docker`, TraceLens inference post-processing also runs inside the
resolved runtime image after the benchmark container exits. The post-processing
container is CPU-only, mounts the benchmark workspace at `/workspace`, and writes
CSV outputs under `tracelens/`. Host Python only needs Docker; it does not need
the TraceLens CLI on `PATH`.

`analysis_stages` defaults to `all`:

```yaml
profiler:
  tracelens:
    enabled: true
    analysis_stages: all
```

To run only selected stages:

```yaml
profiler:
  tracelens:
    enabled: true
    analysis_stages: [prefill, decode]
```

Supported stage names are `prefilldecode` (alias: `mixed`), `prefill`, and
`decode`. Magpie infers a candidate TraceLens architecture from the benchmark
runner (for example, `mi355x` maps to `MI355X`) and asks the TraceLens
installation used for post-processing whether that platform is supported. It
passes `--gpu_arch_platform` only when the candidate appears in TraceLens'
`list_platforms()` result. This check runs with `TL_EXTENSION`, so platforms
provided by an extension wheel are included. If the platform is unavailable,
Magpie logs a warning and continues without architecture-specific roofline
data. An explicit `tracelens.gpu_arch_config` takes priority and is passed as
`--gpu_arch_json_path`.

For vLLM, Magpie adds the profiler-config fields TraceLens asks for (detailed
trace annotation and graph capture where the build supports them), along with
the computed steady-state `delay_iterations` and `max_iterations`. Graph-capture
traces are written to `torch_trace/capture_traces/`. It also adds
`--profiler-config.torch_profiler_dump_cuda_time_total False`, which skips the
per-kernel totals table that vLLM builds in each worker when the profiler stops;
set the flag to `True` in `EXTRA_VLLM_ARGS` to keep the table.

For SGLang, the server arguments (such as `--enable-profile-cuda-graph`), the
`SGLANG_PROFILE_*` environment, and the `/start_profile` fields come from
TraceLens. Magpie adds the request fields to the InferenceX client's profile
request next to its own `start_step` and `num_steps`.

For ATOM, TraceLens supplies `ATOM_PROFILER_MORE=1`, `--mark-trace`, and
`ATOM_ENABLE_DETAILED_ANNOTATION` on builds that support it. ATOM writes one
trace per rank, so traces and graph captures land under
`torch_trace/rank_<N>/` and `torch_trace/rank_<N>/capture_traces/` rather than at
the top level; analysis uses rank 0. ATOM runs through its own runner script,
which already defaults `--num-prompts` to `CONC * 10`, so Magpie does not patch
the InferenceX `benchmark_lib.sh` for it.

Each TraceLens inference postprocess command uses `cli_timeout_seconds`, which
defaults to `1800`. Increase it for long-output runs where splitting the full
decode trace can take longer:

```yaml
profiler:
  tracelens:
    enabled: true
    cli_timeout_seconds: 2400
```

To enable an internal TraceLens extension, set `TL_EXTENSION` either in the
shell environment or under benchmark envs. Magpie does not interpret the value;
it only passes the variable through to the benchmark and TraceLens
post-processing commands:

```yaml
benchmark:
  envs:
    TL_EXTENSION: "TraceLens_NDA"
```

### TraceLens output files

TraceLens writes results into the following directories under the benchmark workspace.

**Inference reports (`tracelens/`):**
- `prefilldecode/` - Mixed prefill+decode phase report
- `decode_only/` - Pure decode phase report
- `prefill_only/` - Pure prefill phase report
- `prefilldecode_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv` - Compact roofline summary for the mixed phase
- `decode_only_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv` - Compact roofline summary for decode
- `prefill_only_ISL1024_OSL1024_CONC64_kernel_roofline_simple.csv` - Compact roofline summary for prefill, when a prefill trace is available

TraceLens inference mode runs this post-processing flow:

1. Capture torch profiler traces during the benchmark run.
2. Split the rank-0 trace into representative inference phase windows under `torch_trace/trace_split/`.
3. Run TraceLens perf reports for the configured `analysis_stages`.
4. Write the full TraceLens CSV set into one subdirectory per stage.
5. Write one stage-level `*_ISL*_OSL*_CONC*_kernel_roofline_simple.csv` file in the `tracelens/` root.

The simple roofline files are intended as the first file to open when reviewing
TraceLens output. They keep the most useful roofline and timing columns from
`unified_perf_summary.csv` and add matched `param:*` metadata from the
category-specific TraceLens CSVs. The stage and benchmark `ISL`, `OSL`, and
`CONC` values are encoded in the filename, so the CSV itself does not include a
`stage` column.

Simple roofline columns:

| Column | Meaning |
|--------|---------|
| `source_category` | TraceLens op category, such as `GEMM`, `MoE_unfused`, or `InferenceAttention` |
| `op_name` | Operation or pseudo-op name |
| `param_signature` | Human-readable parameter summary from category CSV `param:*` columns |
| `operation_count` | Number of operation instances aggregated into this row |
| `num_kernels` | Number of GPU kernels associated with the matched category row, when available |
| `kernel_time_ms_sum` | Total kernel time for the row, converted from microseconds to milliseconds |
| `time_pct` | Percent of total kernel time in the current stage |
| `kernel_time_us_mean` | Mean kernel time per operation instance, in microseconds |
| `gflops` | Estimated operation work in GFLOPs |
| `data_moved_mb` | Estimated data movement in MB |
| `arithmetic_intensity_flops_per_byte` | Arithmetic intensity, the roofline x-axis |
| `achieved_tflops_mean` | Mean achieved compute throughput in TFLOP/s |
| `achieved_tbps_mean` | Mean achieved memory bandwidth in TB/s |
| `compute_spec` | Compute capability/model used by TraceLens, for example `matrix_bf16` or `matrix_fp4` |
| `roofline_bound` | TraceLens roofline classification, such as `COMPUTE_BOUND` or `MEMORY_BOUND` |
| `pct_roofline_mean` | Mean percentage of the modeled roofline achieved |
| `roofline_time_us` | Modeled roofline time in microseconds |
| `has_perf_model` | Whether TraceLens had a performance model for the row |
| `params_json` | Machine-readable JSON copy of the matched params |
| `input_dims` | Input shapes recorded by TraceLens |
| `input_type` | Input dtypes/types recorded by TraceLens |

Sort the simple CSV by `kernel_time_ms_sum` or `time_pct` to find the dominant
operations first, then use `roofline_bound`, arithmetic intensity, achieved
TFLOP/s, achieved TB/s, and `pct_roofline_mean` to decide whether to investigate
compute efficiency, memory traffic, or missing performance-model coverage.

**Single-rank report (`tracelens_rank0_csvs/`):**
- `gpu_timeline.csv` - GPU kernel timeline
- `ops_summary.csv` - Operation summary
- `ops_summary_by_category.csv` - Operations by category
- `coll_analysis.csv` - Collective communication analysis
- `kernel_summary.csv` - Kernel summary statistics

**Multi-rank collective report (`tracelens_collective_csvs/`):**
- Aggregated statistics across all GPU ranks
- Communication pattern analysis
- Load balancing metrics

## Gap analysis

Gap analysis identifies GPU kernel bottlenecks from torch profiler traces. It applies a configurable time window to focus on the steady-state portion of the trace, then aggregates kernel durations by category.

The analysis pipeline runs the following steps.

1. Apply time window (`trace_start_pct` – `trace_end_pct`) to isolate steady-state events
2. Filter by category (case-insensitive substring matching on the event `cat` field)
3. Aggregate stats per kernel name, rank by total duration

**CSV output columns**: `Name, Calls, Self CUDA total (us), Avg time (us), % Total`

**Defaults (no YAML needed)**:
- `categories`: `["kernel", "gpu"]`
- `ignore_categories`: `["gpu_user_annotation"]`

**Minimal config**:
```yaml
  gap_analysis:
    enabled: true
    trace_start_pct: 50
    trace_end_pct: 80
```

### Standalone CLI

Run gap analysis on existing trace directories without re-running the benchmark.

```bash
# Basic usage (CLI defaults: --start-pct 0 --end-pct 100 unless you override)
python -m Magpie benchmark \
    --trace-dir results/benchmark_vllm_<timestamp>/

# With custom window and categories (align with YAML gap_analysis window if desired)
python -m Magpie benchmark \
    --trace-dir results/benchmark_vllm_<timestamp>/torch_trace \
    --start-pct 50 --end-pct 80 \
    --top-k 15 \
    --categories kernel gpu \
    --ignore-categories gpu_user_annotation
```

The `--trace-dir` argument accepts either a benchmark workspace directory (auto-detects `torch_trace/` inside) or a direct path to the trace directory.

Output is written to a `gap_analysis/` subfolder under the trace directory's parent.
