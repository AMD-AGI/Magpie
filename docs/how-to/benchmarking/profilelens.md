# Kernel report with ProfileLens

[ProfileLens](https://github.com/AMD-AGI/ProfileLens) helps you decide which
GPU kernels to optimize first in a vLLM or SGLang workload. The
**Magpie Kernel Report** ranks kernels by GPU time and shows their call
counts, input shapes, and data types.

The report combines Torch trace timings with GPU HW counters to estimate
compute and memory bandwidth utilization. The **priority score** weights
each kernel's estimated headroom by its share of GPU time.

## Quick start

Set `benchmark.profiler.profilelens.enabled` to `true` in your local benchmark
YAML. Magpie uses an existing ProfileLens 2.x installation when available.
Otherwise it installs [ProfileLens from `main`](https://github.com/AMD-AGI/ProfileLens/tree/main)
in a separate Python environment and reuses it on subsequent runs.

Set the framework, model path, and tensor parallel size (`TP`) in the
[example YAML](../../../examples/benchmarks/benchmark_vllm_profilelens.yaml).

```yaml
benchmark:
  framework: vllm  # vllm or sglang
  model: /models/your-model
  run_mode: local
  gpu_selection: {auto: false}
  envs: {TP: 8, CONC: 4, ISL: 256, OSL: 32}
  profiler:
    profilelens:
      enabled: true
```

```bash
magpie benchmark --benchmark-config examples/benchmarks/benchmark_vllm_profilelens.yaml
```

Open **`profilelens/report/report.html`** in the benchmark workspace.
The report shows input shapes, counters, and utilization for the top three
kernels by total GPU time across ranks.

## Choose how to run the workload

Use the built-in client or add **one** of these fields under `benchmark`.

**`client_command` — Magpie starts the server.** It supplies the URL and
model name, then starts and stops profiling around your client. In `envs`, set
`CONC` (concurrency), `ISL` (input tokens), and `OSL` (output tokens).

```yaml
client_command: >-
  python3 client.py --base-url "$OPENAI_BASE_URL" --model "$MAGPIE_MODEL"
```

**`workload_command` — Your Python program starts the engine.** It controls
the window with `start_profile()` and `stop_profile()` and exports one Torch
trace per rank. Set `envs.TP` to the number of ranks it launches.

```yaml
workload_command: >-
  python3 workload.py --model /models/your-model --tensor-parallel-size 8
```

For standalone PyTorch scripts, run `profilelens full-analysis -- python workload.py`.

## Profiling flow

The quick start uses ProfileLens alone. To rank kernels with TraceLens,
replace the `profiler` block under `benchmark` with this one.

```yaml
profiler:
  profilelens: {enabled: true}
  tracelens: {enabled: true}
```

```text
Pass 1   Magpie launches the workload with ProfileLens hooks
         Torch traces from all ranks + shapes, data types, graph launches
                                   |
                 +-----------------+-----------------+
                 v                                   v
     Without TraceLens (default)              With TraceLens
     ProfileLens ranks kernels                TraceLens ranks kernels
     using Perfetto                           Magpie sends targets.json
                 |                                   |
                 +-----------------+-----------------+
                                   v
                   ProfileLens selects counters for
                   the top K kernels across ranks
                                   |
                                   v
Pass 2   Magpie replays the workload with Torch tracing off
         ProfileLens uses rocprofv3 to collect GPU HW counters
         within ROCTx ranges matching the original profiling window
                                   |
                                   v
                         Magpie Kernel Report
```

ProfileLens generates the report in both cases. Kernel time shares, benchmark
latency, and throughput come from the first pass.

## Optional settings

Set these under `benchmark.profiler.profilelens`.

| Option | Default | Description |
|---|---|---|
| `top_k` | `3` | Number of kernels to profile, e.g. `top_k: 5` |
| `python` | Automatic | Use an existing ProfileLens interpreter and skip automatic installation |
| `home` | Unset | Set `PROFILELENS_HOME` |
| `original_trace_hooks` | `true` | Capture input and graph details. Required for `workload_command` |

## Results

```text
summary.txt             Benchmark metrics, status, and report link
benchmark_report.json   Report and trace paths under profilelens
profilelens/report/     report.html, REPORT.md, report.json, and roofline.png
```

See the [ProfileLens README](https://github.com/AMD-AGI/ProfileLens#readme)
for metric definitions and automatic profiler setup.
