# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Coordinate ProfileLens report preparation, Magpie replay and report finalization."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .tracelens_roi import relative_path, trace_sha256

logger = logging.getLogger(__name__)

REQUEST_SCHEMA = "profilelens-request/4"
RESULT_SCHEMA = "profilelens-result/3"
WORK_DIR = "profilelens"
OUT_DIR = "report"
REQUEST_NAME = "request.json"
LOG_NAME = "profilelens.log"
TARGETS_NAME = "targets.json"
FIXED_WINDOW = "fixed"
_ROI_KEYS = ("label", "boundary", "delay_steps", "steps", "source")
_REPORT_TIMEOUT_SECONDS = 5400.0
_TERMINATE_GRACE_SECONDS = 330.0
_STOP_TIMEOUT_SECONDS = 300.0
_STOP_STATUSES = {"stopped": 0, "nothing_running": 0, "unresolved": 4, "not_verified": 4}
_STOP_NAMED = 8  # Keep the full process list in profilelens.log.
_GAP_KEYS = ("code", "window", "scope", "rank", "reason")
_SUMMARY_REASON_LENGTH = 300
_NO_REGION = ("No profiler window was prepared or recorded at launch. "
              "Run `magpie benchmark` with profiler.profilelens.enabled: true.")


REPORT_TITLE = "Magpie Kernel Report"


def analysis_python(settings) -> str:
    """Resolve relative interpreter paths before changing directories."""
    interpreter = os.path.expanduser(settings.python or settings._managed_python or sys.executable)
    return os.path.abspath(interpreter) if os.path.dirname(interpreter) else interpreter


def subprocess_environment(pl_config, *, command: bool = False) -> dict[str, str]:
    """Configure ProfileLens while preserving the native workload environment."""
    env = os.environ.copy()
    if pl_config._managed_python and not pl_config.python:
        # Avoid loading an older ProfileLens from the workload's search path.
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    if pl_config.home:
        env["PROFILELENS_HOME"] = os.path.abspath(os.path.expanduser(pl_config.home))
    if command:
        return env
    env.setdefault("PYTHONNOUSERSITE", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env["COLUMNS"] = "200"
    return env


@contextlib.contextmanager
def termination_as_interrupt():
    """Route SIGTERM and SIGHUP through the subprocess cleanup path."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum, _frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    previous = {}
    for name in ("SIGTERM", "SIGHUP"):
        signum = getattr(signal, name, None)
        if signum is not None:
            previous[signum] = signal.signal(signum, interrupt)
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def kernel_report_argv(python: str, *arguments: str, isolated: bool = False) -> list[str]:
    return [python, *(["-s", "-B"] if isolated else []), "-m", "profilelens.cli", "kernel-report", *arguments]


def _prepared_prefix(out: Path, identity: dict, python: str, env: Mapping[str, str],
                     cwd: Path) -> tuple[list[str], str]:
    """Verify the request and plan digest before launching the counter pass."""
    result = json.loads((out / "result.json").read_bytes())
    if (not isinstance(result, dict) or result.get("schema") != RESULT_SCHEMA
            or result.get("status") != "prepared" or result.get("final") is not False
            or any(result.get(key) != value for key, value in identity.items())):
        raise ValueError("ProfileLens did not prepare a plan for this request")

    descriptor = result.get("capture_plan")
    if not isinstance(descriptor, dict) or set(descriptor) != {"sha256"}:
        raise ValueError("invalid ProfileLens counter plan descriptor")
    path = out / "capture" / "plan.json"
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    plan = json.loads(data)
    if (digest != descriptor.get("sha256") or not isinstance(plan, dict)
            or any(plan.get(key) != value for key, value in identity.items())
            or plan.get("out") != str(path.parent)):
        raise ValueError("the ProfileLens counter plan changed or belongs to another request")
    # Isolate ProfileLens from the engine's PYTHONPATH.
    executable = shutil.which(python, path=env.get("PATH"))
    if not executable:
        raise ValueError("configured ProfileLens interpreter not found")
    entry = ["-m", "profilelens.serving.instrument"]
    for root in env.get("PYTHONPATH", "").split(os.pathsep):
        if not root:
            continue
        # Resolve source checkouts from the preparation directory.
        script = (cwd / root / "profilelens" / "serving" / "instrument.py").absolute()
        if script.is_file():
            entry = [str(script)]
            break
    return [os.path.abspath(executable), "-I", *entry, digest, str(path)], digest


def _report_process(argv, cwd, env, stream, timeout):
    process = subprocess.Popen(argv, env=env, cwd=str(cwd), stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except (AttributeError, ProcessLookupError):
                    process.kill()
                process.wait(timeout=30)


def run_kernel_report(python: str, request_path: Path, *, env: dict[str, str], log_path: Path,
                      timeout: float, out_dir: Path, isolated: bool = False, replay=None) -> dict[str, Any]:
    """Run preparation, replay and finalization under one deadline."""
    data = request_path.read_bytes()
    identity = {"run_id": json.loads(data)["run_id"], "request_sha256": hashlib.sha256(data).hexdigest()}
    record = {"timed_out": False, "returncode": None}
    deadline = time.monotonic() + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError
        return seconds

    replay_timed_out = False
    with log_path.open("wb") as stream, termination_as_interrupt():
        def stage(option):
            argv = kernel_report_argv(python, option, str(request_path), isolated=isolated)
            record["returncode"] = _report_process(argv, request_path.parent, env, stream, remaining())

        try:
            stage("--prepare")
            if record["returncode"] == 0:
                prefix, digest = _prepared_prefix(out_dir, identity, python, env, request_path.parent)
                directory = out_dir / "capture"
                code = None  # A trace-only report is still possible without replay.
                if replay is not None:
                    try:
                        code = replay(prefix, directory, remaining())
                        replay_timed_out = code == 124
                    except TimeoutError:
                        raise
                    except Exception:
                        logger.exception("Counter workload failed")
                        code = 1
                receipt = {**identity, "plan_sha256": digest, "returncode": code}
                temporary = directory / ".exit.json.tmp"
                temporary.write_text(json.dumps(receipt) + "\n", encoding="utf-8")
                temporary.replace(directory / "exit.json")
                stage("--finalize")
        except (subprocess.TimeoutExpired, TimeoutError):
            record["timed_out"] = True
        except KeyboardInterrupt:
            record["interrupted"] = True
            raise
        finally:
            if replay_timed_out or record["timed_out"] or record.get("interrupted"):
                stop = kernel_report_argv(python, "--stop", str(out_dir), isolated=isolated)
                _stop_replay(stop, request_path.parent, env, stream, record)
    return record


def _stop_replay(argv, cwd, env, stream, record):
    """Ask ProfileLens to stop any surviving workers after a timeout or interruption."""
    code, answer, problem = None, b"", None
    try:
        done = subprocess.run(argv, env=env, cwd=str(cwd), stdout=subprocess.PIPE, stderr=stream,
                              timeout=_STOP_TIMEOUT_SECONDS, check=False)
        code, answer = done.returncode, done.stdout
    except subprocess.TimeoutExpired as exc:
        answer = exc.stdout or b""
        problem = f"timed out after {_STOP_TIMEOUT_SECONDS:g} s"
    except (OSError, subprocess.SubprocessError):
        problem = "could not start"
    stream.write(answer)
    outcome = stop_outcome(code, answer.decode("utf-8", errors="replace"), problem)
    record["stop_gap"] = outcome["gap"]
    logger.log(outcome["level"], "ProfileLens: %s", outcome["text"])


def _remaining_workers(lives) -> str:
    names = []
    for life in lives:
        remaining = life.get("remaining")
        if not isinstance(remaining, list):
            continue
        for worker in remaining:
            if isinstance(worker, dict) and type(worker.get("pid")) is int:
                short = str(worker.get("name") or "")[:32]
                name = "".join(c if " " <= c <= "~" else "?" for c in short)
                names.append(f"pid {worker['pid']}" + (f" ({name})" if name else ""))
    more = len(names) - _STOP_NAMED
    return ", ".join(names[:_STOP_NAMED]) + (f" and {more} more" if more > 0 else "")


def stop_outcome(returncode: int | None, answer: str | None, problem: str | None = None) -> dict[str, Any]:
    """Confirm cleanup only when the status matches the exit code."""
    try:
        document = None if problem else json.loads(answer or "")
    except ValueError:
        document = None
    status = document.get("status") if isinstance(document, dict) else None
    if not isinstance(status, str) or status not in _STOP_STATUSES or _STOP_STATUSES[status] != returncode:
        status = None
        detail = problem or f"unrecognized response (exit {returncode})"
    else:
        lives = document.get("lives")
        lives = [life for life in lives if isinstance(life, dict)] if isinstance(lives, list) else []
        if returncode == 0:
            count = sum(len(life["signalled"]) for life in lives if isinstance(life.get("signalled"), list))
            detail = f"stopped ({count} signalled)" if status == "stopped" else "nothing running"
            return {"status": status, "level": logging.INFO, "gap": None, "text": f"`kernel-report --stop` {detail}"}
        workers = _remaining_workers(lives)
        detail = f"{status} (exit {returncode})" + (f", remaining {workers}" if workers else "")
    text = f"`kernel-report --stop` {detail}. Cleanup unconfirmed. See {WORK_DIR}/{LOG_NAME}"
    return {"status": status, "level": logging.WARNING, "text": text, "gap": _gap(f"stop_{status or 'no_answer'}", text)}


def tensor_parallel_size(config) -> int:
    envs = {str(name).upper(): value for name, value in (config.envs or {}).items()}
    try:
        return max(1, int(float(envs.get("TP") or 1)))
    except (TypeError, ValueError):
        return 1


def _gap(code: str, reason: str, *, window: str | None = None, scope: str | None = None,
         rank: int | None = None) -> dict[str, Any]:
    return {"code": code, "window": window, "scope": scope, "rank": rank, "reason": reason}


def effective_roi(preprocess: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Use the same profiling window for both passes."""
    roi = (preprocess or {}).get("roi")
    return {key: roi.get(key) for key in _ROI_KEYS} if isinstance(roi, dict) else None


@dataclass
class TraceWindow:
    """Original trace exports and missing ranks for one profiling window."""

    run_id: str
    selected_by: str
    exports: dict[int, Path] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def request_window(self, relative_to: Path | None = None) -> dict[str, Any]:
        traces = [{"rank": rank, "path": relative_path(path, relative_to) if relative_to else str(path)}
                  for rank, path in self.exports.items()]
        window = {"label": FIXED_WINDOW, "traces": traces}
        if self.missing:
            window["missing_ranks"] = self.missing
        return window


def _invalid_export(record, run_id: str, started_unix: float | None) -> str | None:
    """Check run identity, export time and trace contents before ranking."""
    if record is None:
        return "it is no profilelens-trace-export/1 record"
    if record.get("run_id") != run_id:
        return f"it is of the run {record.get('run_id')!r}, not of this one ({run_id!r})"
    exported, path = record.get("exported_unix"), record.get("trace_path")
    if type(exported) not in (float, int) or not math.isfinite(exported) or exported <= 0:
        return "it states no time of its export"
    if started_unix is not None and exported < started_unix:
        return "its export was not written after the command of this run was started"
    if type(record.get("pid")) is not int or record["pid"] <= 0:
        return "it names no process"
    if not isinstance(path, str) or not Path(path).is_file():
        return f"its export is not there any more ({path})"
    try:
        if not isinstance(record.get("trace_sha256"), str) or trace_sha256(Path(path)) != record["trace_sha256"]:
            return f"{path} has another digest"
    except OSError:
        return f"could not read {path}"
    return None


def trace_window(config, workspace: Path, started_unix: float | None = None) -> TraceWindow:
    """Select one trace per rank. Only served runs without hook records allow filename fallback."""
    from . import trace_observer as observer
    from .tracelens_inference import export_rank

    command = started_unix is not None
    ranks = tensor_parallel_size(config)
    run_id = observer.run_id_of(workspace)
    records = observer.export_records(workspace)
    selection = "worker_hook_record" if records or command else "one_file_of_the_rank"
    result = TraceWindow(run_id, selection)
    valid = []
    for name, record in records:
        problem = _invalid_export(record, run_id, started_unix)
        if problem:
            result.diagnostics.append(_gap("stale_original_trace", f"the export record {name} is not used: {problem}",
                                           window=FIXED_WINDOW))
        else:
            valid.append((name, Path(record["trace_path"]), record["pid"]))

    candidates: dict[int, list[tuple[str, Path]]] = {}
    if command:
        one_process = ranks == 1 and len({pid for _, _, pid in valid}) == 1
        for name, path, pid in valid:
            rank = 0 if one_process else export_rank(config.framework, path.name, ranks)
            if rank is None:
                result.diagnostics.append(_gap(
                    "ambiguous_original_trace",
                    f"The export {path.name} of process {pid} (record {name}) states none of the {ranks} rank(s)",
                    window=FIXED_WINDOW))
            else:
                candidates.setdefault(rank, []).append((name, path))
    else:
        unnamed = []
        for path in sorted((workspace / "torch_trace").glob("*.json.gz")):
            if not path.is_file():
                continue
            rank = export_rank(config.framework, path.name, ranks)
            if rank is None:
                unnamed.append((path.name, path))
            else:
                candidates.setdefault(rank, []).append((path.name, path))
        if ranks == 1 and not candidates:
            candidates[0] = unnamed

    verified = {path.resolve() for _, path, _ in valid}
    for rank in range(ranks):
        files = candidates.get(rank, [])
        matches = files if command or not records else [item for item in files if item[1].resolve() in verified]
        if len(matches) == 1:
            result.exports[rank] = matches[0][1]
            if len(files) > 1:
                skipped = ", ".join(name for name, path in files if path != result.exports[rank])
                result.diagnostics.append(_gap(
                    "stale_original_trace", f"Rank {rank} used the recorded {matches[0][0]} and skipped {skipped}",
                    window=FIXED_WINDOW, rank=rank))
            continue
        result.missing.append(rank)
        if not files:
            continue  # ProfileLens already reports missing ranks.
        names = ", ".join(name for name, _ in files)
        if len(files) == 1:
            gap = _gap("no_original_trace", f"No valid worker record for rank {rank} file {names}",
                       window=FIXED_WINDOW, rank=rank)
        else:
            source = "exports of this run" if command else "files in torch_trace"
            detail = f". {len(matches)} match worker records" if records and not command else ""
            gap = _gap("ambiguous_original_trace",
                       f"{len(files)} {source} state rank {rank} ({names}){detail}. None is picked",
                       window=FIXED_WINDOW, rank=rank)
        result.diagnostics.append(gap)
    return result


def tracelens_ranking(config, result, window: TraceWindow, work: Path,
                      roi: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Record the TraceLens ranking in both the request and the benchmark result."""
    from .tracelens_inference import TraceLensInferencePipeline

    outcome = TraceLensInferencePipeline(config).whole_roi_targets(
        window.exports, missing_ranks=window.missing, out_dir=work, top_k=config.profiler.profilelens.top_k, roi=roi)
    record: dict[str, Any] = {"status": outcome["status"]}
    analyzer: dict[str, Any] = {"requested": "tracelens", "status": outcome["status"]}
    targets: str | None = None
    if outcome["status"] == "ok":
        document = outcome["targets"]
        targets = relative_path(outcome["path"], work)
        record.update(targets=f"{WORK_DIR}/{targets}", analyzer=document["analyzer"], ranks=document["ranks"],
                      totals=document["totals"], top_k=document["top_k"],
                      top_kernels=[row["kernel"] for row in document["rows"][:document["top_k"]]])
    else:
        record["reason"] = analyzer["reason"] = str(outcome.get("reason") or "no reason was given")
    if getattr(result, "tracelens_analysis", None) is None:
        result.tracelens_analysis = {"enabled": True}
    result.tracelens_analysis["whole_roi"] = record
    return analyzer, targets


def _number(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None if value in (None, "") else str(value)
    return int(number) if number.is_integer() else number


def workload(config) -> dict[str, Any]:
    """Use the configured tensor parallel size even if some ranks have no trace."""
    facts = {"framework": str(config.framework), "model": str(config.model), "tp": tensor_parallel_size(config)}
    if getattr(config, "workload_command", None) is not None:
        return {**facts, "client": "command"}
    envs = {str(name).upper(): value for name, value in (config.envs or {}).items()}
    facts.update(client="client_command" if getattr(config, "client_command", None) else "fixed",
                 concurrency=_number(envs.get("CONC")), isl=_number(envs.get("ISL")),
                 osl=_number(envs.get("OSL")), requests=_number(envs.get("NUM_PROMPTS")))
    return {name: value for name, value in facts.items() if value is not None}


def build_request(config, workspace: Path, window: TraceWindow, *,
                  roi: Mapping[str, Any], analyzer: Mapping[str, Any],
                  targets: str | None = None) -> dict[str, Any]:
    """Describe the original run for ProfileLens. Magpie retains the launch command."""
    from . import trace_observer as observer

    work = workspace / WORK_DIR
    command = getattr(config, "workload_command", None) is not None
    request = {
        "schema": REQUEST_SCHEMA, "out": OUT_DIR, "run_id": window.run_id,
        "workload": workload(config),
        "window": window.request_window(None if command else work),
        "counters": {"mode": "caller"}, "roi": dict(roi), "analyzer": dict(analyzer),
        "report": {"top_k": config.profiler.profilelens.top_k, "title": REPORT_TITLE},
    }
    if targets is not None:
        request["targets"] = {"path": targets}
    receipt = observer.read_receipt(workspace) or {}
    root = observer.observer_dir(workspace) / "evidence"
    if receipt.get("status") == "prepared" and root.is_dir():
        request["observations"] = {"root": relative_path(root, work)}
    return request


def _link(value: Any) -> str | None:
    """Convert a report-relative path to a workspace link."""
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        return None
    return f"{WORK_DIR}/{OUT_DIR}/{Path(value).as_posix()}"


def _thin(status: str, gaps: Sequence[Mapping[str, Any]] = (), report: str | None = None,
          kernels: str | None = None) -> dict[str, Any]:
    return {"status": status, "gaps": [{key: gap.get(key) for key in _GAP_KEYS} for gap in gaps],
            "report": report, "kernels": kernels}


def _with_analyzer(thin: dict[str, Any], analyzer: Mapping[str, Any] | None) -> dict[str, Any]:
    """Preserve a ranking failure even when the report subprocess leaves no result."""
    if not analyzer:
        return thin
    thin["analyzer"] = dict(analyzer)
    if analyzer.get("status") == "failed" and not any(
            gap.get("code") == "analyzer_failed" for gap in thin["gaps"]):
        name = _ANALYZER_NAMES.get(analyzer["requested"], analyzer["requested"])
        reason = f"{name} analysis failed ({analyzer.get('reason')}). No kernels were ranked."
        thin["gaps"].insert(0, _gap("analyzer_failed", reason, window=FIXED_WINDOW))
    return thin


_ANALYZER_NAMES = {"tracelens": "TraceLens", "profilelens": "ProfileLens"}


def read_result(out_dir: Path, *, request_sha256: str | None = None, run_id: str | None = None,
                timed_out: bool = False, returncode: int | None = None) -> dict[str, Any]:
    """Validate the report manifest against the request before publishing links."""
    how = "timed out" if timed_out else f"exited {returncode}"
    timeout_reason = f"the profiling stages exceeded Magpie's {_REPORT_TIMEOUT_SECONDS:g} s limit"
    try:
        manifest = json.loads((Path(out_dir) / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    stale = isinstance(manifest, dict) and (
        (request_sha256 is not None and manifest.get("request_sha256") != request_sha256)
        or (run_id is not None and manifest.get("run_id") != run_id))
    if not isinstance(manifest, dict) or manifest.get("schema") != RESULT_SCHEMA or stale:
        why = ("result.json does not identify this request" if stale else
               f"profilelens kernel-report {how} and left no {RESULT_SCHEMA} result.json; see {WORK_DIR}/{LOG_NAME}")
        return _thin("failed", [_gap("no_result", why),
                                *([_gap("timeout", timeout_reason)] if timed_out else [])])
    gaps = [gap for gap in manifest.get("gaps") or [] if isinstance(gap, dict) and gap.get("code")]
    status = str(manifest.get("status"))
    if manifest.get("final") is not True:
        status = "interrupted"
        gaps.append(_gap("no_final_result", f"profilelens kernel-report {how} before its result was final"))
    if timed_out and status == "interrupted":
        gaps.append(_gap("timeout", timeout_reason))
    # The ProfileLens manifest calls the kernel data file "evidence".
    thin = _thin(status, gaps, _link(manifest.get("report")), _link(manifest.get("evidence")))
    ranking = manifest.get("ranking")
    if isinstance(ranking, dict):
        thin["ranked_by"] = ranking.get("owner") if ranking.get("targets") else None
    return thin


def summary_lines(profilelens: Mapping[str, Any]) -> list[str]:
    lines = ["", f"{REPORT_TITLE}: {profilelens.get('status')}"]
    if profilelens.get("report"):
        lines.append(f"  report: {profilelens['report']}")
    analyzer = profilelens.get("analyzer") or {}
    if analyzer:
        name = _ANALYZER_NAMES.get(analyzer.get("requested"), str(analyzer.get("requested")))
        # Only the final manifest confirms that ProfileLens accepted a ranking.
        if analyzer.get("status") != "ok":
            lines.append(f"  ranked: NOT RANKED, {name} analysis {analyzer.get('status')}")
        elif profilelens.get("ranked_by") == analyzer.get("requested"):
            lines.append(f"  ranked: by {name} over the whole region of interest")
        else:
            lines.append(f"  ranked: NOT RANKED ({name} was asked; the report states no ranking of it)")
    for index, gap in enumerate(profilelens.get("gaps") or []):
        where = "/".join(str(part) for part in (gap.get("window"), gap.get("scope")) if part)
        if gap.get("rank") is not None:
            where = f"{where} rank {gap['rank']}".strip()
        text = f"{where}: {gap.get('code')}" if where else str(gap.get("code"))
        reason = " ".join(str(gap.get("reason") or "").split())
        if len(reason) > _SUMMARY_REASON_LENGTH:
            reason = reason[:_SUMMARY_REASON_LENGTH].rstrip() + " ..."
        lines.append(("  gaps:   " if index == 0 else "          ") + text + (f": {reason}" if reason else ""))
    return lines


def _workspace_path(path: Path, workspace: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(workspace).resolve()).as_posix()
    except ValueError:
        return str(path)


def _fresh_out(work: Path) -> Path:
    """Preserve a previous report when reusing a workspace."""
    out = work / OUT_DIR
    if out.exists() and any(out.iterdir()):
        number = 1
        while (work / f"{OUT_DIR}.previous-{number}").exists():
            number += 1
        out.rename(work / f"{OUT_DIR}.previous-{number}")
    return out


def _after_benchmark(config, workspace: Path, result, preprocess: Mapping[str, Any] | None,
                     command: Mapping[str, Any] | None, replay=None) -> dict[str, Any]:
    from .launch_facts import report_facts
    from .tracelens_inference import roi_record

    is_command = getattr(config, "workload_command", None) is not None
    if not result.success:
        what = "workload command" if is_command else "benchmark"
        return _thin("not_run", [_gap("benchmark_failed", f"the {what} failed; nothing was analysed")])
    if is_command and command is None:
        raise ValueError("Missing workload command launch details")

    work = workspace / WORK_DIR
    window = trace_window(config, workspace, float(command["started_unix"]) if is_command else None)
    if not window.exports:
        why = ("No valid workload export. Open one window with the engine's start and stop calls."
               if is_command else "No usable torch profiler export in torch_trace")
        return _thin("not_run", [*window.diagnostics, _gap("no_original_trace", why)])

    if is_command:
        native = roi_record(None, None, configured=True)
        roi = {key: native[key] for key in _ROI_KEYS}
    else:
        roi = effective_roi(preprocess)
        if roi is None:
            return _thin("not_run", [_gap("no_region_of_interest", _NO_REGION)])

    work.mkdir(parents=True, exist_ok=True)
    out = _fresh_out(work)
    if config.profiler.tracelens.enabled:
        analyzer, targets = tracelens_ranking(config, result, window, work, roi)
    else:
        (work / TARGETS_NAME).unlink(missing_ok=True)  # Discard a previous TraceLens ranking.
        analyzer, targets = {"requested": "profilelens", "status": "ok"}, None

    request = build_request(config, workspace, window, roi=roi, targets=targets, analyzer=analyzer)
    request["workload"]["profile"] = report_facts(config, workspace, preprocess, command)
    data = (json.dumps(request, indent=1) + "\n").encode("utf-8")
    request_path = work / REQUEST_NAME
    request_path.write_bytes(data)
    settings = config.profiler.profilelens
    record = run_kernel_report(analysis_python(settings), request_path,
                               env=subprocess_environment(settings, command=is_command), log_path=work / LOG_NAME,
                               timeout=_REPORT_TIMEOUT_SECONDS, out_dir=out, isolated=is_command, replay=replay)
    thin = _with_analyzer(
        read_result(out, request_sha256=hashlib.sha256(data).hexdigest(), run_id=window.run_id,
                    timed_out=record["timed_out"], returncode=record["returncode"]), analyzer)
    thin["exports"] = [{"rank": rank, "path": _workspace_path(path, workspace), "selected_by": window.selected_by}
                       for rank, path in window.exports.items()]
    if window.diagnostics:
        # Replace a generic missing-rank gap with the reason Magpie rejected that file.
        rejected = {gap["rank"] for gap in window.diagnostics if gap["code"] == "no_original_trace"}
        thin["gaps"] = window.diagnostics + [gap for gap in thin["gaps"]
                                             if gap["code"] != "no_original_trace" or gap["rank"] not in rejected]
    if record.get("stop_gap"):
        thin["gaps"].append(record["stop_gap"])
    if thin["gaps"] and thin["status"] == "complete":
        thin["status"] = "partial"
    return thin


def run_after_benchmark(config, workspace: Path, result, *, preprocess: Mapping[str, Any] | None = None,
                        command: Mapping[str, Any] | None = None, replay=None) -> None:
    """Keep profiling failures separate from benchmark results."""
    try:
        result.profilelens = _after_benchmark(config, Path(workspace).resolve(), result, preprocess, command, replay=replay)
    except Exception as exc:
        logger.exception("ProfileLens Kernel report failed")
        result.profilelens = _thin("failed", [_gap("no_result", f"{type(exc).__name__}: {exc}")])
    for gap in result.profilelens["gaps"]:
        logger.warning("ProfileLens gap %s: %s", gap.get("code"), gap.get("reason"))
