# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Rank kernels over the full profiling window using TraceLens dispatches from all ranks."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

SHAPE_SOURCE = "TraceLens TreePerfAnalyzer.get_df_kernels(launcher_detail=True)"


class DispatchGroup(NamedTuple):
    kernel: str
    operator: str | None
    dims: list | None
    types: list | None
    launcher: str | None
    dispatches: int
    ns: int
    calls: int


@dataclass
class Rank:
    rank: int
    trace: Path
    sha256: str
    groups: list[DispatchGroup]


@dataclass
class _GroupTotals:
    dispatches: int = 0
    ns: int = 0
    calls: set = field(default_factory=set)


def _cell(value):
    """Normalize tensor lists for grouping and missing values for JSON output."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return tuple(_cell(item) for item in value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if isinstance(value, (str, int)) else None


def _dispatches(trace: str) -> dict:
    from TraceLens import TreePerfAnalyzer

    analyzer = TreePerfAnalyzer.from_file(
        trace, include_unlinked_kernels=True, add_python_func=False, enable_pseudo_ops=True
    )
    frame = analyzer.get_df_kernels(launcher_detail=True)
    if not len(frame):
        raise ValueError("TraceLens found no device kernel dispatches")
    # TraceLens uses several spellings of the microsecond unit.
    duration = next((col for col in frame.columns if col in (
        "Kernel duration (µs)", "Kernel duration (μs)", "Kernel duration (us)"
    )), None)
    if duration is None:
        raise ValueError("TraceLens did not report kernel duration in microseconds")
    groups = defaultdict(_GroupTotals)
    for values in frame.itertuples(index=False, name=None):
        row = dict(zip(frame.columns, values))
        name, us = row["Kernel name"], float(row[duration])
        if not isinstance(name, str) or not name or not math.isfinite(us) or us < 0:
            raise ValueError(f"Invalid kernel dispatch: {name!r}, {us} us")
        operator = _cell(row.get("Parent cpu_op"))
        key = (
            name, operator, _cell(row.get("Input dims")),
            _cell(row.get("Input types")), _cell(row.get("Launcher")),
        )
        group = groups[key]
        group.dispatches += 1
        # Sum integer nanoseconds to preserve precision across ranks.
        group.ns += round(us * 1000)
        uid = _cell(row.get("Parent cpu_op UID"))
        if operator and uid is not None:
            group.calls.add(uid)
    return {
        "dispatches": len(frame),
        "groups": [
            [*key, sums.dispatches, sums.ns, len(sums.calls)]
            for key, sums in groups.items()
        ],
    }


def trace_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(path: Path, start: Path) -> str:
    try:
        return Path(os.path.relpath(Path(path).resolve(), Path(start).resolve())).as_posix()
    except ValueError:
        return str(path)


def analyze_rank(
    rank: int, trace: Path, root: Path, python: str, env: Mapping[str, str], timeout: float
) -> Rank:
    """Run TraceLens in its own interpreter for one rank."""
    if not trace.is_file():
        raise ValueError(f"the export of rank {rank} is not a file: {trace}")
    output = root / f"rank{rank}.dispatches.json"
    log = root / f"rank{rank}.log"
    output.unlink(missing_ok=True)
    try:
        with log.open("wb") as stream:
            done = subprocess.run(
                [python, __file__, str(trace), str(output)],
                stdout=stream, stderr=subprocess.STDOUT, env=env, timeout=timeout, check=False,
            )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"rank {rank}: TraceLens timed out after {timeout:g} s") from exc
    if done.returncode:
        tail = " ".join(log.read_text(errors="replace").split())[-600:]
        raise ValueError(f"rank {rank}: TraceLens exited {done.returncode}: {tail}")
    try:
        data = json.loads(output.read_text(encoding="utf-8"))
        groups = [DispatchGroup(*group) for group in data["groups"]]
        if not groups or sum(group.dispatches for group in groups) != data["dispatches"]:
            raise ValueError("incomplete dispatch groups")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"rank {rank}: invalid TraceLens output: {exc}") from exc
    return Rank(rank, trace, trace_sha256(trace), groups)


def _rows(ns: Counter, counts: Counter) -> list[dict]:
    return [
        {"kernel": name, "original_gpu_us": ns[name] / 1000, "dispatches": counts[name]}
        for name in sorted(ns, key=lambda name: (-ns[name], name))
    ]


def _shape_row(rank: int, group: DispatchGroup) -> dict:
    row = {
        "rank": rank, "kernel": group.kernel, "operator": group.operator,
        "launcher": group.launcher, "input_dims": group.dims, "input_types": group.types,
        "dispatches": group.dispatches, "original_gpu_us": group.ns / 1000,
    }
    if not any(group.dims or []):
        row["unassigned"] = True
    elif group.calls:
        row["calls"] = group.calls
    return row


def build_targets(
    ranks: Sequence[Rank], missing_ranks: Sequence[int], top_k: int,
    roi: Mapping[str, Any], installed: Mapping[str, Any], out_dir: Path,
) -> dict:
    """Pool GPU time by exact kernel name across ranks before selecting the top kernels."""
    pooled_ns, pooled_counts, rank_counts = Counter(), Counter(), Counter()
    inputs, by_rank = [], []
    for rank in ranks:
        ns, counts = Counter(), Counter()
        for group in rank.groups:
            ns[group.kernel] += group.ns
            counts[group.kernel] += group.dispatches
        pooled_ns.update(ns)
        pooled_counts.update(counts)
        rank_counts.update(ns.keys())
        by_rank.append({"rank": rank.rank, "rows": _rows(ns, counts)})
        inputs.append({
            "rank": rank.rank, "path": relative_path(rank.trace, out_dir),
            "sha256": rank.sha256, "kernel_events": counts.total(), "gpu_us": ns.total() / 1000,
        })

    total_ns = pooled_ns.total()
    rows = _rows(pooled_ns, pooled_counts)
    for order, row in enumerate(rows, start=1):
        name = row["kernel"]
        share = round(100 * pooled_ns[name] / total_ns, 3) if total_ns else 0.0
        row.update(order=order, share_pct=share, ranks=rank_counts[name])

    selected = {row["kernel"] for row in rows[:top_k]}
    shapes = [
        _shape_row(rank.rank, group)
        for rank in ranks
        for group in sorted(rank.groups, key=lambda g: (-g.ns, g.kernel))
        if group.kernel in selected
    ]
    contributing = [rank.rank for rank in ranks]
    missing = sorted(set(missing_ranks) - set(contributing))
    return {
        "schema": "profilelens-targets/2",
        "analyzer": {
            "tool": "tracelens", "version": installed.get("version"), "commit": installed.get("commit"),
            **({"archive_sha256": installed["archive_sha256"]} if installed.get("archive_sha256") else {}),
            "command": [Path(installed["python"]).name, Path(__file__).name],
            "shape_source": SHAPE_SOURCE,
        },
        "roi": dict(roi),
        "inputs": inputs,
        "ranks": {"contributing": contributing, "missing": missing, "expected": len(ranks) + len(missing)},
        "top_k": top_k,
        "totals": {"gpu_us": total_ns / 1000, "dispatches": pooled_counts.total(), "kernel_names": len(rows)},
        "rows": rows,
        "by_rank": by_rank,
        "shape_rows": shapes,
        "unavailable": {
            "shape_rows": None if any(not row.get("unassigned") for row in shapes) else "No recorded input shapes",
            "operator": None if any(row["operator"] for row in shapes) else "No recorded parent operators",
            "phases": "TraceLens phase reports are separate from the whole region of interest",
        },
    }


if __name__ == "__main__":
    dispatches = _dispatches(sys.argv[1])
    with Path(sys.argv[2]).open("w", encoding="utf-8") as stream:
        json.dump(dispatches, stream, allow_nan=False)
