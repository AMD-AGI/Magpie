# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Resolve ProfileLens before Magpie launches the workload."""

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

PROFILELENS_SOURCE = "git+https://github.com/AMD-AGI/ProfileLens.git@main"


def _ready(python: str, *, isolated: bool = False) -> bool:
    probe = (
        "from profilelens import __version__\n"
        "from profilelens.cli import kernel_report, served_prepare_trace\n"
        "from profilelens.serving import instrument\n"
        "raise SystemExit(0 if __version__.startswith('2.') else 1)"
    )
    result = subprocess.run(
        [python, "-I" if isolated else "-s", "-B", "-c", probe],
        cwd="/",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    return result.returncode == 0


def ensure_profilelens() -> str | None:
    """Reuse Magpie's Python when compatible, otherwise return a private interpreter."""
    if _ready(sys.executable):
        return None

    import fcntl

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = cache.expanduser().resolve() / "magpie" / f"profilelens-2-{sys.implementation.cache_tag}"
    root.mkdir(parents=True, exist_ok=True)
    venv = root / "venv"
    python = str(venv / "bin" / "python")
    # Concurrent benchmarks must not use an environment while pip is updating it.
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.access(python, os.X_OK) and _ready(python, isolated=True):
            return python

        logger.info("Installing ProfileLens from %s", PROFILELENS_SOURCE)
        if uv := shutil.which("uv"):
            create = [
                uv, "venv", "--seed", "--python", sys.executable, "--allow-existing", str(venv)
            ]
        else:
            create = [sys.executable, "-I", "-m", "venv", str(venv)]
        subprocess.run(create, check=True, timeout=180)
        subprocess.run(
            [python, "-I", "-m", "pip", "install", "--no-input", "--upgrade", PROFILELENS_SOURCE],
            check=True,
            timeout=600,
        )
        if not _ready(python, isolated=True):
            raise RuntimeError("ProfileLens main does not provide the required 2.x profiling commands")
    return python
