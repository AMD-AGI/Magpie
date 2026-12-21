# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Track local launch descendants even when a benchmark wrapper calls setsid."""

import logging
import os
import select
import signal
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

logger = logging.getLogger(__name__)

OWNER_ENV = "MAGPIE_LOCAL_PROCESS_OWNER"


def require_pidfd_cleanup() -> None:
    """Check that this environment can inspect procfs and signal by pidfd."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise OSError("Linux pidfd support is required for local process cleanup")
    Path("/proc/self/environ").stat()
    pidfd = os.pidfd_open(os.getpid())
    try:
        signal.pidfd_send_signal(pidfd, 0)
    finally:
        os.close(pidfd)


def stop_owned_processes(owner: object, *, graceful: bool = False) -> bool:
    """Return success only after verifying that no marked processes remain."""
    try:
        if not isinstance(owner, str) or uuid.UUID(hex=owner).hex != owner:
            raise ValueError("invalid local process ownership marker")
        require_pidfd_cleanup()
        marker = f"{OWNER_ENV}={owner}".encode()
        if graceful:
            with ExitStack() as handles:
                owned = _open_owned_processes(marker, handles)
                _signal_and_wait(owned, signal.SIGTERM, 30)
        return _kill_until_empty(marker)
    except (OSError, ValueError) as exc:
        logger.warning("Could not verify local benchmark cleanup: %s", exc)
        return False


def _kill_until_empty(marker: bytes) -> bool:
    deadline = time.monotonic() + 5
    empty_scan = False
    while True:
        with ExitStack() as handles:
            owned = _open_owned_processes(marker, handles)
            if not owned and empty_scan:
                return True
            empty_scan = not owned
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            interval = min(0.05, remaining)
            if owned:
                _signal_and_wait(owned, signal.SIGKILL, interval)
            else:
                time.sleep(interval)


def _open_owned_processes(marker: bytes, handles: ExitStack) -> list[int]:
    owned = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal() or entry.name == str(os.getpid()):
            continue
        try:
            # Open the handle before checking the environment so PID reuse cannot
            # redirect a signal after the ownership check.
            pidfd = os.pidfd_open(int(entry.name))
        except ProcessLookupError:
            continue
        with ExitStack() as candidate:
            candidate.callback(os.close, pidfd)
            try:
                if marker not in (entry / "environ").read_bytes().split(b"\0"):
                    continue
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            handles.callback(candidate.pop_all().close)
            owned.append(pidfd)
    return owned


def _signal_and_wait(owned: list[int], signum: int, timeout: float) -> None:
    if not owned:
        return
    deadline = time.monotonic() + timeout
    poller = select.poll()
    pending = set(owned)
    for pidfd in owned:
        try:
            signal.pidfd_send_signal(pidfd, signum)
        except ProcessLookupError:
            pending.discard(pidfd)
        else:
            poller.register(pidfd, select.POLLIN)
    while pending:
        remaining = max(0, int((deadline - time.monotonic()) * 1000))
        ready = poller.poll(remaining)
        if not ready:
            break
        for pidfd, _ in ready:
            poller.unregister(pidfd)
            pending.discard(pidfd)
