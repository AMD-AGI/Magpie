# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Track local launch descendants even when a benchmark wrapper calls setsid."""

import errno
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


def stop_owned_processes(owner: object, *, graceful: bool = False) -> None:
    """Stop Linux processes carrying this launch's exact inherited marker."""
    if not isinstance(owner, str):
        return
    try:
        if uuid.UUID(hex=owner).hex != owner:
            return
    except ValueError:
        return

    procfs = Path("/proc")
    if not procfs.is_dir():
        return
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        logger.warning("Local process cleanup requires Linux pidfd support")
        return

    marker = f"{OWNER_ENV}={owner}".encode()
    with ExitStack() as handles:
        owned = []
        for entry in procfs.iterdir():
            if not entry.name.isdecimal() or entry.name == str(os.getpid()):
                continue
            try:
                # Acquire the handle first so later PID reuse cannot redirect a signal.
                pidfd = os.pidfd_open(int(entry.name))
            except OSError as exc:
                if exc.errno == errno.ENOSYS:
                    logger.warning("Local process cleanup requires Linux pidfd support")
                    return
                continue
            try:
                if marker not in (entry / "environ").read_bytes().split(b"\0"):
                    os.close(pidfd)
                    continue
            except OSError:
                os.close(pidfd)
                continue
            handles.callback(os.close, pidfd)
            owned.append(pidfd)

        if graceful and owned:
            for pidfd in owned:
                _send_signal(pidfd, signal.SIGTERM)
            # Give the entire launch one grace period, including its workers.
            deadline = time.monotonic() + 30
            poller = select.poll()
            for pidfd in owned:
                poller.register(pidfd, select.POLLIN)
            pending = set(owned)
            while pending:
                milliseconds = max(0, int((deadline - time.monotonic()) * 1000))
                ready = poller.poll(milliseconds)
                if not ready:
                    break
                for pidfd, _ in ready:
                    poller.unregister(pidfd)
                    pending.discard(pidfd)

        for pidfd in owned:
            _send_signal(pidfd, signal.SIGKILL)


def _send_signal(pidfd: int, signum: int) -> None:
    try:
        signal.pidfd_send_signal(pidfd, signum)
    except ProcessLookupError:
        pass
    except OSError as exc:
        logger.warning("Could not signal an owned local benchmark process: %s", exc)
