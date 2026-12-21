import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from Magpie.modes.benchmark import local_processes


def test_only_exact_launch_marker_receives_signal(tmp_path, monkeypatch):
    owner = uuid.uuid4().hex
    marker = f"{local_processes.OWNER_ENV}={owner}".encode()
    for pid, environment in {
        10001: b"PATH=/bin\0" + marker + b"\0",
        10002: marker + b"0\0",
        10003: b"OTHER=" + marker + b"\0",
    }.items():
        path = tmp_path / str(pid)
        path.mkdir()
        (path / "environ").write_bytes(environment)

    monkeypatch.setattr(local_processes, "Path", lambda name: tmp_path)
    monkeypatch.setattr(os, "pidfd_open", lambda pid: pid + 1000, raising=False)
    closed = []
    monkeypatch.setattr(os, "close", closed.append)
    signals = []
    monkeypatch.setattr(
        signal, "pidfd_send_signal", lambda *args: signals.append(args), raising=False
    )

    local_processes.stop_owned_processes(owner)

    assert signals == [(11001, signal.SIGKILL)]
    assert sorted(closed) == [11001, 11002, 11003]


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open") or not Path("/proc").is_dir(),
    reason="requires Linux procfs and pidfds",
)
def test_cleanup_spares_an_unrelated_server_with_the_same_command_line():
    owner = uuid.uuid4().hex
    argv = [sys.executable, "-c", "import time; time.sleep(30)", "vllm.entrypoints"]
    with subprocess.Popen(argv, env={**os.environ, local_processes.OWNER_ENV: owner}) as owned:
        with subprocess.Popen(argv) as unrelated:
            try:
                local_processes.stop_owned_processes(owner)
                assert owned.wait(timeout=5) == -signal.SIGKILL
                assert unrelated.poll() is None
            finally:
                for process in (owned, unrelated):
                    if process.poll() is None:
                        process.kill()
