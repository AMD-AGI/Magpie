import os
import signal
import subprocess
import sys
import time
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
    monkeypatch.setattr(local_processes, "require_pidfd_cleanup", lambda: None)
    signals = []

    def send_and_wait(handles, signum, timeout):
        signals.extend((pidfd, signum) for pidfd in handles)
        if handles:
            (tmp_path / "10001" / "environ").unlink()
            (tmp_path / "10001").rmdir()

    monkeypatch.setattr(local_processes, "_signal_and_wait", send_and_wait)

    assert local_processes.stop_owned_processes(owner)
    assert signals == [(11001, signal.SIGKILL)]
    assert 11001 in closed


def test_cleanup_reports_unavailable_pidfd(monkeypatch):
    def unsupported(*args):
        raise OSError("pidfd unavailable")

    monkeypatch.setattr(local_processes, "require_pidfd_cleanup", unsupported)
    assert not local_processes.stop_owned_processes(uuid.uuid4().hex)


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
                assert local_processes.stop_owned_processes(owner)
                assert owned.wait(timeout=5) == -signal.SIGKILL
                assert unrelated.poll() is None
            finally:
                for process in (owned, unrelated):
                    if process.poll() is None:
                        process.kill()


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open") or not Path("/proc").is_dir(),
    reason="requires Linux procfs and pidfds",
)
def test_cleanup_rescans_for_child_spawned_during_shutdown(tmp_path):
    owner = uuid.uuid4().hex
    ready = tmp_path / "ready"
    child_pid_file = tmp_path / "child.pid"
    script = """
import signal
import subprocess
import sys
from pathlib import Path

def on_term(*_):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(sys.argv[2]).write_text(str(child.pid))
    sys.exit(0)

signal.signal(signal.SIGTERM, on_term)
Path(sys.argv[1]).touch()
signal.pause()
"""
    argv = [sys.executable, "-c", script, str(ready), str(child_pid_file)]
    with subprocess.Popen(argv, env={**os.environ, local_processes.OWNER_ENV: owner}) as parent:
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists()
            assert local_processes.stop_owned_processes(owner, graceful=True)
            assert parent.wait(timeout=5) == 0
            child = int(child_pid_file.read_text())
            try:
                status = Path(f"/proc/{child}/stat").read_text()
            except FileNotFoundError:
                return
            assert status.rsplit(")", 1)[1].split()[0] == "Z"
        finally:
            if parent.poll() is None:
                parent.kill()
            if child_pid_file.exists():
                local_processes.stop_owned_processes(owner)
