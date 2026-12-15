"""Exercise the actual launcher with harmless GPU/serving command substitutes."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("phase", ["server", "client"])
@pytest.mark.parametrize(
    "requested,expected", [(None, "1"), ("", "1"), ("0", "0"), ("1", "1")]
)
def test_mi355x_honors_aiter_override_in_child_process(
    tmp_path, phase, requested, expected
):
    source = Path(__file__).parents[1] / "Magpie/scripts/benchmark/sglang_mi355x.sh"
    script = tmp_path / source.name
    shutil.copy2(source, script)
    (tmp_path / "magpie_bench_common.sh").write_text(
        "check_env_vars() { :; }\n"
        "wait_for_server_ready() {\n"
        '  for ((i=0;i<100;i++)); do [[ -f "$CAPTURE" ]] && return 0; sleep .01; done\n'
        "  return 1\n}\n"
    )
    (tmp_path / "server_cleanup.sh").write_text(
        "magpie_stop_benchmark_server_stack() { :; }\n"
    )
    (tmp_path / "magpie_bench_remote_compat.sh").write_text(
        "magpie_run_benchmark_serving() { python3; }\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    commands = {
        "python3": '#!/bin/bash\nprintf "%s" "$SGLANG_USE_AITER" > "$CAPTURE"\n',
        "setsid": '#!/bin/bash\nexec "$@"\n',
        "hf": "#!/bin/bash\nexit 0\n",
        "rocm-smi": '#!/bin/bash\necho "MEC 177"\n',
    }
    for name, text in commands.items():
        executable = bin_dir / name
        executable.write_text(text)
        executable.chmod(0o755)
    capture = tmp_path / "child-aiter"
    env = {
        **os.environ,
        "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
        "CAPTURE": str(capture),
        "MAGPIE_RUN_PHASE": phase,
        "MAGPIE_KEEP_CONTAINER_ALIVE": "1",
        "MAGPIE_SERVER_PID_FILE": str(tmp_path / "pid"),
        "MODEL": "test-model",
        "TP": "4",
        "CONC": "1",
        "ISL": "8",
        "OSL": "1",
        "RANDOM_RANGE_RATIO": "1",
        "RESULT_FILENAME": "unused",
        "RESULT_DIR": str(tmp_path),
        "RUN_EVAL": "false",
        "BENCHMARK_BASE_URL": "",
        "EXTRA_SGLANG_ARGS": "",
        "PROFILE": "0",
        "SLURM_JOB_ID": "",
    }
    env.pop("SGLANG_USE_AITER", None)
    if requested is not None:
        env["SGLANG_USE_AITER"] = requested
    result = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert capture.read_text() == expected
