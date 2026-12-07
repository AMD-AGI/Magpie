"""Candidate execution evidence is produced at Magpie's server boundary."""

import hashlib
import json
import os
import sys

import pytest

from Magpie.modes.benchmark.agentx_launch import (
    digest,
    prepare_server_launch,
    read_launch_evidence,
)
from Magpie.modes.benchmark.config import BenchmarkConfig


def _config(spec, overrides=None):
    config = BenchmarkConfig.from_dict(
        {
            "framework": "sglang",
            "model": "test/model",
            "precision": "fp16",
            "agentx": True,
        }
    )
    config.agentx.resolved = {"server-launch-spec": spec}
    if overrides is not None:
        from Magpie.modes.benchmark.agentx_launch import validate_overrides

        config.agentx.launch_overrides = validate_overrides(overrides)
    return config


def test_server_preparation_applies_candidate_without_changing_client_environment(
    tmp_path,
):
    source = tmp_path / "kernel.py"
    source.write_text("candidate = 1\n")
    overrides = {
        "version": 1,
        "remove_args": ["--chunked-prefill-size"],
        "append_args": [
            "--chunked-prefill-size",
            "2048",
            "--json-setting",
            '{"a": "x y"}',
        ],
        "env": {"SGLANG_OPT": "$(must-stay-literal)"},
        "unset_env": ["OLD_OPT"],
        "source_files": {str(source): hashlib.sha256(source.read_bytes()).hexdigest()},
    }
    spec = {
        "argv": [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            "test/model",
            "--chunked-prefill-size",
            "1024",
        ]
    }
    environment = {
        "PATH": os.environ["PATH"],
        "OLD_OPT": "old",
        "HF_TOKEN": "redacted-test-value",
    }
    argv, server_env, evidence = prepare_server_launch(
        spec["argv"], environment, overrides, "sglang", tmp_path, server_spec=spec
    )
    assert argv[-6:] == [
        "--chunked-prefill-size",
        "2048",
        "--json-setting",
        '{"a": "x y"}',
        # This recipe names no watchdog, so the SGLang default follows the candidate's own args.
        "--watchdog-timeout",
        "1800",
    ]
    assert server_env["SGLANG_OPT"] == "$(must-stay-literal)"
    assert "OLD_OPT" not in server_env
    assert environment["OLD_OPT"] == "old"
    assert "SGLANG_OPT" not in environment
    assert "HF_TOKEN" not in evidence["runtime_environment"]
    assert read_launch_evidence(_config(spec, overrides), tmp_path) == evidence


def test_tracelens_path_goes_ahead_of_a_pythonpath_override(tmp_path):
    overrides = {"version": 1, "env": {"PYTHONPATH": "/operator/source"}}
    spec = {"argv": [sys.executable, "-m", "sglang.launch_server"]}
    environment = {"PATH": os.environ["PATH"], "PYTHONPATH": "/recipe"}

    _, server_env, evidence = prepare_server_launch(
        spec["argv"],
        environment,
        overrides,
        "sglang",
        tmp_path,
        server_spec=spec,
        env_prepend={"PYTHONPATH": ["/tracelens/site"]},
    )

    assert server_env["PYTHONPATH"] == "/tracelens/site:/operator/source"
    assert evidence["effective_env"] == {"PYTHONPATH": "/operator/source"}
    assert evidence["prepended_env"] == {
        "PYTHONPATH": "/tracelens/site:/operator/source"
    }
    assert read_launch_evidence(_config(spec, overrides), tmp_path) == evidence


def test_empty_candidate_still_attests_managed_server(tmp_path):
    spec = {"argv": [sys.executable, "-m", "sglang.launch_server"]}
    _, _, evidence = prepare_server_launch(
        spec["argv"], dict(os.environ), None, "sglang", tmp_path, server_spec=spec
    )
    assert evidence["owner"] == "magpie"
    assert evidence["server_spec_sha256"] == digest(spec)
    assert read_launch_evidence(_config(spec), tmp_path) == evidence


@pytest.mark.parametrize(
    "failure", ["changed-source", "reappeared-source", "missing-executable"]
)
def test_failed_server_preparation_removes_previous_receipt(tmp_path, failure):
    source = tmp_path / "source.py"
    source.write_text("changed")
    receipt = tmp_path / "agentx_server_launch.json"
    receipt.write_text('{"stale": true}')
    request = {"version": 1}
    if failure == "changed-source":
        request["source_files"] = {str(source): "0" * 64}
    elif failure == "reappeared-source":
        request["absent_source_files"] = [str(source)]
    else:
        request["executable"] = str(tmp_path / "missing-python")
    with pytest.raises(ValueError):
        prepare_server_launch(
            [sys.executable], dict(os.environ), request, "sglang", tmp_path
        )
    assert not receipt.exists()


@pytest.mark.parametrize("replacement", ["spec", "argv", "owner"])
def test_rehashed_receipt_cannot_change_candidate_identity(tmp_path, replacement):
    spec = {"argv": [sys.executable, "-m", "sglang.launch_server"]}
    _, _, evidence = prepare_server_launch(
        spec["argv"], dict(os.environ), None, "sglang", tmp_path, server_spec=spec
    )
    if replacement == "spec":
        evidence["server_spec_sha256"] = "0" * 64
    elif replacement == "argv":
        evidence["effective_argv"] += ["--extra-option", "changed"]
    else:
        evidence["owner"] = "upstream"
    evidence["evidence_sha256"] = digest(
        {k: v for k, v in evidence.items() if k != "evidence_sha256"}
    )
    (tmp_path / "agentx_server_launch.json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError):
        read_launch_evidence(_config(spec), tmp_path)


@pytest.mark.parametrize(
    "option", ["--model-path=other", "--port", "--tensor-parallel-size=8"]
)
def test_managed_launch_rejects_protocol_changes(tmp_path, option):
    with pytest.raises(ValueError, match="model, topology, host or port"):
        prepare_server_launch(
            [sys.executable, "-m", "sglang.launch_server"],
            dict(os.environ),
            {"version": 1, "append_args": [option]},
            "sglang",
            tmp_path,
        )


@pytest.mark.parametrize(
    "change", ["acceptance", "token-budget", "drop", "duplicate", "not-object"]
)
def test_candidate_cannot_override_vllm_golden_acceptance(tmp_path, change):
    golden = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": 2.4,
    }
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--speculative-config",
        json.dumps(golden),
    ]
    spec = {
        "argv": argv,
        "framework": "vllm",
        "golden_acceptance_overrides": ["official"],
    }
    replacement = dict(golden)
    if change == "acceptance":
        replacement["synthetic_acceptance_length"] = 999
    if change == "token-budget":
        replacement["num_speculative_tokens"] = 20
    request = {
        "version": 1,
        "remove_args": ["--speculative-config"],
        "append_args": ["--speculative-config", json.dumps(replacement)],
    }
    if change == "drop":
        request["append_args"] = []
    elif change == "duplicate":
        request["remove_args"] = []
    elif change == "not-object":
        request["append_args"][-1] = "[]"
    with pytest.raises(ValueError, match="golden|speculative-config"):
        prepare_server_launch(
            argv, dict(os.environ), request, "vllm", tmp_path, server_spec=spec
        )
    assert not (tmp_path / "agentx_server_launch.json").exists()


def test_vllm_candidate_can_tune_other_speculative_settings(tmp_path):
    golden = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "rejection_sample_method": "synthetic",
        "synthetic_acceptance_length": 2.4,
    }
    argv = [sys.executable, "--speculative-config", json.dumps(golden)]
    request = {
        "version": 1,
        "remove_args": ["--speculative-config"],
        "append_args": [
            "--speculative-config",
            json.dumps({**golden, "enforce_eager": True}),
        ],
    }
    spec = {
        "argv": argv,
        "framework": "vllm",
        "golden_acceptance_overrides": ["official"],
    }
    actual, _, _ = prepare_server_launch(
        argv, dict(os.environ), request, "vllm", tmp_path, server_spec=spec
    )
    assert json.loads(actual[-1])["enforce_eager"] is True


def test_sglang_candidate_cannot_change_golden_curve_inputs(tmp_path):
    argv = [
        sys.executable,
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        "3",
    ]
    spec = {
        "argv": argv,
        "framework": "sglang",
        "golden_acceptance_overrides": ["official"],
    }
    with pytest.raises(ValueError, match="golden"):
        prepare_server_launch(
            argv,
            dict(os.environ),
            {
                "version": 1,
                "remove_args": ["--speculative-num-steps"],
                "append_args": ["--speculative-num-steps", "10"],
            },
            "sglang",
            tmp_path,
            server_spec=spec,
        )


def _sglang_argv(*extra):
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        "test/model",
        *extra,
    ]


@pytest.mark.parametrize(
    "recipe_watchdog,expected",
    [((), "1800"), (("--watchdog-timeout", "3600"), "3600")],
)
def test_sglang_recipe_without_a_watchdog_gets_the_default(
    tmp_path, recipe_watchdog, expected
):
    """SGLang's own watchdog is 300 s, which a first prefill that builds a JIT module outlives."""
    spec = {"argv": _sglang_argv(*recipe_watchdog)}
    argv, _env, _evidence = prepare_server_launch(
        spec["argv"],
        {"PATH": os.environ["PATH"]},
        {"version": 1},
        "sglang",
        tmp_path,
        server_spec=spec,
    )
    assert argv[argv.index("--watchdog-timeout") + 1] == expected
    assert argv.count("--watchdog-timeout") == 1


def test_sglang_candidate_watchdog_is_left_alone(tmp_path):
    spec = {"argv": _sglang_argv("--watchdog-timeout", "3600")}
    argv, _env, _evidence = prepare_server_launch(
        spec["argv"],
        {"PATH": os.environ["PATH"]},
        {"version": 1, "append_args": ["--watchdog-timeout", "600"]},
        "sglang",
        tmp_path,
        server_spec=spec,
    )
    assert argv[-2:] == ["--watchdog-timeout", "600"]


def test_vllm_step_timeout_default_yields_to_every_other_layer(tmp_path):
    """The default is laid under the environment, so the recipe, the candidate and an export all win."""
    name = "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"
    spec = {
        "argv": [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", "test/model"]
    }

    def prepare(environment, overrides):
        return prepare_server_launch(
            spec["argv"], environment, overrides, "vllm", tmp_path, server_spec=spec
        )[1]

    base = {"PATH": os.environ["PATH"]}
    assert prepare(base, {"version": 1})[name] == "1800"
    assert prepare({**base, name: "900"}, {"version": 1})[name] == "900"
    assert prepare(base, {"version": 1, "env": {name: "600"}})[name] == "600"
    assert name not in prepare({**base, name: "900"}, {"version": 1, "unset_env": [name]})


def test_sglang_launch_gets_no_vllm_step_timeout(tmp_path):
    spec = {"argv": _sglang_argv()}
    _argv, env, _evidence = prepare_server_launch(
        spec["argv"],
        {"PATH": os.environ["PATH"]},
        {"version": 1},
        "sglang",
        tmp_path,
        server_spec=spec,
    )
    assert "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS" not in env
