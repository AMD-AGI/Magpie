import pytest

# Opt out with ``@pytest.mark.real_tracelens_patch``.
TRACELENS_LAYERS = {
    "sglang": {
        "args": ["--enable-profile-cuda-graph"],
        "env": {
            "SGLANG_PROFILE_WITH_STACK": "True",
            "SGLANG_PROFILE_RECORD_SHAPES": "True",
            "SGLANG_GRAPH_BATCH_CAPTURE": "True",
            "TRACELENS_SHAPE_DISCOVERY": "1",
        },
        "env_prepend": {"PYTHONPATH": ["/opt/tracelens/tools/generic_shape_profiler"]},
        "profile_request": {
            "detailed_annotations": True,
            "record_shapes": True,
            "with_stack": True,
        },
    },
    "vllm": {
        "profiler_config": {
            "capture_torch_profiler": True,
            "detailed_trace_annotation": True,
            "torch_profiler_record_shapes": True,
            "torch_profiler_with_stack": True,
        },
    },
    "atom": {
        "args": ["--mark-trace"],
        "env": {"ATOM_PROFILER_MORE": "1", "ATOM_ENABLE_DETAILED_ANNOTATION": "1"},
    },
}


def tracelens_result(framework, ready=True, **layer):
    base = {
        "args": [],
        "env": {},
        "env_prepend": {},
        "profiler_config": {},
        "profiler_config_dirs": {},
        "profile_request": {},
    }
    base.update(TRACELENS_LAYERS.get(framework, {}))
    base.update(layer)
    return {
        "ready": ready,
        "summary": f"{framework}: stub",
        "degraded": [] if ready else ["detailed_annotations: not supported"],
        "patch_status": "applied",
        "tracelens_commit": "0" * 40,
        "enabled": ["detailed_annotations"] if ready else [],
        "unavailable": {} if ready else {"detailed_annotations": "not supported"},
        "layer": base,
    }


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_tracelens_patch: run the real TraceLens capability step"
    )


@pytest.fixture(autouse=True)
def _stub_tracelens_capabilities(request, monkeypatch):
    if request.node.get_closest_marker("real_tracelens_patch"):
        return
    from Magpie.modes.benchmark.tracelens_inference import TraceLensInferencePipeline

    def capabilities(self, workspace, runtime=None):
        return tracelens_result(self.config.framework), {}

    monkeypatch.setattr(
        TraceLensInferencePipeline, "_tracelens_capabilities", capabilities
    )
