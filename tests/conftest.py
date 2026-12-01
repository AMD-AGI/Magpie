import pytest

# What TraceLens's ``tracelens_patch launch`` typically returns for a prepared
# runtime. Tests that exercise the launch call itself opt out with
# ``@pytest.mark.real_tracelens_launch``.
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
        "degraded": [] if ready else ["detailed annotations: not supported"],
        "notes": [],
        "patch_status": "applied",
        "tracelens_commit": "0" * 40,
        "receipt_sha256": None,
        "layer": base,
    }


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "real_tracelens_launch: run the real TraceLens launch step"
    )


@pytest.fixture(autouse=True)
def _stub_tracelens_launch(request, monkeypatch):
    if request.node.get_closest_marker("real_tracelens_launch"):
        return
    from Magpie.modes.benchmark.tracelens_inference import TraceLensInferencePipeline

    def launch(self, workspace, runtime=None):
        return tracelens_result(self.config.framework), {}

    monkeypatch.setattr(TraceLensInferencePipeline, "_tracelens_launch", launch)
