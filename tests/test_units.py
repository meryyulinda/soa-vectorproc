"""Fast unit tests: kernels and the workflow engine (no network)."""
import asyncio
from pathlib import Path

import numpy as np
import pytest

from soa import kernels
from soa.common import ChecksumError, decode_array, encode_array
from soa.engine import Workflow, WorkflowEngine, WorkflowFailed

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("op", sorted(kernels.OPS))
@pytest.mark.parametrize("lanes", [1, 3, 8])
def test_parallel_kernel_matches_numpy(op, lanes):
    rng = np.random.default_rng(0)
    arrays = {k: rng.standard_normal(10_001) for k in kernels.OPS[op].inputs}
    got = kernels.run_parallel(op, arrays, {"a": 1.7}, lanes)
    np.testing.assert_allclose(got, kernels.reference(op, arrays, {"a": 1.7}), rtol=1e-10)


def test_wire_format_roundtrip_and_checksum():
    a = np.arange(10, dtype="float64")
    enc = encode_array(a)
    assert np.array_equal(decode_array(enc), a)
    enc["sha256"] = "0" * 64
    with pytest.raises(ChecksumError):
        decode_array(enc)


def run_with(outcomes: dict, max_steps=50):
    """Run workflow.yaml with fake activities that return scripted outcomes."""
    wf = Workflow.from_yaml(ROOT / "workflow.yaml")
    calls = []

    def act(name):
        async def f(ctx):
            calls.append(name)
            seq = outcomes.get(name, [])
            return seq.pop(0) if seq else "ok"
        return f

    acts = {n: act(n) for n in [*wf.states, "release_resources"]}
    acts["restart"] = act("restart")
    history = []
    eng = WorkflowEngine(wf, acts, history.append)
    try:
        asyncio.run(eng.run(None))
        return "completed", calls
    except WorkflowFailed:
        return "failed", calls


def test_happy_path_order():
    status, calls = run_with({})
    assert status == "completed"
    assert calls == ["request_processor", "setup_job_parameters", "download_data",
                     "start_computation", "store_results", "report_completion"]


def test_no_processor_restarts_without_compensation():
    status, calls = run_with({"request_processor": ["no_processor"]})
    assert status == "completed"
    assert calls[:3] == ["request_processor", "restart", "request_processor"]
    assert "release_resources" not in calls  # nothing was allocated yet


def test_download_fail_releases_allocation_before_restart():
    status, calls = run_with({"download_data": ["fail"]})
    assert status == "completed"
    i = calls.index("download_data")
    assert calls[i + 1:i + 4] == ["release_resources", "restart", "request_processor"]


def test_restart_is_bounded():
    status, calls = run_with({"request_processor": ["no_processor"] * 100})
    assert status == "failed"
    assert calls.count("restart") == 6  # max_visits in workflow.yaml


def test_hard_error_triggers_rollback():
    wf = Workflow.from_yaml(ROOT / "workflow.yaml")
    calls = []

    def ok(n):
        async def f(ctx):
            calls.append(n)
            if n == "start_computation":
                raise RuntimeError("boom")
            return "ok"
        return f

    eng = WorkflowEngine(wf, {n: ok(n) for n in [*wf.states, "release_resources"]})
    with pytest.raises(WorkflowFailed):
        asyncio.run(eng.run(None))
    assert calls[-1] == "release_resources"
