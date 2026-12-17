"""System tests: real services in separate processes, talking HTTP through the registry."""
import httpx
import numpy as np
import pytest

from soa import client
from soa.common import encode_array
from soa.launcher import Stack


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    d = tmp_path_factory.mktemp("soa")
    with Stack(results_dir=d / "results", log_dir=d / "logs") as s:
        yield s


@pytest.fixture(autouse=True)
def clean(stack):
    for u in stack.provider_urls.values():
        client.set_faults(u)
    httpx.post(f"{stack.setup_url}/admin/reset-penalties")


def test_services_discoverable_by_interface(stack):
    vp = httpx.get(f"{stack.registry_url}/registry/services", params={"interface": "VectorProcessing"}).json()
    assert {s["name"] for s in vp} == {"VectorProcService@LabA", "VectorProcService@LabB"}
    assert httpx.get(vp[0]["contract"]).json()["info"]["title"].startswith("VectorProcService")


def test_job_completes_and_result_stored(stack):
    setup = client.find_setup_service(stack.registry_url)
    job = client.wait(setup, client.submit(setup, op="dot", length=50_000, seed=7))
    assert job["status"] == "COMPLETED" and job["result"]["verified"]
    assert (stack.results_dir / job["job_id"] / "result.npy").exists()
    assert (stack.results_dir / job["job_id"] / "history.jsonl").exists()


def test_init_failure_moves_to_other_provider(stack):
    client.set_faults(stack.provider_urls["LabA"], fail_init_next=1)
    setup = client.find_setup_service(stack.registry_url)
    job = client.wait(setup, client.submit(setup, op="sum", length=10_000))
    assert job["status"] == "COMPLETED" and job["provider"] == "VectorProcService@LabB" and job["restarts"] == 1
    # LabA's processor was released by compensation
    assert httpx.get(f"{stack.provider_urls['LabA']}/health").json()["free"] == 2


def test_gives_up_and_fails_cleanly_when_no_processor_ever(stack):
    for u in stack.provider_urls.values():
        client.set_faults(u, busy_next=1000)
    setup = client.find_setup_service(stack.registry_url)
    job = client.wait(setup, client.submit(setup, op="sum", length=1000), timeout=60)
    assert job["status"] == "FAILED" and job["restarts"] == 6


def test_provider_contract_rules(stack):
    url = stack.provider_urls["LabB"]
    offer = httpx.post(f"{url}/v1/availability", json={"job_id": "t"}).json()
    body = {"offer_id": offer["offer_id"], "job_id": "t", "op": "sum", "length": 4}
    h = {"Idempotency-Key": "t-1"}
    a1 = httpx.post(f"{url}/v1/allocations", json=body, headers=h).json()
    a2 = httpx.post(f"{url}/v1/allocations", json=body, headers=h).json()
    assert a1 == a2  # retried allocate does not double-book
    aid = a1["allocation_id"]
    assert httpx.post(f"{url}/v1/allocations/{aid}/compute").status_code == 409  # Initialise first
    bad = encode_array(np.ones(4)); bad["sha256"] = "0" * 64
    assert httpx.put(f"{url}/v1/allocations/{aid}/data", json={"arrays": {"x": bad}}).status_code == 422
    assert httpx.delete(f"{url}/v1/allocations/{aid}").json()["released"]
    assert httpx.get(f"{url}/health").json()["free"] == 1
