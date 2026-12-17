"""Tiny consumer-side client: finds SetupComputation through the registry and submits jobs.

CLI example (with the services already running):
    python -m soa.client --registry http://127.0.0.1:8500 --op dot --length 200000
"""
from __future__ import annotations

import argparse
import json
import time

import httpx


def find_setup_service(registry_url: str) -> str:
    services = httpx.get(f"{registry_url}/registry/services", params={"interface": "ComputationSetup"}).json()
    if not services:
        raise RuntimeError("no ComputationSetup service registered")
    return services[0]["url"]


def submit(setup_url: str, **job) -> str:
    r = httpx.post(f"{setup_url}/v1/jobs", json=job)
    r.raise_for_status()
    return r.json()["job_id"]


def wait(setup_url: str, job_id: str, timeout: float = 120) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = httpx.get(f"{setup_url}/v1/jobs/{job_id}").json()
        if j["status"] in ("COMPLETED", "FAILED"):
            return j
        time.sleep(0.2)
    raise TimeoutError(job_id)


def set_faults(provider_url: str, **faults) -> None:
    httpx.post(f"{provider_url}/admin/faults", json=faults).raise_for_status()


def trace(job: dict) -> str:
    """Render the event history as the path taken through the slide's diagram."""
    parts = []
    for ev in job.get("history", []):
        if ev["type"] == "StepCompleted":
            s = ev["label"]
            if ev["outcome"] != "ok":
                s += f" [{ev['outcome']}]"
            parts.append(s)
        elif ev["type"] == "Compensated":
            parts.append(f"<release:{ev['provider']}>")
    return " -> ".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default="http://127.0.0.1:8500")
    p.add_argument("--op", default="saxpy")
    p.add_argument("--length", type=int, default=100_000)
    p.add_argument("--a", type=float, default=2.0, help="scalar for saxpy")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    url = find_setup_service(a.registry)
    jid = submit(url, op=a.op, length=a.length, scalars={"a": a.a}, seed=a.seed)
    job = wait(url, jid)
    print(trace(job))
    print(json.dumps({k: v for k, v in job.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
