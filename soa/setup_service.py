"""SetupComputation - the client-side service that drives a remote vector computation.

Implements the upper pool of the workflow (slide 82). The control flow lives in
workflow.yaml and is executed by soa/engine.py; this module only supplies the
activities (one per workflow step) and the HTTP API:

    POST /v1/jobs                        submit a computation (returns job_id, runs asynchronously)
    GET  /v1/jobs/{job_id}               status, chosen provider, event history, result summary
    POST /v1/callbacks/{job_id}/results  the "Return results" message from VectorProcService

Run:  python -m soa.setup_service --port 8700 --registry http://127.0.0.1:8500
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import kernels
from .common import (
    ChecksumError,
    ServiceUnavailable,
    decode_array,
    discover,
    encode_array,
    get_logger,
    registry_lifespan,
    request_with_retry,
)
from .engine import Workflow, WorkflowEngine, WorkflowFailed

ROOT = Path(__file__).resolve().parent.parent
PENALTY_SECONDS = 30.0   # a provider that failed Initialise is tried last for this long


class JobRequest(BaseModel):
    op: str = Field("saxpy", examples=["saxpy", "dot", "add", "multiply", "sum", "norm"])
    length: int = Field(100_000, gt=0, le=5_000_000)
    dtype: str = Field("float64", pattern="^(float32|float64)$")
    scalars: dict[str, float] = {"a": 2.0}
    seed: int = 0
    min_lanes: int = Field(1, ge=1)
    timeout: float = Field(30.0, gt=0, description="seconds to wait for results before restarting")
    verify: bool = True


@dataclass
class JobContext:
    job_id: str
    req: JobRequest
    arrays: dict = field(default_factory=dict)
    status: str = "PENDING"
    provider: dict | None = None
    offer: dict | None = None
    allocation_id: str | None = None
    restarts: int = 0
    tried: list = field(default_factory=list)
    history: list = field(default_factory=list)
    result_summary: dict | None = None
    error: str | None = None
    submitted: float = field(default_factory=time.time)
    finished: float | None = None


def make_inputs(req: JobRequest) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(req.seed)
    return {k: rng.standard_normal(req.length).astype(req.dtype) for k in kernels.OPS[req.op].inputs}


def create_app(registry_url: str, public_url: str, results_dir: Path, workflow_path: Path,
               poll_interval: float = 2.0) -> FastAPI:
    log = get_logger("SetupComputation")
    workflow = Workflow.from_yaml(workflow_path)
    jobs: dict[str, JobContext] = {}
    waiters: dict[str, asyncio.Future] = {}
    penalty: dict[str, float] = {}  # provider url -> penalised until
    results_dir.mkdir(parents=True, exist_ok=True)

    registration = {"name": "SetupComputation", "interface": "ComputationSetup", "version": "1",
                    "url": public_url, "ttl": 6, "metadata": {"workflow": workflow.name}}
    app = FastAPI(title="SetupComputation", version="1.0",
                  lifespan=registry_lifespan(registry_url, registration, log))

    def http():
        return app.state.http

    # ------------------------------ activities ------------------------------ #
    async def request_processor(ctx: JobContext) -> str:
        providers = await discover(http(), registry_url, "VectorProcessing")
        now = time.time()
        providers.sort(key=lambda p: (penalty.get(p["url"], 0) > now, p["name"]))
        for p in providers:
            try:
                r = await request_with_retry(http(), "POST", f"{p['url']}/v1/availability",
                                             json={"job_id": ctx.job_id, "min_lanes": ctx.req.min_lanes})
            except ServiceUnavailable:
                continue  # provider unreachable: try the next one
            body = r.json()
            if r.status_code == 200 and body.get("available"):
                ctx.provider, ctx.offer = p, body
                ctx.tried.append(p["name"])
                return "ok"
        return "no_processor"

    async def setup_job_parameters(ctx: JobContext) -> str:
        p = ctx.provider
        body = {"offer_id": ctx.offer["offer_id"], "job_id": ctx.job_id, "op": ctx.req.op,
                "length": ctx.req.length, "scalars": ctx.req.scalars,
                "callback_url": f"{public_url}/v1/callbacks/{ctx.job_id}/results"}
        key = f"{ctx.job_id}:{ctx.restarts}:allocate"  # same key on retry -> no double booking
        try:
            r = await request_with_retry(http(), "POST", f"{p['url']}/v1/allocations", json=body,
                                         headers={"Idempotency-Key": key})
        except ServiceUnavailable:
            return "rejected"
        if r.status_code == 422:
            raise ValueError(f"job parameters rejected by provider: {r.json().get('detail')}")
        if r.status_code != 201:
            return "rejected"
        ctx.allocation_id = r.json()["allocation_id"]
        return "ok"

    async def download_data(ctx: JobContext) -> str:
        if not ctx.arrays:
            ctx.arrays = make_inputs(ctx.req)
        payload = {"arrays": {k: encode_array(v) for k, v in ctx.arrays.items()}}
        try:
            r = await request_with_retry(http(), "PUT",
                                         f"{ctx.provider['url']}/v1/allocations/{ctx.allocation_id}/data",
                                         json=payload)
        except ServiceUnavailable:
            r = None
        if r is None or r.status_code != 200:
            penalty[ctx.provider["url"]] = time.time() + PENALTY_SECONDS
            return "fail"
        return "ok"

    async def start_computation(ctx: JobContext) -> str:
        waiters[ctx.job_id] = asyncio.get_running_loop().create_future()  # before the call: no race
        try:
            r = await request_with_retry(http(), "POST",
                                         f"{ctx.provider['url']}/v1/allocations/{ctx.allocation_id}/compute")
        except ServiceUnavailable:
            return "rejected"
        return "ok" if r.status_code == 202 else "rejected"

    async def store_results(ctx: JobContext) -> str:
        fut = waiters[ctx.job_id]
        url = f"{ctx.provider['url']}/v1/allocations/{ctx.allocation_id}/results"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ctx.req.timeout
        payload, via = None, None
        while payload is None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                penalty[ctx.provider["url"]] = time.time() + PENALTY_SECONDS
                return "lost"
            try:  # normal path: wait for the provider's Return results callback
                payload = await asyncio.wait_for(asyncio.shield(fut), timeout=min(poll_interval, remaining))
                via = "callback"
            except asyncio.TimeoutError:  # fallback: poll, in case the callback was lost
                try:
                    r = await request_with_retry(http(), "GET", url)
                except ServiceUnavailable:
                    continue
                if r.status_code == 200:
                    payload, via = r.json(), "poll"
                elif r.status_code == 404:
                    penalty[ctx.provider["url"]] = time.time() + PENALTY_SECONDS
                    return "lost"
        waiters.pop(ctx.job_id, None)
        if payload["status"] != "DONE":
            log.info(f"job={ctx.job_id} provider reported failure: {payload.get('error')}")
            return "lost"
        try:
            result = decode_array(payload["result"])
        except (ChecksumError, ValueError):
            return "lost"
        summary = {"shape": list(result.shape), "dtype": str(result.dtype), "delivered_via": via,
                   **payload.get("info", {})}
        if result.size <= 4:
            summary["value"] = result.tolist()
        if ctx.req.verify:
            ref = kernels.reference(ctx.req.op, ctx.arrays, ctx.req.scalars)
            tol = 1e-4 if ctx.req.dtype == "float32" else 1e-9
            summary["verified"] = bool(np.allclose(result, ref, rtol=tol, atol=tol))
        out = results_dir / ctx.job_id
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "result.npy", result)
        (out / "result.json").write_text(json.dumps(summary, indent=2))
        ctx.result_summary = summary
        ctx.allocation_id = None  # provider already freed the processor
        return "ok"

    async def report_completion(ctx: JobContext) -> str:
        ctx.status = "COMPLETED"
        log.info(f"job={ctx.job_id} COMPLETED on {ctx.provider['name']} after {ctx.restarts} restart(s); "
                 f"result -> {results_dir / ctx.job_id}")
        return "ok"

    async def restart(ctx: JobContext) -> str:
        ctx.restarts += 1
        ctx.offer = None
        delay = min(0.25 * 2 ** (ctx.restarts - 1), 4.0) * random.uniform(0.8, 1.2)  # backoff + jitter
        await asyncio.sleep(delay)
        return "ok"

    async def release_resources(ctx: JobContext) -> str:  # compensation for setup_job_parameters
        if ctx.allocation_id:
            aid, ctx.allocation_id = ctx.allocation_id, None
            await request_with_retry(http(), "DELETE", f"{ctx.provider['url']}/v1/allocations/{aid}")
        return "ok"

    activities = {f.__name__: f for f in (request_processor, setup_job_parameters, download_data,
                                          start_computation, store_results, report_completion,
                                          restart, release_resources)}

    async def run_job(ctx: JobContext):
        def on_event(ev):
            ev = {**ev, "provider": ctx.provider["name"] if ctx.provider else None}
            ctx.history.append(ev)
            if ev["type"] == "StepCompleted":
                log.info(f"job={ctx.job_id} [{ev['label']}] -> {ev['outcome']}")
            elif ev["type"] in ("Compensated", "WorkflowFailed", "StepFailed"):
                log.info(f"job={ctx.job_id} {ev['type']} {ev.get('activity') or ev.get('reason') or ev.get('error')}")

        ctx.status = "RUNNING"
        engine = WorkflowEngine(workflow, activities, on_event)
        try:
            await engine.run(ctx)
        except WorkflowFailed as e:
            ctx.status, ctx.error = "FAILED", str(e)
        except Exception as e:  # defensive: never leave a job RUNNING
            ctx.status, ctx.error = "FAILED", repr(e)
        finally:
            ctx.finished = time.time()
            waiters.pop(ctx.job_id, None)
            out = results_dir / ctx.job_id
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "history.jsonl", "w") as f:
                for ev in ctx.history:
                    f.write(json.dumps(ev) + "\n")

    # ------------------------------ HTTP API ------------------------------ #
    @app.post("/v1/jobs", status_code=202)
    async def submit(req: JobRequest):
        if req.op not in kernels.OPS:
            raise HTTPException(422, f"unknown op; choose from {sorted(kernels.OPS)}")
        ctx = JobContext(uuid.uuid4().hex[:10], req)
        jobs[ctx.job_id] = ctx
        asyncio.create_task(run_job(ctx))
        return {"job_id": ctx.job_id, "status": ctx.status}

    def view(ctx: JobContext, full: bool) -> dict:
        d = {"job_id": ctx.job_id, "op": ctx.req.op, "length": ctx.req.length, "status": ctx.status,
             "provider": ctx.provider["name"] if ctx.provider else None, "restarts": ctx.restarts,
             "result": ctx.result_summary, "error": ctx.error,
             "elapsed": round((ctx.finished or time.time()) - ctx.submitted, 3)}
        if full:
            d["history"] = ctx.history
        return d

    @app.get("/v1/jobs")
    async def list_jobs():
        return [view(c, False) for c in jobs.values()]

    @app.get("/v1/jobs/{job_id}")
    async def get_job(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404, "unknown job")
        return view(jobs[job_id], True)

    @app.post("/v1/callbacks/{job_id}/results")
    async def results_callback(job_id: str, payload: dict):
        ctx, fut = jobs.get(job_id), waiters.get(job_id)
        if ctx is None or fut is None or fut.done() or payload.get("allocation_id") != ctx.allocation_id:
            return {"accepted": False}  # late/stale message (e.g. from before a restart): ignore
        fut.set_result(payload)
        return {"accepted": True}

    @app.post("/admin/reset-penalties")
    async def reset_penalties():
        penalty.clear()
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"status": "ok", "jobs": len(jobs)}

    return app


def main():
    p = argparse.ArgumentParser(description="SetupComputation service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8700)
    p.add_argument("--registry", default="http://127.0.0.1:8500")
    p.add_argument("--public-url", default=None)
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--workflow", default=str(ROOT / "workflow.yaml"))
    a = p.parse_args()
    url = a.public_url or f"http://{a.host}:{a.port}"
    app = create_app(a.registry, url, Path(a.results_dir), Path(a.workflow))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
