"""VectorProcService - a vector-processing computer offered as a service.

Implements the lower pool of the workflow (slide 82):

    Check Availability -> Allocate resources -> Initialise -> Compute -> Return results

Each step is one operation of the service contract (see /docs once running).
The provider enforces its own workflow order with a per-allocation state machine:

    (offer) --allocate--> ALLOCATED --initialise--> INITIALISED --compute--> COMPUTING
            --> DONE --callback ok--> RETURNED        (any) --release/lease expiry--> RELEASED/EXPIRED

Robustness additions (not in the slide):
* Check Availability returns a short-lived *offer* that reserves a processor, so
  the "check" and the later "allocate" cannot race with another client.
* Allocations hold a *lease*; if a client disappears, the processor is reclaimed.
* Allocate honours an Idempotency-Key so a retried request never double-books.
* DELETE /allocations/{id} is the compensating action used by the client's saga.

Run:  python -m soa.vectorproc_service --port 8601 --name LabA --processors 2 --lanes 4
"""
from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import kernels
from .common import (
    ChecksumError,
    RetryPolicy,
    ServiceUnavailable,
    decode_array,
    encode_array,
    get_logger,
    registry_lifespan,
    request_with_retry,
)

INTERFACE = "VectorProcessing"
OFFER_TTL = 10.0      # seconds a processor is held after Check Availability
LEASE_TTL = 30.0      # seconds an allocation lives without client activity
RETENTION = 300.0     # seconds finished results stay available for polling


# ------------------------------- contract --------------------------------- #
class AvailabilityRequest(BaseModel):
    job_id: str
    min_lanes: int = Field(1, ge=1)


class AllocateRequest(BaseModel):
    offer_id: str
    job_id: str
    op: str = Field(..., examples=["saxpy"])
    length: int = Field(..., gt=0, le=50_000_000)
    scalars: dict[str, float] = {}
    callback_url: str | None = None


class EncodedArray(BaseModel):
    dtype: str
    shape: list[int]
    b64: str
    sha256: str


class InitialiseRequest(BaseModel):
    arrays: dict[str, EncodedArray]


class Faults(BaseModel):
    """Deterministic fault injection, used by the demo and the tests."""
    busy_next: int = Field(0, ge=0, description="answer 'no processor' to the next N availability checks")
    fail_init_next: int = Field(0, ge=0, description="fail the next N Initialise calls")
    compute_delay: float = Field(0.0, ge=0, description="extra seconds each Compute takes")


# ------------------------------- state ------------------------------------ #
@dataclass
class Processor:
    id: str
    lanes: int
    allocation: str | None = None
    offer: str | None = None


@dataclass
class Allocation:
    id: str
    job_id: str
    processor_id: str
    lanes: int
    op: str
    length: int
    scalars: dict
    callback_url: str | None
    status: str = "ALLOCATED"
    lease_expires: float = 0.0
    arrays: dict | None = None
    result: dict | None = None
    info: dict = field(default_factory=dict)
    error: str | None = None
    finished_at: float | None = None


def create_app(name: str, processors: int, lanes: int, registry_url: str, public_url: str, location: str) -> FastAPI:
    log = get_logger(f"VectorProc@{name}")
    procs = {f"{name}-P{i}": Processor(f"{name}-P{i}", lanes) for i in range(processors)}
    offers: dict[str, dict] = {}
    allocs: dict[str, Allocation] = {}
    idem: dict[str, dict] = {}
    faults = Faults()
    lock = asyncio.Lock()

    def free_processor(a: Allocation):
        p = procs.get(a.processor_id)
        if p and p.allocation == a.id:
            p.allocation = None

    async def reaper():
        while True:
            await asyncio.sleep(0.5)
            now = time.time()
            async with lock:
                for oid, o in list(offers.items()):
                    if o["expires"] < now:
                        offers.pop(oid)
                        if procs[o["processor_id"]].offer == oid:
                            procs[o["processor_id"]].offer = None
                for a in list(allocs.values()):
                    if a.status in ("ALLOCATED", "INITIALISED") and a.lease_expires < now:
                        a.status = "EXPIRED"
                        a.arrays = None
                        free_processor(a)
                        log.info(f"lease expired: {a.id} (job {a.job_id}) -> processor reclaimed")
                    elif a.finished_at and now - a.finished_at > RETENTION:
                        allocs.pop(a.id, None)

    async def on_start(app):
        app.state.reaper = asyncio.create_task(reaper())

    async def on_stop(app):
        app.state.reaper.cancel()

    registration = {
        "name": f"VectorProcService@{name}",
        "interface": INTERFACE,
        "version": "1",
        "url": public_url,
        "ttl": 6,
        "metadata": {"location": location, "processors": processors, "lanes_per_processor": lanes,
                     "ops": sorted(kernels.OPS)},
    }
    app = FastAPI(
        title=f"VectorProcService ({name})", version="1.0",
        lifespan=registry_lifespan(registry_url, registration, log, on_start, on_stop),
    )

    def get_alloc(aid: str) -> Allocation:
        a = allocs.get(aid)
        if a is None:
            raise HTTPException(404, "unknown allocation")
        return a

    # ---------------- Step 1: Check Availability ---------------- #
    @app.post("/v1/availability")
    async def check_availability(req: AvailabilityRequest):
        async with lock:
            if faults.busy_next > 0:
                faults.busy_next -= 1
                log.info(f"[Check Availability] job={req.job_id} -> none (injected busy)")
                return {"available": False, "retry_after": 1.0, "free": 0}
            free = [p for p in procs.values() if p.allocation is None and p.offer is None and p.lanes >= req.min_lanes]
            if not free:
                log.info(f"[Check Availability] job={req.job_id} -> none free")
                return {"available": False, "retry_after": 1.0, "free": 0}
            p = free[0]
            oid = uuid.uuid4().hex[:12]
            offers[oid] = {"processor_id": p.id, "expires": time.time() + OFFER_TTL, "job_id": req.job_id}
            p.offer = oid
            log.info(f"[Check Availability] job={req.job_id} -> offer {oid} on {p.id}")
            return {"available": True, "offer_id": oid, "processor_id": p.id, "lanes": p.lanes,
                    "expires_in": OFFER_TTL, "free": len(free) - 1}

    # ---------------- Step 2: Allocate resources ---------------- #
    @app.post("/v1/allocations", status_code=201)
    async def allocate(req: AllocateRequest, idempotency_key: str | None = Header(None)):
        async with lock:
            if idempotency_key and idempotency_key in idem:
                return idem[idempotency_key]
            if req.op not in kernels.OPS:
                raise HTTPException(422, f"unknown op {req.op!r}")
            missing = [s for s in kernels.OPS[req.op].scalars if s not in req.scalars]
            if missing:
                raise HTTPException(422, f"missing scalars {missing}")
            o = offers.pop(req.offer_id, None)
            if o is None or o["expires"] < time.time() or o["job_id"] != req.job_id:
                raise HTTPException(409, "offer unknown or expired; check availability again")
            p = procs[o["processor_id"]]
            p.offer = None
            aid = uuid.uuid4().hex[:12]
            a = Allocation(aid, req.job_id, p.id, p.lanes, req.op, req.length, dict(req.scalars),
                           req.callback_url, lease_expires=time.time() + LEASE_TTL)
            allocs[aid] = a
            p.allocation = aid
            body = {"allocation_id": aid, "processor_id": p.id, "lanes": p.lanes, "lease_seconds": LEASE_TTL}
            if idempotency_key:
                idem[idempotency_key] = body
            log.info(f"[Allocate resources] job={req.job_id} alloc={aid} {p.id} op={req.op} n={req.length}")
            return body

    # ---------------- Step 3: Initialise (receive data) ---------------- #
    @app.put("/v1/allocations/{aid}/data")
    async def initialise(aid: str, req: InitialiseRequest):
        async with lock:
            a = get_alloc(aid)
            if a.status == "INITIALISED":
                return {"status": "INITIALISED"}  # idempotent retry
            if a.status != "ALLOCATED":
                raise HTTPException(409, f"cannot initialise in state {a.status}")
            a.lease_expires = time.time() + LEASE_TTL
            inject = faults.fail_init_next > 0
            if inject:
                faults.fail_init_next -= 1
        if inject:
            log.info(f"[Initialise] alloc={aid} -> FAIL (injected)")
            return JSONResponse({"outcome": "fail", "reason": "initialisation fault (injected)"}, 422)
        try:
            arrays = {k: decode_array(v.model_dump()) for k, v in req.arrays.items()}
            kernels.validate(a.op, arrays, a.scalars, a.length)
        except (ChecksumError, ValueError) as e:
            log.info(f"[Initialise] alloc={aid} -> FAIL ({e})")
            return JSONResponse({"outcome": "fail", "reason": str(e)}, 422)
        async with lock:
            if a.status != "ALLOCATED":  # released or expired while we were decoding
                raise HTTPException(409, f"cannot initialise in state {a.status}")
            a.arrays = arrays
            a.status = "INITIALISED"
        log.info(f"[Initialise] alloc={aid} -> OK ({', '.join(arrays)} loaded)")
        return {"status": "INITIALISED"}

    # ---------------- Step 4: Compute, then Return results ---------------- #
    async def run_compute(a: Allocation):
        t0 = time.perf_counter()
        try:
            if faults.compute_delay:
                await asyncio.sleep(faults.compute_delay)
            result = await asyncio.to_thread(kernels.run_parallel, a.op, a.arrays, a.scalars, a.lanes)
            payload_result, err = encode_array(np.asarray(result)), None
        except Exception as e:  # computation error is reported, not raised
            payload_result, err = None, repr(e)
        async with lock:
            if a.status != "COMPUTING":  # released/cancelled meanwhile
                return
            a.status = "DONE" if err is None else "FAILED"
            a.result, a.error = payload_result, err
            a.arrays = None
            a.finished_at = time.time()
            a.info = {"processor_id": a.processor_id, "lanes": a.lanes,
                      "compute_seconds": round(time.perf_counter() - t0, 4), "provider": name}
            free_processor(a)
        log.info(f"[Compute] alloc={a.id} finished {a.status} in {a.info['compute_seconds']}s on {a.lanes} lanes")
        await return_results(a)

    async def return_results(a: Allocation):
        if not a.callback_url:
            return
        try:
            r = await request_with_retry(app.state.http, "POST", a.callback_url, json=results_body(a),
                                         policy=RetryPolicy(max_attempts=5))
            if r.status_code < 300 and a.status == "DONE":
                a.status = "RETURNED"
            log.info(f"[Return results] alloc={a.id} -> client answered {r.status_code}")
        except ServiceUnavailable as e:
            log.warning(f"[Return results] callback failed, result kept for polling: {e}")

    def results_body(a: Allocation) -> dict:
        return {"allocation_id": a.id, "job_id": a.job_id,
                "status": "FAILED" if a.status == "FAILED" else "DONE",
                "result": a.result, "error": a.error, "info": a.info}

    @app.post("/v1/allocations/{aid}/compute", status_code=202)
    async def compute(aid: str):
        async with lock:
            a = get_alloc(aid)
            if a.status in ("COMPUTING", "DONE", "RETURNED", "FAILED"):
                return {"status": a.status}  # idempotent
            if a.status != "INITIALISED":
                raise HTTPException(409, f"cannot compute in state {a.status}")
            a.status = "COMPUTING"
        log.info(f"[Compute] alloc={aid} started: {a.op} on {a.lanes} lanes")
        asyncio.create_task(run_compute(a))
        return {"status": "COMPUTING"}

    @app.get("/v1/allocations/{aid}")
    async def status(aid: str):
        a = get_alloc(aid)
        return {"allocation_id": a.id, "job_id": a.job_id, "status": a.status, "processor_id": a.processor_id}

    @app.get("/v1/allocations/{aid}/results")
    async def results(aid: str):
        a = get_alloc(aid)
        if a.status not in ("DONE", "RETURNED", "FAILED"):
            raise HTTPException(409, f"not finished (state {a.status})")
        return results_body(a)

    # ---------------- Compensation: release ---------------- #
    @app.delete("/v1/allocations/{aid}")
    async def release(aid: str):
        async with lock:
            a = allocs.get(aid)
            if a is None:
                return {"released": False}
            if a.status in ("ALLOCATED", "INITIALISED", "COMPUTING"):
                a.status = "RELEASED"
                a.arrays = None
                a.finished_at = time.time()
            free_processor(a)
        log.info(f"[Release] alloc={aid} (compensation)")
        return {"released": True}

    # ---------------- admin / health ---------------- #
    @app.post("/admin/faults")
    async def set_faults(f: Faults):
        nonlocal faults
        faults = f
        return f

    @app.get("/admin/state")
    async def state():
        return {"processors": [vars(p) for p in procs.values()],
                "allocations": {k: a.status for k, a in allocs.items()}}

    @app.get("/health")
    async def health():
        return {"status": "ok", "free": sum(p.allocation is None and p.offer is None for p in procs.values())}

    return app


def main():
    p = argparse.ArgumentParser(description="VectorProcService provider")
    p.add_argument("--name", default="LabA")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8601)
    p.add_argument("--processors", type=int, default=2)
    p.add_argument("--lanes", type=int, default=4, help="parallel lanes (vector width) per processor")
    p.add_argument("--location", default="unspecified")
    p.add_argument("--registry", default="http://127.0.0.1:8500")
    p.add_argument("--public-url", default=None, help="URL other services use to reach this one")
    a = p.parse_args()
    url = a.public_url or f"http://{a.host}:{a.port}"
    app = create_app(a.name, a.processors, a.lanes, a.registry, url, a.location)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
