"""Service Registry (a small UDDI / Consul-style directory).

Providers publish *what* they offer (an interface name + version) and *where*
(a base URL + the URL of their machine-readable contract, OpenAPI). Consumers
look services up by interface, never by hard-coded address. Entries carry a TTL
and disappear if the provider stops heartbeating, so dead providers are not
handed out.

Run:  python -m soa.registry --port 8500
"""
from __future__ import annotations

import argparse
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .common import get_logger

log = get_logger("Registry")


class Registration(BaseModel):
    name: str = Field(..., examples=["VectorProcService@LabA"])
    interface: str = Field(..., examples=["VectorProcessing"])
    version: str = "1"
    url: str = Field(..., examples=["http://127.0.0.1:8601"])
    ttl: float = Field(10.0, gt=0, le=300)
    metadata: dict = {}


def create_app() -> FastAPI:
    app = FastAPI(title="Service Registry", version="1.0")
    services: dict[str, dict] = {}

    def alive(e: dict) -> bool:
        return time.time() - e["last_seen"] <= e["ttl"]

    @app.post("/registry/services", status_code=201)
    def register(reg: Registration):
        # idempotent: same name + url -> same id
        for sid, e in services.items():
            if e["name"] == reg.name and e["url"] == reg.url:
                e.update(reg.model_dump(), last_seen=time.time())
                return {"id": sid}
        sid = uuid.uuid4().hex[:12]
        services[sid] = {
            **reg.model_dump(),
            "id": sid,
            "contract": reg.url.rstrip("/") + "/openapi.json",
            "registered_at": time.time(),
            "last_seen": time.time(),
        }
        log.info(f"+ {reg.name} [{reg.interface}/v{reg.version}] at {reg.url}")
        return {"id": sid}

    @app.put("/registry/services/{sid}/heartbeat")
    def heartbeat(sid: str):
        e = services.get(sid)
        if e is None:
            raise HTTPException(404, "unknown service id; re-register")
        e["last_seen"] = time.time()
        return {"ok": True}

    @app.delete("/registry/services/{sid}")
    def deregister(sid: str):
        e = services.pop(sid, None)
        if e:
            log.info(f"- {e['name']}")
        return {"removed": e is not None}

    @app.get("/registry/services")
    def find(interface: str | None = None, version: str | None = None):
        out = []
        for e in services.values():
            if not alive(e):
                continue
            if interface and e["interface"] != interface:
                continue
            if version and e["version"] != version:
                continue
            out.append({k: v for k, v in e.items() if k != "last_seen"})
        return sorted(out, key=lambda e: e["name"])

    @app.get("/health")
    def health():
        return {"status": "ok", "services": sum(alive(e) for e in services.values())}

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8500)
    a = p.parse_args()
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
