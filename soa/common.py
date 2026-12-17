"""Shared building blocks used by every service.

* array wire format (base64 + SHA-256 checksum)
* retry policy with exponential backoff + jitter (for transient faults only)
* registry client and a FastAPI lifespan that registers + heartbeats a service
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import random
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx
import numpy as np

# --------------------------------------------------------------------------- #
# Array wire format
# --------------------------------------------------------------------------- #
ALLOWED_DTYPES = {"float32", "float64", "int32", "int64"}


class ChecksumError(ValueError):
    """Raised when transferred bytes do not match their SHA-256 digest."""


def encode_array(a: np.ndarray) -> dict:
    a = np.ascontiguousarray(a)
    if str(a.dtype) not in ALLOWED_DTYPES:
        raise ValueError(f"dtype {a.dtype} not allowed")
    raw = a.tobytes()
    return {
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "b64": base64.b64encode(raw).decode("ascii"),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def decode_array(d: dict) -> np.ndarray:
    dtype = d.get("dtype")
    if dtype not in ALLOWED_DTYPES:
        raise ValueError(f"dtype {dtype!r} not allowed")
    raw = base64.b64decode(d["b64"], validate=True)
    if hashlib.sha256(raw).hexdigest() != d["sha256"]:
        raise ChecksumError("SHA-256 mismatch: data corrupted in transfer")
    shape = tuple(int(s) for s in d["shape"])
    if len(raw) != int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize:
        raise ValueError("byte length does not match shape/dtype")
    return np.frombuffer(raw, dtype=np.dtype(dtype)).reshape(shape).copy()


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(name)-18s %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# Retries (transient faults only: network errors, 429, 5xx)
# --------------------------------------------------------------------------- #
class ServiceUnavailable(RuntimeError):
    """A remote service could not be reached after all retry attempts."""


@dataclass(frozen=True)
class RetryPolicy:
    initial_interval: float = 0.2
    backoff: float = 2.0
    max_interval: float = 3.0
    max_attempts: int = 4
    jitter: float = 0.2

    def delay(self, attempt: int) -> float:
        base = min(self.initial_interval * self.backoff ** (attempt - 1), self.max_interval)
        return max(0.0, base * (1 + random.uniform(-self.jitter, self.jitter)))


RETRYABLE_STATUS = {429, 500, 502, 503, 504}


async def request_with_retry(
    client: httpx.AsyncClient, method: str, url: str, *, policy: RetryPolicy = RetryPolicy(), **kw
) -> httpx.Response:
    """Send a request; retry transient failures. Business answers (2xx/4xx) are returned as-is."""
    last: object = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            r = await client.request(method, url, **kw)
            if r.status_code not in RETRYABLE_STATUS:
                return r
            last = f"HTTP {r.status_code}"
        except httpx.TransportError as e:
            last = repr(e)
        if attempt < policy.max_attempts:
            await asyncio.sleep(policy.delay(attempt))
    raise ServiceUnavailable(f"{method} {url} failed after {policy.max_attempts} attempts ({last})")


# --------------------------------------------------------------------------- #
# Service registry client + lifespan
# --------------------------------------------------------------------------- #
async def discover(client: httpx.AsyncClient, registry_url: str, interface: str, version: str = "1") -> list[dict]:
    r = await request_with_retry(
        client, "GET", f"{registry_url}/registry/services", params={"interface": interface, "version": version}
    )
    r.raise_for_status()
    return r.json()


def registry_lifespan(
    registry_url: str,
    registration: dict,
    logger: logging.Logger,
    on_start: Callable[[object], Awaitable[None]] | None = None,
    on_stop: Callable[[object], Awaitable[None]] | None = None,
):
    """Register the service on startup, heartbeat every ttl/3, deregister on shutdown."""

    @asynccontextmanager
    async def lifespan(app):
        app.state.http = httpx.AsyncClient(timeout=30)
        sid: str | None = None

        async def heartbeat():
            nonlocal sid
            while True:
                try:
                    if sid is None:
                        r = await app.state.http.post(f"{registry_url}/registry/services", json=registration)
                        r.raise_for_status()
                        sid = r.json()["id"]
                        logger.info(f"registered at registry as {registration['interface']} (id={sid})")
                    else:
                        r = await app.state.http.put(f"{registry_url}/registry/services/{sid}/heartbeat")
                        if r.status_code == 404:  # registry restarted / entry expired -> re-register
                            sid = None
                            continue
                except httpx.HTTPError as e:
                    logger.warning(f"registry not reachable: {e!r}")
                await asyncio.sleep(registration.get("ttl", 10) / 3)

        task = asyncio.create_task(heartbeat())
        if on_start:
            await on_start(app)
        try:
            yield
        finally:
            task.cancel()
            if on_stop:
                await on_stop(app)
            if sid:
                try:
                    await app.state.http.delete(f"{registry_url}/registry/services/{sid}")
                except httpx.HTTPError:
                    pass
            await app.state.http.aclose()

    return lifespan
