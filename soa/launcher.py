"""Start the whole SOA locally as separate processes (one per service).

Used by run_demo.py and the tests. On real deployments each service is started
on its own machine with the same `python -m soa.<service>` commands plus
--host 0.0.0.0 --public-url http://<reachable-address>:<port>.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class ProviderSpec:
    name: str
    processors: int
    lanes: int
    location: str


DEFAULT_PROVIDERS = [
    ProviderSpec("LabA", processors=2, lanes=4, location="Lab A (Edinburgh, UK)"),
    ProviderSpec("LabB", processors=1, lanes=8, location="Lab B (Taipei, TW)"),
]


class Stack:
    def __init__(self, providers=None, results_dir: Path | None = None, log_dir: Path | None = None,
                 ports: dict | None = None):
        self.providers = providers or DEFAULT_PROVIDERS
        self.results_dir = Path(results_dir or ROOT / "results")
        self.log_dir = Path(log_dir or ROOT / "logs")
        ports = ports or {}
        self.registry_url = f"http://127.0.0.1:{ports.get('registry') or free_port()}"
        self.setup_url = f"http://127.0.0.1:{ports.get('setup') or free_port()}"
        self.provider_urls = {p.name: f"http://127.0.0.1:{ports.get(p.name) or free_port()}" for p in self.providers}
        self.procs: list[subprocess.Popen] = []

    def _spawn(self, name: str, args: list[str]):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        f = open(self.log_dir / f"{name}.log", "w")
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1"}
        self.procs.append(subprocess.Popen([sys.executable, "-m", *args], stdout=f, stderr=subprocess.STDOUT,
                                           env=env, cwd=ROOT))

    @staticmethod
    def _port(url: str) -> str:
        return url.rsplit(":", 1)[1]

    def __enter__(self) -> "Stack":
        self._spawn("registry", ["soa.registry", "--port", self._port(self.registry_url)])
        self._wait(f"{self.registry_url}/health")
        for p in self.providers:
            url = self.provider_urls[p.name]
            self._spawn(f"vectorproc_{p.name}", [
                "soa.vectorproc_service", "--name", p.name, "--port", self._port(url),
                "--processors", str(p.processors), "--lanes", str(p.lanes), "--location", p.location,
                "--registry", self.registry_url])
        self._spawn("setup_computation", [
            "soa.setup_service", "--port", self._port(self.setup_url), "--registry", self.registry_url,
            "--results-dir", str(self.results_dir)])
        # ready when every service has registered itself
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                n = len(httpx.get(f"{self.registry_url}/registry/services", timeout=2).json())
                if n == len(self.providers) + 1:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        self.__exit__()
        raise RuntimeError(f"services did not register in time; see logs in {self.log_dir}")

    def _wait(self, url: str, timeout: float = 20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if httpx.get(url, timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"{url} not healthy")

    def __exit__(self, *exc):
        for p in reversed(self.procs):
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        self.procs.clear()
