"""Vector kernels run by VectorProcService.

The "vector processor" is simulated by splitting each array into `lanes`
contiguous chunks and processing the chunks in parallel threads (NumPy releases
the GIL inside its kernels). Element-wise ops concatenate chunk results;
reductions combine partial results (a parallel reduction).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Op:
    inputs: tuple[str, ...]
    scalars: tuple[str, ...]
    kind: str  # "map" | "reduce"
    chunk: Callable[[dict, dict], np.ndarray]
    combine: Callable[[np.ndarray], np.ndarray] | None = None
    reference: Callable[[dict, dict], np.ndarray] | None = None  # plain NumPy, for verification


OPS: dict[str, Op] = {
    "add": Op(("x", "y"), (), "map", lambda a, s: a["x"] + a["y"], reference=lambda a, s: a["x"] + a["y"]),
    "multiply": Op(("x", "y"), (), "map", lambda a, s: a["x"] * a["y"], reference=lambda a, s: a["x"] * a["y"]),
    "saxpy": Op(
        ("x", "y"), ("a",), "map",
        lambda a, s: s["a"] * a["x"] + a["y"],
        reference=lambda a, s: s["a"] * a["x"] + a["y"],
    ),
    "dot": Op(
        ("x", "y"), (), "reduce",
        lambda a, s: np.dot(a["x"], a["y"]), np.sum,
        reference=lambda a, s: np.dot(a["x"], a["y"]),
    ),
    "sum": Op(("x",), (), "reduce", lambda a, s: np.sum(a["x"]), np.sum, reference=lambda a, s: np.sum(a["x"])),
    "norm": Op(
        ("x",), (), "reduce",
        lambda a, s: np.dot(a["x"], a["x"]), lambda p: np.sqrt(np.sum(p)),
        reference=lambda a, s: np.linalg.norm(a["x"]),
    ),
}


def validate(op_name: str, arrays: dict[str, np.ndarray], scalars: dict, length: int) -> None:
    if op_name not in OPS:
        raise ValueError(f"unknown op {op_name!r}; choose from {sorted(OPS)}")
    op = OPS[op_name]
    missing = [k for k in op.inputs if k not in arrays]
    if missing:
        raise ValueError(f"missing input arrays {missing}")
    for k in op.inputs:
        if arrays[k].ndim != 1 or arrays[k].shape[0] != length:
            raise ValueError(f"array {k!r} must be 1-D with length {length}")
    missing_s = [k for k in op.scalars if k not in scalars]
    if missing_s:
        raise ValueError(f"missing scalar parameters {missing_s}")


def run_parallel(op_name: str, arrays: dict[str, np.ndarray], scalars: dict, lanes: int) -> np.ndarray:
    op = OPS[op_name]
    n = len(arrays[op.inputs[0]])
    lanes = max(1, min(int(lanes), n))
    edges = np.linspace(0, n, lanes + 1, dtype=np.int64)

    def work(i: int):
        s, e = edges[i], edges[i + 1]
        return op.chunk({k: arrays[k][s:e] for k in op.inputs}, scalars)

    with ThreadPoolExecutor(max_workers=lanes) as ex:
        parts = list(ex.map(work, range(lanes)))
    if op.kind == "map":
        return np.concatenate(parts)
    return np.asarray(op.combine(np.asarray(parts)))


def reference(op_name: str, arrays: dict[str, np.ndarray], scalars: dict) -> np.ndarray:
    return np.asarray(OPS[op_name].reference(arrays, scalars))
