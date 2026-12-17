"""A small orchestration engine for declarative workflows (a BPMN-lite / saga orchestrator).

The workflow is a state machine read from YAML (see workflow.yaml):

    states:
      <name>:
        label: <text used in the event history>
        next: {<outcome>: <state>, ...}    # exclusive gateway on the activity's outcome
        compensate: <activity>             # registered when the step succeeds (saga)
        rollback: true                     # run all registered compensations before this step
        max_visits: <n>                    # guard against endless loops (e.g. Restart)
        end: true

Each state runs the activity with the same name. An activity is an
`async def activity(ctx) -> str` returning an outcome label ("ok", "fail", ...).
Exceptions mean a hard failure: the engine rolls back (runs compensations in
reverse order) and stops. Every step is appended to an event history, similar
to the event history kept by durable-execution engines such as Temporal.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml

Activity = Callable[[Any], Awaitable[str]]


@dataclass
class State:
    name: str
    label: str
    next: dict[str, str] = field(default_factory=dict)
    compensate: str | None = None
    rollback: bool = False
    max_visits: int | None = None
    end: bool = False


@dataclass
class Workflow:
    name: str
    start: str
    states: dict[str, State]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Workflow":
        spec = yaml.safe_load(Path(path).read_text())
        states = {}
        for n, s in spec["states"].items():
            nxt = s.get("next", {})
            if isinstance(nxt, str):
                nxt = {"ok": nxt}
            states[n] = State(n, s.get("label", n), nxt, s.get("compensate"), bool(s.get("rollback")),
                              s.get("max_visits"), bool(s.get("end")))
        wf = cls(spec["name"], spec["start"], states)
        wf.check()
        return wf

    def check(self) -> None:
        if self.start not in self.states:
            raise ValueError(f"start state {self.start!r} undefined")
        for s in self.states.values():
            for target in s.next.values():
                if target not in self.states:
                    raise ValueError(f"{s.name} -> {target!r}: undefined state")
            if not s.end and not s.next:
                raise ValueError(f"{s.name}: neither end nor next")


class WorkflowFailed(RuntimeError):
    pass


class WorkflowEngine:
    def __init__(self, workflow: Workflow, activities: dict[str, Activity],
                 on_event: Callable[[dict], None] | None = None):
        missing = [n for n in workflow.states if n not in activities]
        missing += [s.compensate for s in workflow.states.values() if s.compensate and s.compensate not in activities]
        if missing:
            raise ValueError(f"no activity registered for {missing}")
        self.wf, self.acts, self.on_event = workflow, activities, on_event or (lambda e: None)

    def _emit(self, history: list, type_: str, **kw) -> None:
        ev = {"seq": len(history) + 1, "ts": round(time.time(), 4), "type": type_, **kw}
        history.append(ev)
        self.on_event(ev)

    async def _rollback(self, ctx, stack: list[str], history: list) -> None:
        while stack:
            comp = stack.pop()
            try:
                await self.acts[comp](ctx)
                self._emit(history, "Compensated", activity=comp)
            except Exception as e:  # compensation is best effort; lease expiry is the backstop
                self._emit(history, "CompensationFailed", activity=comp, error=repr(e))

    async def run(self, ctx) -> list[dict]:
        history: list[dict] = []
        stack: list[str] = []
        visits: dict[str, int] = {}
        name = self.wf.start
        self._emit(history, "WorkflowStarted", workflow=self.wf.name)
        while True:
            st = self.wf.states[name]
            visits[name] = visits.get(name, 0) + 1
            if st.max_visits and visits[name] > st.max_visits:
                await self._rollback(ctx, stack, history)
                self._emit(history, "WorkflowFailed", reason=f"{st.label} exceeded max_visits={st.max_visits}")
                raise WorkflowFailed(f"{st.label} exceeded max_visits={st.max_visits}")
            if st.rollback:
                await self._rollback(ctx, stack, history)
            t0 = time.perf_counter()
            try:
                outcome = await self.acts[name](ctx) or "ok"
            except Exception as e:
                self._emit(history, "StepFailed", state=name, label=st.label, error=repr(e))
                await self._rollback(ctx, stack, history)
                self._emit(history, "WorkflowFailed", reason=repr(e))
                raise WorkflowFailed(repr(e)) from e
            self._emit(history, "StepCompleted", state=name, label=st.label, outcome=outcome,
                       seconds=round(time.perf_counter() - t0, 4))
            if st.compensate and outcome == "ok":
                stack.append(st.compensate)
            if st.end:
                self._emit(history, "WorkflowCompleted")
                return history
            if outcome not in st.next:
                await self._rollback(ctx, stack, history)
                self._emit(history, "WorkflowFailed", reason=f"{st.label}: unhandled outcome {outcome!r}")
                raise WorkflowFailed(f"{st.label}: unhandled outcome {outcome!r}")
            name = st.next[outcome]
