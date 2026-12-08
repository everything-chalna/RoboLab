# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-time host for live agents: wall-clock 15 Hz loop plus a localhost RPC bridge.

Live agents (Prime Agent kernels, a Codex per-step agent) run in other
processes and reach the host only through ``live_client.py`` over HTTP on
127.0.0.1: read the AgentView, propose a program, wait for ticks. The
safety checker, registry and env stay in this process.

Clock modes:
  non_pausing  the loop ticks on the wall clock whatever the agents do.
  paused       the loop advances only while every registered agent is
               blocked in ``wait_ticks``, so sim time stops while any agent
               thinks (RoboLab's agentic policies pause the same way). An
               agent that spawns or wakes another reserves it first, so the
               clock also stops while the new agent starts up.
  virtual      sim time is the reference, at 15 Hz however fast the sim
               renders. A model call that takes L s of wall time lets
               round(L * hz * latency_scale) ticks of the installed program
               run before its result lands; agents report each call with
               ``call_start`` and ``call_end``. While a call is in flight the
               sim may run only as far as its elapsed wall time allows,
               ``wait_ticks`` lets it run to the target, and code an agent
               runs between calls costs no sim time. An agent blocked on
               another agent's call (the sync RLM root) marks itself with
               ``delegate`` and constrains nothing while some other agent
               does; with no agent registered the sim runs freely.

Authoring (program conditions, any clock): with ``authoring_budget_s`` set,
the robot stays frozen at tick 0 after the clock starts until the first
program is accepted, ``authoring_budget_s`` of wall time pass, or the
agents have made ``authoring_max_calls`` model calls. Model calls made
then cost no sim time; a call still running when the robot starts moving
is charged only for the wall time after that moment.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.contract import CAMERA_NAMES, CONTROL_HZ, SafeTarget
from policies.async_rlm.env import Env
from policies.async_rlm.loop import HostLoop, LoopConfig, LoopStats
from policies.async_rlm.safety import Rejected, SafetyChecker, SafetyLimits

YIELD_S = 0.001
"""The loop releases the host lock at least this long after every tick so RPCs are not starved by a slow env."""


@dataclass(frozen=True)
class LiveConfig:
    clock_mode: ClockMode = ClockMode.NON_PAUSING
    hz: float = CONTROL_HZ
    max_ticks: int = 1800
    wall_timeout_s: float = 900.0
    paused_stall_s: float = 240.0
    max_programs: int | None = None
    view_history: int = 15
    expected_agents: tuple[str, ...] = ()
    prestart_timeout_s: float = 300.0
    latency_scale: float = 1.0
    authoring_budget_s: float | None = None
    authoring_max_calls: int | None = None


@dataclass(frozen=True)
class Brief:
    """What the agents are told about the task and robot; the host serves it through ``info``."""

    goal: str
    robot: str
    cameras: str
    limits: SafetyLimits = SafetyLimits()

    @classmethod
    def from_dict(cls, data: dict) -> Brief:
        """Inverse of ``dataclasses.asdict`` after a JSON round trip (lists back to tuples)."""

        limits = {k: tuple(v) if isinstance(v, list) else v for k, v in data["limits"].items()}
        return cls(**{**data, "limits": SafetyLimits(**limits)})


@dataclass(frozen=True)
class ProposalRecord:
    tick: int
    wall_s: float
    author: str
    based_on_tick: int
    version: int | None
    reason: str


@dataclass(frozen=True)
class CallRecord:
    """One model call: the tick it started at, its measured wall latency and the tick its result landed."""

    agent: str
    model: str
    start_tick: int
    latency_s: float
    land_tick: int
    authoring: bool = False


@dataclass
class LiveStats:
    loop: LoopStats
    end_reason: str = ""
    wall_s: float = 0.0
    paused_wall_s: float = 0.0
    prestart_wall_s: float = 0.0
    checkin_s: dict[str, float] = field(default_factory=dict)
    missing_at_start: list[str] = field(default_factory=list)
    proposals: list[ProposalRecord] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    authoring_wall_s: float | None = None
    authoring_calls: int = 0
    authoring_end: str = ""


class _NoAgents:
    def advance(self, tick, host) -> None:
        pass


def _jsonable(value: Any) -> Any:
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if dataclasses.is_dataclass(value):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class LiveHost:
    """Owns the env, loop and registry; every agent-facing method takes ``_cv``.

    Pre-start: the episode clock starts once every agent in
    ``expected_agents`` has registered itself (by default, the first agent to
    register), or after ``prestart_timeout_s``. Until then ``view``,
    ``propose`` and ``wait_ticks`` block for registered agents, so session start-up costs no
    episode time and no agent sees the scene early.

    Invariants: ``tick`` only grows and stays 0 before the clock starts; in
    paused mode a tick runs only when every registered agent is in ``_waiting``.
    """

    def __init__(self, env: Env, brief: Brief, config: LiveConfig = LiveConfig()) -> None:
        self.config = config
        self.brief = brief
        self.loop = HostLoop(
            env, _NoAgents(), brief.goal, LoopConfig(max_ticks=config.max_ticks), SafetyChecker(brief.limits)
        )
        self.loop.buffer.append(env.observe())
        self.stats = LiveStats(self.loop.stats)
        self.tick = 0
        self.done = False
        self._cv = threading.Condition()
        self._registered: set[str] = set()
        self._waiting: dict[str, int] = {}
        self._calls: dict[str, tuple[int, float, bool]] = {}
        self._call_models: dict[str, str] = {}
        self._delegating: set[str] = set()
        self._accepted = 0
        self.sources: dict[int, str] = {}
        self.started = False
        self.moving = config.authoring_budget_s is None
        self._ready = time.monotonic()
        self._start = self._ready
        self._server: ThreadingHTTPServer | None = None

    def _wall(self) -> float:
        return time.monotonic() - self._start

    def register(self, agent: str) -> dict:
        with self._cv:
            self._registered.add(agent)
            self.stats.checkin_s.setdefault(agent, round(time.monotonic() - self._ready, 3))
            expected = self.config.expected_agents
            if not self.started and set(expected) <= set(self.stats.checkin_s):
                self._begin()
            self._cv.notify_all()
            return self._status()

    def reserve(self, agent: str, name: str) -> dict:
        """Register ``name`` on its behalf before it is spawned or woken, so a paused clock waits for it."""

        with self._cv:
            self._registered.add(name)
            self._cv.notify_all()
            return self._status()

    def _begin(self) -> None:
        self.started = True
        self._start = time.monotonic()
        self.stats.prestart_wall_s = round(self._start - self._ready, 3)
        self.stats.missing_at_start = sorted(set(self.config.expected_agents) - set(self.stats.checkin_s))
        self._cv.notify_all()

    def _await_start(self, agent: str) -> None:
        if agent not in self._registered:
            return
        deadline = time.monotonic() + self.config.prestart_timeout_s + 60.0
        while not self.started and not self.done and time.monotonic() < deadline:
            self._cv.wait(timeout=0.5)

    def leave(self, agent: str) -> dict:
        with self._cv:
            self._registered.discard(agent)
            self._waiting.pop(agent, None)
            self._calls.pop(agent, None)
            self._delegating.discard(agent)
            self._cv.notify_all()
            return self._status()

    def status(self) -> dict:
        with self._cv:
            return self._status()

    def info(self, agent: str) -> dict:
        """Everything an agent driver needs to build prompts; carries no scene state."""

        config = self.config
        return {
            "brief": dataclasses.asdict(self.brief),
            "hz": config.hz,
            "horizon_s": config.max_ticks / config.hz,
            "clock_mode": config.clock_mode.value,
            "max_programs": config.max_programs,
            "latency_scale": config.latency_scale,
            "expected_agents": list(config.expected_agents),
            "authoring_budget_s": config.authoring_budget_s,
            "authoring_max_calls": config.authoring_max_calls,
        }

    def _status(self) -> dict:
        current = self.loop.registry.current
        return {
            "tick": self.tick,
            "done": self.done,
            "hz": self.config.hz,
            "clock_mode": self.config.clock_mode.value,
            "started": self.started,
            "moving": self.moving,
            "current_version": current.version if current else None,
        }

    def view(self, agent: str, history: int | None = None) -> dict:
        with self._cv:
            self._await_start(agent)
            view = self.loop.host.view()
            count = min(history or self.config.view_history, len(view.history))
            latest = view.obs
            return {
                "goal": view.goal,
                "tick": latest.tick,
                "obs": {k: _jsonable(getattr(latest, k)) for k in ("tick", "ee_pos", "ee_quat", "gripper_pos")},
                "history": [
                    {k: _jsonable(getattr(o, k)) for k in ("tick", "ee_pos", "ee_quat", "gripper_pos")}
                    for o in view.history[-count:]
                ],
                "images": {
                    name: _jsonable(image) for name, image in zip(CAMERA_NAMES, latest.images)
                },
                "cameras": self.brief.cameras,
                "swap_log": _jsonable(view.swap_log),
                "current_version": view.current_version,
                "done": self.done,
                "moving": self.moving,
            }

    def propose(self, agent: str, source: str, based_on_tick: int) -> dict:
        with self._cv:
            self._await_start(agent)
            limit = self.config.max_programs
            if limit is not None and self._accepted >= limit:
                result: Any = Rejected(f"this condition allows {limit} program(s) per episode")
            elif self.done:
                result = Rejected("episode is over")
            else:
                result = self.loop.host.propose(source, agent, min(based_on_tick, self.tick))
            accepted = not isinstance(result, Rejected)
            self._accepted += accepted
            if accepted:
                self.sources[result.version] = source
            record = ProposalRecord(
                self.tick, round(self._wall(), 3), agent, based_on_tick,
                result.version if accepted else None, "" if accepted else result.reason,
            )
            self.stats.proposals.append(record)
            if accepted and not self.moving:
                self._start_moving("program")
            return {"accepted": accepted, "version": record.version, "reason": record.reason, "tick": self.tick}

    def wait_ticks(self, agent: str, count: int, timeout_s: float = 600.0) -> dict:
        with self._cv:
            self._await_start(agent)
            deadline = time.monotonic() + timeout_s
            target = self.tick + max(1, int(count))
            self._waiting[agent] = target
            self._cv.notify_all()
            while self.tick < target and not self.done and time.monotonic() < deadline:
                self._cv.wait(timeout=0.5)
            self._waiting.pop(agent, None)
            return self._status()

    def call_start(self, agent: str, model: str = "") -> dict:
        with self._cv:
            self._await_start(agent)
            if not self.moving:
                cap = self.config.authoring_max_calls
                if cap is not None and self.stats.authoring_calls >= cap:
                    raise RuntimeError(f"the {cap} authoring model calls are used up; the robot starts moving now")
                self.stats.authoring_calls += 1
            self._calls[agent] = (self.tick, time.monotonic(), not self.moving)
            self._call_models[agent] = model
            self._cv.notify_all()
            return self._status()

    def call_end(self, agent: str, latency_s: float) -> dict:
        """Record a finished model call; under the virtual clock, block until the tick its result lands."""

        with self._cv:
            start_tick, start_wall, authoring = self._calls.pop(agent, (self.tick, time.monotonic(), False))
            if self.config.clock_mode is ClockMode.VIRTUAL and self.moving:
                cost_s = min(latency_s, time.monotonic() - start_wall) if authoring else latency_s
                land = start_tick + round(cost_s * self.config.hz * self.config.latency_scale)
                self._waiting[agent] = land
                self._cv.notify_all()
                while self.tick < land and not self.done:
                    self._cv.wait(timeout=0.5)
                self._waiting.pop(agent, None)
            model = self._call_models.pop(agent, "")
            self.stats.calls.append(CallRecord(agent, model, start_tick, round(latency_s, 3), self.tick, authoring))
            if (
                not self.moving
                and self.config.authoring_max_calls is not None
                and self.stats.authoring_calls >= self.config.authoring_max_calls
                and not self._calls
            ):
                self._start_moving("calls")
            self._cv.notify_all()
            return self._status()

    def delegate(self, agent: str, on: bool) -> dict:
        with self._cv:
            (self._delegating.add if on else self._delegating.discard)(agent)
            self._cv.notify_all()
            return self._status()

    def _virtual_limit(self) -> float:
        """The tick the virtual clock may run up to now; see the module docstring."""

        now = time.monotonic()
        rate = self.config.hz * self.config.latency_scale
        limits = []
        for agent in self._registered - self._delegating:
            if agent in self._waiting:
                limits.append(self._waiting[agent])
            elif agent in self._calls:
                start_tick, start_wall, _ = self._calls[agent]
                limits.append(start_tick + math.floor((now - start_wall) * rate))
            else:
                limits.append(self.tick)
        if limits:
            return min(limits)
        return self.tick if self._registered else math.inf

    def _start_moving(self, reason: str) -> None:
        """End authoring: the robot moves from now on, and calls still running are charged from now."""

        now = time.monotonic()
        self.moving = True
        self.stats.authoring_wall_s = round(now - self._start, 3)
        self.stats.authoring_end = reason
        self._calls = {agent: (self.tick, now, True) for agent in self._calls}
        self._cv.notify_all()

    def _may_advance(self) -> bool:
        mode = self.config.clock_mode
        if mode is ClockMode.NON_PAUSING:
            return True
        if mode is ClockMode.VIRTUAL:
            return self.tick < self._virtual_limit()
        return self._registered <= set(self._waiting)

    def serve(self, port: int = 0) -> str:
        host = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                method = body.get("method")
                args = body.get("args", {})
                handlers = {
                    "register": host.register, "reserve": host.reserve, "leave": host.leave,
                    "status": lambda agent: host.status(), "info": host.info,
                    "view": host.view, "propose": host.propose, "wait_ticks": host.wait_ticks,
                    "call_start": host.call_start, "call_end": host.call_end, "delegate": host.delegate,
                }
                try:
                    payload = {"ok": True, "result": handlers[method](agent=body.get("agent", "anonymous"), **args)}
                except Exception as exc:
                    payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def run(self) -> LiveStats:
        """Run the episode on the wall clock; returns when it succeeds, times out or hits the horizon."""

        config = self.config
        period = 1.0 / config.hz
        paced = config.clock_mode is not ClockMode.VIRTUAL
        last_safe = SafeTarget.hold(self.loop.env.observe())
        with self._cv:
            while not self.started and time.monotonic() - self._ready < config.prestart_timeout_s:
                self._cv.wait(timeout=0.2)
            if not self.started:
                self._begin()
            while not self.moving and not self.done:
                if self._wall() >= self.config.authoring_budget_s:
                    self._start_moving("budget")
                    break
                self._cv.wait(timeout=0.1)
            next_due = time.monotonic()
            while True:
                if self.tick >= config.max_ticks:
                    self._finish("horizon")
                    break
                if self._wall() > config.wall_timeout_s:
                    self._finish("wall_timeout")
                    break
                blocked_since = time.monotonic()
                while not self._may_advance():
                    self._cv.wait(timeout=0.2 if paced else 0.01)
                    if time.monotonic() - blocked_since > config.paused_stall_s:
                        self._finish("paused_stall")
                        return self.stats
                blocked = time.monotonic() - blocked_since
                self.stats.paused_wall_s += blocked
                next_due = max(next_due, time.monotonic() - period) if blocked > period else next_due
                last_safe = self.loop.step(self.tick, last_safe)
                self.tick += 1
                self._cv.notify_all()
                if self.loop.env.succeeded():
                    self.loop.stats.success_tick = self.tick
                    self._finish("success")
                    break
                if self.loop.env.terminated():
                    self._finish("env_terminated")
                    break
                next_due += period
                delay = next_due - time.monotonic() if paced else 0.0
                self._cv.wait(timeout=max(delay, YIELD_S))
        return self.stats

    def _finish(self, reason: str) -> None:
        self.done = True
        self.stats.end_reason = reason
        self.stats.wall_s = round(self._wall(), 3)
        self._cv.notify_all()

    def drain(self, timeout_s: float = 300.0) -> list[str]:
        """After the episode, keep serving until every agent has left; returns the ones that never did."""

        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self._registered and time.monotonic() < deadline:
                self._cv.wait(timeout=0.5)
            return sorted(self._registered)

    def close(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
