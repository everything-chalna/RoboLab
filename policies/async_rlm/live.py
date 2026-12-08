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
"""

from __future__ import annotations

import base64
import dataclasses
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.contract import CONTROL_HZ, SafeTarget
from policies.async_rlm.env import CAMERAS, FakeEnv
from policies.async_rlm.loop import HostLoop, LoopConfig, LoopStats
from policies.async_rlm.safety import Rejected


@dataclass(frozen=True)
class LiveConfig:
    clock_mode: ClockMode = ClockMode.NON_PAUSING
    hz: float = CONTROL_HZ
    max_ticks: int = 1800
    wall_timeout_s: float = 900.0
    paused_stall_s: float = 240.0
    max_programs: int | None = None
    view_history: int = 15


@dataclass(frozen=True)
class ProposalRecord:
    tick: int
    wall_s: float
    author: str
    based_on_tick: int
    version: int | None
    reason: str


@dataclass
class LiveStats:
    loop: LoopStats
    end_reason: str = ""
    wall_s: float = 0.0
    paused_wall_s: float = 0.0
    proposals: list[ProposalRecord] = field(default_factory=list)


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


CAMERA_GUIDE = "\n".join(camera.describe() for camera in CAMERAS)


class LiveHost:
    """Owns the env, loop and registry; every agent-facing method takes ``_cv``.

    Invariants: ``tick`` only grows; in paused mode a tick runs only when
    ``_registered`` is non-empty and every registered agent is in ``_waiting``.
    """

    def __init__(self, env: FakeEnv, goal: str, config: LiveConfig = LiveConfig()) -> None:
        self.config = config
        self.loop = HostLoop(env, _NoAgents(), goal, LoopConfig(max_ticks=config.max_ticks))
        self.loop.buffer.append(env.observe())
        self.stats = LiveStats(self.loop.stats)
        self.tick = 0
        self.done = False
        self._cv = threading.Condition()
        self._registered: set[str] = set()
        self._waiting: dict[str, int] = {}
        self._accepted = 0
        self.sources: dict[int, str] = {}
        self._start = time.monotonic()
        self._server: ThreadingHTTPServer | None = None

    def _wall(self) -> float:
        return time.monotonic() - self._start

    def register(self, agent: str) -> dict:
        with self._cv:
            self._registered.add(agent)
            self._cv.notify_all()
            return self._status()

    def reserve(self, agent: str, name: str) -> dict:
        """Register ``name`` on its behalf before it is spawned or woken, so a paused clock waits for it."""

        return self.register(name)

    def leave(self, agent: str) -> dict:
        with self._cv:
            self._registered.discard(agent)
            self._waiting.pop(agent, None)
            self._cv.notify_all()
            return self._status()

    def status(self) -> dict:
        with self._cv:
            return self._status()

    def _status(self) -> dict:
        current = self.loop.registry.current
        return {
            "tick": self.tick,
            "done": self.done,
            "hz": self.config.hz,
            "clock_mode": self.config.clock_mode.value,
            "current_version": current.version if current else None,
        }

    def view(self, agent: str, history: int | None = None) -> dict:
        with self._cv:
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
                    camera.name: _jsonable(image) for camera, image in zip(CAMERAS, latest.images)
                },
                "cameras": CAMERA_GUIDE,
                "swap_log": _jsonable(view.swap_log),
                "current_version": view.current_version,
                "done": self.done,
            }

    def propose(self, agent: str, source: str, based_on_tick: int) -> dict:
        with self._cv:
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
            return {"accepted": accepted, "version": record.version, "reason": record.reason, "tick": self.tick}

    def wait_ticks(self, agent: str, count: int, timeout_s: float = 600.0) -> dict:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            target = self.tick + max(1, int(count))
            self._waiting[agent] = target
            self._cv.notify_all()
            while self.tick < target and not self.done and time.monotonic() < deadline:
                self._cv.wait(timeout=0.5)
            self._waiting.pop(agent, None)
            return self._status()

    def _may_advance(self) -> bool:
        if self.config.clock_mode is ClockMode.NON_PAUSING:
            return True
        return bool(self._registered) and self._registered <= set(self._waiting)

    def serve(self) -> str:
        host = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                method = body.get("method")
                args = body.get("args", {})
                handlers = {
                    "register": host.register, "reserve": host.reserve, "leave": host.leave, "status": lambda agent: host.status(),
                    "view": host.view, "propose": host.propose, "wait_ticks": host.wait_ticks,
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

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def run(self) -> LiveStats:
        """Run the episode on the wall clock; returns when it succeeds, times out or hits the horizon."""

        config = self.config
        period = 1.0 / config.hz
        last_safe = SafeTarget.hold(self.loop.env.observe())
        next_due = time.monotonic()
        with self._cv:
            while True:
                if self.tick >= config.max_ticks:
                    self._finish("horizon")
                    break
                if self._wall() > config.wall_timeout_s:
                    self._finish("wall_timeout")
                    break
                blocked_since = time.monotonic()
                while not self._may_advance():
                    self._cv.wait(timeout=0.2)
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
                next_due += period
                delay = next_due - time.monotonic()
                if delay > 0:
                    self._cv.wait(timeout=delay)
        return self.stats

    def _finish(self, reason: str) -> None:
        self.done = True
        self.stats.end_reason = reason
        self.stats.wall_s = round(self._wall(), 3)
        self._cv.notify_all()

    def close(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
