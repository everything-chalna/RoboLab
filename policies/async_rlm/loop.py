# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-step host control loop.

Each tick: observe, record, let the agent side deliver whatever is due,
install a staged program at the boundary, run the active program, pass its
target through the safety checker and apply it. The loop never waits on an
agent; whether the simulated clock pauses for one is the agent runtime's
clock mode.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from policies.async_rlm.contract import SafeTarget
from policies.async_rlm.env import Env
from policies.async_rlm.observations import AgentView, ObservationBuffer
from policies.async_rlm.registry import Fault, Program, ProgramRegistry, SwapRecord
from policies.async_rlm.safety import Rejected, SafetyChecker
from policies.async_rlm.watchdog import TickOutcome, Watchdog


@dataclass(frozen=True)
class LoopConfig:
    max_ticks: int = 1800
    history_length: int = 45
    smoke_window: int = 15
    watchdog_trip_after: int = 5


@dataclass(frozen=True)
class Event:
    tick: int
    kind: str
    detail: str


class HostPort:
    """The only host methods the agent side can call: read a view, propose a program."""

    def __init__(self, goal: str, buffer: ObservationBuffer, registry: ProgramRegistry, config: LoopConfig) -> None:
        self._goal = goal
        self._buffer = buffer
        self._registry = registry
        self._config = config

    def view(self) -> AgentView:
        current = self._registry.current
        return AgentView.capture(
            self._goal,
            self._buffer,
            self._config.history_length,
            self._registry.log,
            current.version if current else None,
        )

    def propose(self, source: str, author: str, based_on_tick: int) -> Program | Rejected:
        return self._registry.propose(source, author, self._buffer.window(self._config.smoke_window), based_on_tick)


class AgentSide(Protocol):
    def advance(self, tick: int, host: HostPort) -> None:
        """Deliver every agent result due by this tick; may stage a candidate."""


@dataclass
class LoopStats:
    ticks: int = 0
    success_tick: int | None = None
    watchdog_trips: int = 0
    outcomes: Counter[TickOutcome] = field(default_factory=Counter)


class HostLoop:
    def __init__(
        self,
        env: Env,
        agents: AgentSide,
        goal: str,
        config: LoopConfig = LoopConfig(),
        checker: SafetyChecker | None = None,
        registry: ProgramRegistry | None = None,
    ) -> None:
        self.env = env
        self.agents = agents
        self.config = config
        self.checker = checker or SafetyChecker()
        self.registry = registry or ProgramRegistry(self.checker)
        self.buffer = ObservationBuffer(max(config.history_length, config.smoke_window))
        self.host = HostPort(goal, self.buffer, self.registry, config)
        self.watchdog = Watchdog(config.watchdog_trip_after)
        self.stats = LoopStats()
        self.events: list[Event] = []

    @property
    def swap_log(self) -> list[SwapRecord]:
        return self.registry.log

    def run(self) -> LoopStats:
        last_safe = SafeTarget.hold(self.env.observe())
        for tick in range(self.config.max_ticks):
            last_safe = self.step(tick, last_safe)
            if self.env.succeeded():
                self.stats.success_tick = tick + 1
                break
        return self.stats

    def step(self, tick: int, last_safe: SafeTarget) -> SafeTarget:
        observation = self.env.observe()
        if not len(self.buffer) or self.buffer.latest.tick < observation.tick:
            self.buffer.append(observation)
        self.agents.advance(tick, self.host)
        swapped = self.registry.commit_pending(tick)
        if swapped:
            self._event(tick, "swap", f"v{swapped.from_version} -> v{swapped.to_version}")
        target, outcome = self._control(tick, observation, last_safe)
        self.stats.outcomes[outcome] += 1
        if self.watchdog.observe(outcome):
            self.stats.watchdog_trips += 1
            record = self.registry.install_fallback(tick, "watchdog")
            self._event(tick, "watchdog_trip", f"v{record.from_version} -> fallback")
        self.env.apply(target)
        self.stats.ticks = tick + 1
        return target

    def _control(self, tick, observation, last_safe) -> tuple[SafeTarget, TickOutcome]:
        raw = self.registry.run(observation)
        if raw is None:
            return last_safe, TickOutcome.HOLDING
        if isinstance(raw, Fault):
            record = self.registry.rollback(tick, raw.reason)
            self._event(tick, "fault", f"{raw.reason}; {record.kind} to v{record.to_version}")
            return last_safe, TickOutcome.FAULT
        verdict = self.checker.check(raw, observation, last_safe)
        if isinstance(verdict, Rejected):
            self._event(tick, "rejected", verdict.reason)
            return last_safe, TickOutcome.REJECTED
        return verdict, TickOutcome.APPLIED

    def _event(self, tick: int, kind: str, detail: str) -> None:
        self.events.append(Event(tick, kind, detail))
