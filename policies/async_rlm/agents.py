# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent layer shaped after Prime Agent's recursive sub-agents.

``AgentRuntime.spawn`` and ``AgentRuntime.send`` mirror ``rlm.spawn`` and
``agent_message.send(message, receiver_role, receiver_name)``. Every agent
call reads a frozen ``AgentView`` as REPL-style variables and goes through
one ``Model``; swapping the mocked model for a real Prime Agent session
replaces the ``Model`` and the scheduling, not the roles.

Time is simulated. A call started at sim time t returns at t + latency. In
``NON_PAUSING`` mode the host keeps ticking meanwhile; in ``PAUSED`` mode
(RoboLab's agentic policies today) the host waits until every in-flight call
has returned, and the wait is added to wall time.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Literal, Mapping, Protocol

from policies.async_rlm.contract import CONTROL_HZ
from policies.async_rlm.loop import HostPort
from policies.async_rlm.registry import Program
from policies.async_rlm.safety import Rejected


class ClockMode(Enum):
    PAUSED = "paused"
    NON_PAUSING = "non_pausing"
    VIRTUAL = "virtual"


@dataclass(frozen=True)
class ModelRequest:
    agent: str
    role: str
    variables: Mapping[str, object]
    message: str
    evidence_tick: int


@dataclass(frozen=True)
class ModelReply:
    text: str


class Model(Protocol):
    def latency_s(self, request: ModelRequest) -> float: ...

    def complete(self, request: ModelRequest) -> ModelReply: ...


MessageKind = Literal["report", "failure", "rewrite", "program", "declined"]
ReceiverRole = Literal["parent", "child", "sibling"]


@dataclass(frozen=True)
class Message:
    sender: str
    kind: MessageKind
    text: str
    evidence_tick: int


class Agent:
    role: ClassVar[str]

    def __init__(self, name: str) -> None:
        self.name = name
        self.parent: Agent | None = None
        self.children: dict[str, Agent] = {}
        self.busy = False

    def wants_call(self, tick: int) -> str | None:
        """Return the prompt for a model call to start now, or None."""
        return None

    def on_reply(self, reply: ModelReply, request: ModelRequest, runtime: AgentRuntime) -> None:
        pass

    def receive(self, message: Message, runtime: AgentRuntime) -> None:
        pass


class Parent(Agent):
    """Writes the first program; routes failures to the rewriter and its programs to the host.

    With ``replan_every_ticks`` set, it instead asks the model again after each
    delivery, which is the per-step baseline: each reply is one held target.
    """

    role = "parent"

    def __init__(self, name: str = "parent", replan_every_ticks: int | None = None) -> None:
        super().__init__(name)
        self.replan_every_ticks = replan_every_ticks
        self._next_call_tick: int | None = 0
        self._rewrite_in_flight = False

    def wants_call(self, tick: int) -> str | None:
        if self._next_call_tick is None or tick < self._next_call_tick:
            return None
        self._next_call_tick = None
        return "write the controller program"

    def on_reply(self, reply: ModelReply, request: ModelRequest, runtime: AgentRuntime) -> None:
        runtime.propose(reply.text, self.name, request.evidence_tick)
        if self.replan_every_ticks is not None:
            self._next_call_tick = runtime.tick + self.replan_every_ticks

    def receive(self, message: Message, runtime: AgentRuntime) -> None:
        if message.kind in ("program", "declined"):
            self._rewrite_in_flight = False
            if message.kind == "program":
                result = runtime.propose(message.text, message.sender, message.evidence_tick)
                if isinstance(result, Rejected):
                    self._request_rewrite(runtime, f"candidate rejected: {result.reason}", message)
            return
        if message.kind != "failure" or self._rewrite_in_flight:
            return
        view = runtime.host.view()
        last_swap_tick = view.swap_log[-1].tick if view.swap_log else None
        if last_swap_tick is None or message.evidence_tick <= last_swap_tick:
            return
        self._request_rewrite(runtime, message.text, message)

    def _request_rewrite(self, runtime: AgentRuntime, reason: str, cause: Message) -> None:
        rewriters = [child for child in self.children.values() if child.role == ProgramRewriter.role]
        if not rewriters:
            return
        self._rewrite_in_flight = True
        runtime.send(self, "rewrite", reason, "child", rewriters[0].name, cause.evidence_tick)


class PeriodicReporter(Agent):
    kind: ClassVar[MessageKind]

    def __init__(self, name: str, period_ticks: int) -> None:
        super().__init__(name)
        self.period_ticks = period_ticks
        self._next_call_tick = 0

    def wants_call(self, tick: int) -> str | None:
        if tick < self._next_call_tick:
            return None
        self._next_call_tick = tick + self.period_ticks
        return f"analyse the observations as {self.role}"

    def on_reply(self, reply: ModelReply, request: ModelRequest, runtime: AgentRuntime) -> None:
        if reply.text:
            runtime.send(self, self.kind, reply.text, "parent", None, request.evidence_tick)


class ProgressAnalyst(PeriodicReporter):
    role = "progress_analyst"
    kind = "report"


class FailureDetector(PeriodicReporter):
    role = "failure_detector"
    kind = "failure"


class ProgramRewriter(Agent):
    role = "program_rewriter"

    def __init__(self, name: str = "rewriter") -> None:
        super().__init__(name)
        self.inbox: list[Message] = []

    def wants_call(self, tick: int) -> str | None:
        return self.inbox.pop(0).text if self.inbox else None

    def on_reply(self, reply: ModelReply, request: ModelRequest, runtime: AgentRuntime) -> None:
        kind: MessageKind = "program" if reply.text else "declined"
        runtime.send(self, kind, reply.text, "parent", None, request.evidence_tick)

    def receive(self, message: Message, runtime: AgentRuntime) -> None:
        self.inbox.append(message)


@dataclass(order=True)
class _InFlight:
    ready_s: float
    seq: int
    agent: Agent = field(compare=False)
    request: ModelRequest = field(compare=False)


@dataclass(frozen=True)
class AgentEvent:
    tick: int
    agent: str
    kind: str
    detail: str


class AgentRuntime:
    """Deterministic scheduler for agent calls on the simulated clock.

    Invariants: an agent has at most one call in flight; calls complete in
    (ready time, start order); in ``PAUSED`` mode no call is in flight when
    ``advance`` returns.
    """

    def __init__(self, model: Model, mode: ClockMode, hz: float = CONTROL_HZ) -> None:
        self.model = model
        self.mode = mode
        self.hz = hz
        self.agents: list[Agent] = []
        self.calls = 0
        self.paused_s = 0.0
        self.events: list[AgentEvent] = []
        self.tick = 0
        self._host: HostPort | None = None
        self._queue: list[_InFlight] = []
        self._seq = 0

    @property
    def host(self) -> HostPort:
        assert self._host is not None, "host is bound during advance"
        return self._host

    def spawn(self, agent: Agent, parent: Agent | None = None) -> Agent:
        agent.parent = parent
        if parent is not None:
            parent.children[agent.name] = agent
        self.agents.append(agent)
        return agent

    def send(
        self,
        sender: Agent,
        kind: MessageKind,
        text: str,
        receiver_role: ReceiverRole,
        receiver_name: str | None,
        evidence_tick: int,
    ) -> None:
        if receiver_role == "parent":
            receiver = sender.parent
        elif receiver_role == "child":
            receiver = sender.children.get(receiver_name or "")
        else:
            receiver = sender.parent.children.get(receiver_name or "") if sender.parent else None
        if receiver is None:
            raise ValueError(f"{sender.name} has no {receiver_role} named {receiver_name!r}")
        self.events.append(AgentEvent(self.tick, sender.name, f"send:{kind}", text[:80]))
        receiver.receive(Message(sender.name, kind, text, evidence_tick), self)

    def propose(self, source: str, author: str, based_on_tick: int) -> Program | Rejected:
        result = self.host.propose(source, author, based_on_tick)
        detail = f"rejected: {result.reason}" if isinstance(result, Rejected) else f"staged v{result.version}"
        self.events.append(AgentEvent(self.tick, author, "propose", detail))
        return result

    def advance(self, tick: int, host: HostPort) -> None:
        self.tick, self._host = tick, host
        now = tick / self.hz + self.paused_s
        horizon = now if self.mode is ClockMode.NON_PAUSING else math.inf
        while True:
            self._start_due(tick, now)
            if not self._queue or self._queue[0].ready_s > horizon:
                return
            item = heapq.heappop(self._queue)
            if item.ready_s > now:
                self.paused_s += item.ready_s - now
                now = item.ready_s
            item.agent.busy = False
            item.agent.on_reply(self.model.complete(item.request), item.request, self)

    def _start_due(self, tick: int, now: float) -> None:
        for agent in self.agents:
            if agent.busy:
                continue
            prompt = agent.wants_call(tick)
            if prompt is None:
                continue
            view = self.host.view()
            request = ModelRequest(agent.name, agent.role, view.variables(), prompt, view.obs.tick)
            heapq.heappush(self._queue, _InFlight(now + self.model.latency_s(request), self._seq, agent, request))
            self._seq += 1
            self.calls += 1
            agent.busy = True
