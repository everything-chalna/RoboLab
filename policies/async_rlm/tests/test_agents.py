# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pytest

from policies.async_rlm.agents import (
    AgentRuntime,
    ClockMode,
    FailureDetector,
    Message,
    Parent,
    ProgramRewriter,
    ProgressAnalyst,
)
from policies.async_rlm.env import FakeEnv
from policies.async_rlm.loop import HostLoop, LoopConfig
from policies.async_rlm.mock import SCENARIOS, ScriptedModel, detect_failure
from policies.async_rlm.watchdog import TickOutcome


def build(scenario, mode, condition, extra=0.0, max_ticks=1800):
    model = ScriptedModel(SCENARIOS[scenario], per_step=condition == "A", extra_latency_s=extra)
    runtime = AgentRuntime(model, mode)
    parent = runtime.spawn(Parent(replan_every_ticks=5 if condition == "A" else None))
    if condition == "C":
        runtime.spawn(ProgressAnalyst("analyst", 15), parent)
        runtime.spawn(FailureDetector("detector", 8), parent)
        runtime.spawn(ProgramRewriter("rewriter"), parent)
    loop = HostLoop(FakeEnv(SCENARIOS[scenario].env), runtime, "lift the cube", LoopConfig(max_ticks=max_ticks))
    loop.run()
    return loop, runtime


def test_send_resolves_family_roles():
    runtime = AgentRuntime(ScriptedModel(SCENARIOS["calibrated"]), ClockMode.PAUSED)
    parent = runtime.spawn(Parent())
    analyst = runtime.spawn(ProgressAnalyst("analyst", 15), parent)
    rewriter = runtime.spawn(ProgramRewriter("rewriter"), parent)
    runtime.send(analyst, "rewrite", "go", "sibling", "rewriter", 3)
    assert rewriter.inbox == [Message("analyst", "rewrite", "go", 3)]
    with pytest.raises(ValueError):
        runtime.send(parent, "rewrite", "go", "child", "missing", 3)


def test_non_pausing_charges_latency_in_ticks():
    loop, runtime = build("calibrated", ClockMode.NON_PAUSING, "B", extra=2.0)
    assert loop.swap_log[0].tick == 45
    assert loop.stats.outcomes[TickOutcome.HOLDING] == 45
    assert runtime.paused_s == 0.0


def test_paused_clock_waits_and_leaves_nothing_in_flight():
    loop, runtime = build("calibrated", ClockMode.PAUSED, "B", extra=2.0)
    assert loop.swap_log[0].tick == 0
    assert loop.stats.outcomes[TickOutcome.HOLDING] == 0
    assert runtime.paused_s == pytest.approx(3.0)


def test_parallel_calls_overlap_when_paused():
    _, runtime = build("calibrated", ClockMode.PAUSED, "C", max_ticks=1)
    assert runtime.calls == 3
    assert runtime.paused_s == pytest.approx(1.0)


def test_swap_fixes_miscalibrated_program_that_single_program_cannot():
    single, _ = build("miscalibrated", ClockMode.NON_PAUSING, "B")
    swapped, _ = build("miscalibrated", ClockMode.NON_PAUSING, "C")
    assert single.stats.success_tick is None
    assert swapped.stats.success_tick is not None
    assert [r.kind for r in swapped.swap_log] == ["swap", "swap"]


def test_faulty_rewrite_rolls_back_then_recovers():
    loop, _ = build("faulty_rewrite", ClockMode.NON_PAUSING, "C")
    assert [r.kind for r in loop.swap_log] == ["swap", "swap", "rollback", "swap"]
    assert loop.stats.success_tick is not None


def test_stale_failure_evidence_is_ignored():
    loop, runtime = build("calibrated", ClockMode.NON_PAUSING, "C", max_ticks=30)
    parent = runtime.agents[0]
    swap_tick = loop.swap_log[0].tick
    runtime.tick = swap_tick
    runtime._host = loop.host
    parent.receive(Message("detector", "failure", "empty_grasp", swap_tick), runtime)
    assert runtime.agents[3].inbox == []
    parent.receive(Message("detector", "failure", "empty_grasp", swap_tick + 1), runtime)
    assert len(runtime.agents[3].inbox) == 1


def test_runs_are_deterministic():
    first, _ = build("faulty_rewrite", ClockMode.NON_PAUSING, "C", extra=1.0)
    second, _ = build("faulty_rewrite", ClockMode.NON_PAUSING, "C", extra=1.0)
    assert first.swap_log == second.swap_log
    assert first.stats == second.stats


@dataclass(frozen=True)
class _Obs:
    tick: int
    ee_pos: tuple
    gripper_pos: float


def test_failure_detector_script_flags_empty_grasp_and_stall():
    empty = _Obs(1, (0.5, 0.0, 0.2), 1.0)
    assert detect_failure({"obs": empty, "history": (empty,), "current_version": 1}).startswith("empty_grasp")
    still = tuple(_Obs(t, (0.5, 0.0, 0.2), 0.0) for t in range(45))
    assert detect_failure({"obs": still[-1], "history": still, "current_version": 1}).startswith("stalled")
    assert detect_failure({"obs": still[-1], "history": still, "current_version": None}) == ""

