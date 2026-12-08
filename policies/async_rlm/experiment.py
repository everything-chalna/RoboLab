# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conditions, episode metrics and the FakeEnv latency sweep.

Conditions:
  A  per-step agent: every reply is one target held for at least 5 ticks
  B  single program: the parent writes one controller, never replaced
  C  async RLM: the parent plus progress analyst, failure detector and
     program rewriter; rewrites hot-swap at tick boundaries

Run: python -m policies.async_rlm.experiment --out DIR
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from policies.async_rlm.agents import (
    AgentRuntime,
    ClockMode,
    FailureDetector,
    Parent,
    ProgramRewriter,
    ProgressAnalyst,
)
from policies.async_rlm.contract import CONTROL_HZ
from policies.async_rlm.env import FakeEnv
from policies.async_rlm.loop import HostLoop, LoopConfig
from policies.async_rlm.mock import SCENARIOS, ScriptedModel
from policies.async_rlm.watchdog import TickOutcome

Condition = Literal["A", "B", "C"]
CONDITIONS: tuple[Condition, ...] = ("A", "B", "C")
CONDITION_NAMES = {"A": "per-step agent", "B": "single program, no swap", "C": "async RLM program swap"}
EXTRA_LATENCIES_S = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
PER_STEP_HOLD_TICKS = 5
ANALYST_PERIOD_TICKS = 15
DETECTOR_PERIOD_TICKS = 8
GOAL = "pick up the cube and lift it"


# The scripted-latency simulation models these two clocks; the virtual clock exists only for live agents.
SIMULATED_CLOCKS = (ClockMode.PAUSED, ClockMode.NON_PAUSING)

@dataclass(frozen=True)
class EpisodeSpec:
    condition: Condition
    scenario: str
    clock_mode: ClockMode
    extra_latency_s: float
    base_latency_s: float = 1.0
    max_ticks: int = 1800


@dataclass(frozen=True)
class EpisodeMetrics:
    condition: Condition
    scenario: str
    clock_mode: str
    extra_latency_s: float
    base_latency_s: float
    success: bool
    sim_time_to_success_s: float | None
    wall_time_s: float
    ticks: int
    swaps: int
    rollbacks: int
    fallbacks: int
    rejected_targets: int
    faults: int
    watchdog_trips: int
    holding_ticks: int
    agent_calls: int
    plan_age_at_swap_s: tuple[float, ...]


def build_episode(spec: EpisodeSpec) -> tuple[HostLoop, AgentRuntime]:
    scenario = SCENARIOS[spec.scenario]
    model = ScriptedModel(
        scenario,
        per_step=spec.condition == "A",
        base_latency_s=spec.base_latency_s,
        extra_latency_s=spec.extra_latency_s,
    )
    runtime = AgentRuntime(model, spec.clock_mode)
    parent = runtime.spawn(Parent(replan_every_ticks=PER_STEP_HOLD_TICKS if spec.condition == "A" else None))
    if spec.condition == "C":
        runtime.spawn(ProgressAnalyst("analyst", ANALYST_PERIOD_TICKS), parent)
        runtime.spawn(FailureDetector("detector", DETECTOR_PERIOD_TICKS), parent)
        runtime.spawn(ProgramRewriter("rewriter"), parent)
    loop = HostLoop(FakeEnv(scenario.env), runtime, GOAL, LoopConfig(max_ticks=spec.max_ticks))
    return loop, runtime


def run_episode(spec: EpisodeSpec) -> EpisodeMetrics:
    loop, runtime = build_episode(spec)
    stats = loop.run()
    kinds = [record.kind for record in loop.swap_log]
    success_tick = stats.success_tick
    return EpisodeMetrics(
        condition=spec.condition,
        scenario=spec.scenario,
        clock_mode=spec.clock_mode.value,
        extra_latency_s=spec.extra_latency_s,
        base_latency_s=spec.base_latency_s,
        success=success_tick is not None,
        sim_time_to_success_s=None if success_tick is None else round(success_tick / CONTROL_HZ, 3),
        wall_time_s=round(stats.ticks / CONTROL_HZ + runtime.paused_s, 3),
        ticks=stats.ticks,
        swaps=kinds.count("swap"),
        rollbacks=kinds.count("rollback"),
        fallbacks=kinds.count("fallback"),
        rejected_targets=stats.outcomes[TickOutcome.REJECTED],
        faults=stats.outcomes[TickOutcome.FAULT],
        watchdog_trips=stats.watchdog_trips,
        holding_ticks=stats.outcomes[TickOutcome.HOLDING],
        agent_calls=runtime.calls,
        plan_age_at_swap_s=tuple(
            round(record.plan_age_ticks / CONTROL_HZ, 3)
            for record in loop.swap_log
            if record.plan_age_ticks is not None
        ),
    )


def sweep(base_latency_s: float = 1.0, max_ticks: int = 1800) -> list[EpisodeMetrics]:
    return [
        run_episode(EpisodeSpec(condition, scenario, mode, extra, base_latency_s, max_ticks))
        for scenario in SCENARIOS
        for mode in SIMULATED_CLOCKS
        for condition in CONDITIONS
        for extra in EXTRA_LATENCIES_S
    ]


def _cell(metrics: EpisodeMetrics) -> str:
    if not metrics.success:
        return "fail"
    return f"{metrics.sim_time_to_success_s:.1f} / {metrics.wall_time_s:.1f}"


def markdown_table(results: list[EpisodeMetrics]) -> str:
    """One table per scenario: rows are condition x clock mode, columns are injected delay d."""

    header = "| condition | clock | " + " | ".join(f"d={d:g}s" for d in EXTRA_LATENCIES_S) + " |"
    rule = "|---|---|" + "---|" * len(EXTRA_LATENCIES_S)
    index = {(m.scenario, m.condition, m.clock_mode, m.extra_latency_s): m for m in results}
    lines: list[str] = []
    for scenario in SCENARIOS:
        lines += [f"### {scenario}", "", "Cell: sim time to success / wall time (s), or fail.", "", header, rule]
        for condition in CONDITIONS:
            for mode in SIMULATED_CLOCKS:
                cells = [_cell(index[(scenario, condition, mode.value, d)]) for d in EXTRA_LATENCIES_S]
                lines.append(f"| {condition} | {mode.value} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-latency-s", type=float, default=1.0)
    parser.add_argument("--max-ticks", type=int, default=1800)
    args = parser.parse_args()
    results = sweep(args.base_latency_s, args.max_ticks)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sweep.json").write_text(json.dumps([asdict(m) for m in results], indent=1) + "\n")
    (args.out / "sweep.md").write_text(markdown_table(results))
    print(markdown_table(results))


if __name__ == "__main__":
    main()
