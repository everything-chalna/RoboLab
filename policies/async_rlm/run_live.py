# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run live episodes with real model agents and write one JSON record per episode.

    python -m policies.async_rlm.run_live --condition rlm_async --scenario slip --clock non_pausing \\
        --episodes 3 --out <dir>

Conditions: per_step (one Codex call per held target, like RoboLab's agent_eef), single (one
program written at the start), rlm_sync and rlm_async (the RLM root with blocking or concurrent
sub-LM calls, rlm.py), and prime_agent (Prime Agent parent with three sub-agents, a reference
harness). Every model call goes to gpt-6-astra with medium reasoning.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import time
from pathlib import Path

from policies.async_rlm import live_client
from policies.async_rlm.agents import ClockMode
from policies.async_rlm.contract import CONTROL_HZ
from policies.async_rlm.env import FakeEnv, FakeEnvConfig, Nudge, Slip
from policies.async_rlm.live import Brief, LiveConfig, LiveHost
from policies.async_rlm.live_agents import AgentRun, run_codex_per_step, run_prime_agent
from policies.async_rlm.live_prompts import (
    EXPECTED_AGENTS,
    FAKE_BRIEF,
    RLM_MODES,
    clock_text,
    robot_text,
    setup_text,
    sub_setup_text,
)
from policies.async_rlm.rlm import run_rlm, run_single
from policies.async_rlm.watchdog import TickOutcome

CONDITIONS = tuple(EXPECTED_AGENTS)
SCENARIOS = {
    "calibrated": FakeEnvConfig(),
    "nudge": FakeEnvConfig(nudge=Nudge(trigger_z=0.09, dx=0.0, dy=-0.06)),
    "slip": FakeEnvConfig(slip=Slip(trigger_z=0.08, dx=-0.06, dy=-0.04)),
}


AUTHORING_CONDITIONS = ("single", "rlm_sync", "rlm_async")
AUTHORING_BUDGET_S = 240.0
AUTHORING_MAX_CALLS = 8


def live_config(condition: str, clock: ClockMode, max_ticks: int, latency_scale: float = 1.0) -> LiveConfig:
    """The host settings of a condition; the program-writing conditions share one authoring budget."""

    authoring = condition in AUTHORING_CONDITIONS
    return LiveConfig(
        clock_mode=clock, max_ticks=max_ticks, max_programs=1 if condition == "single" else None,
        expected_agents=EXPECTED_AGENTS[condition], latency_scale=latency_scale,
        authoring_budget_s=AUTHORING_BUDGET_S if authoring else None,
        authoring_max_calls=AUTHORING_MAX_CALLS if authoring else None,
    )


def start_agents(
    condition: str, url: str, folder: Path, brief: Brief, clock_prompt: str, done: threading.Event
) -> tuple[threading.Thread, dict]:
    """Run the condition's agents in a thread; the returned dict gets "run" when they finish."""

    result: dict = {}

    def agent() -> None:
        workdir = folder / "agent"
        if condition == "per_step":
            result["run"] = run_codex_per_step(url, workdir, done, clock_prompt, robot_text(brief))
        elif condition == "single":
            result["run"] = run_single(url, workdir, done, clock_prompt, setup_text(brief))
        elif condition in RLM_MODES:
            result["run"] = run_rlm(
                condition, url, workdir, done, clock_prompt, setup_text(brief), sub_setup_text(brief)
            )
        else:
            result["run"] = run_prime_agent("C", url, workdir, done, clock_prompt, setup_text(brief))

    worker = threading.Thread(target=agent, daemon=True)
    worker.start()
    return worker, result


def host_record(host: LiveHost, condition: str, scenario: str, folder: Path) -> dict:
    """The host half of episode.json; also writes every accepted program under folder/programs."""

    stats = host.stats
    loop = host.loop
    authors = {p.version: p.author for p in stats.proposals if p.version is not None}
    success_tick = loop.stats.success_tick
    hz = host.config.hz
    record = {
        "condition": condition,
        "scenario": scenario,
        "clock_mode": host.config.clock_mode.value,
        "goal": host.brief.goal,
        "success": success_tick is not None,
        "end_reason": stats.end_reason,
        "sim_time_to_success_s": None if success_tick is None else round(success_tick / hz, 3),
        "sim_time_s": round(host.tick / hz, 3),
        "horizon_s": host.config.max_ticks / hz,
        "wall_time_s": stats.wall_s,
        "paused_wall_s": round(stats.paused_wall_s, 3),
        "prestart_wall_s": stats.prestart_wall_s,
        "agent_checkin_s": stats.checkin_s,
        "missing_at_clock_start": stats.missing_at_start,
        "swaps": [
            {**dataclasses.asdict(r), "author": authors.get(r.to_version, "host")} for r in loop.swap_log
        ],
        "proposals": [dataclasses.asdict(p) for p in stats.proposals],
        "latency_scale": host.config.latency_scale,
        "calls": [dataclasses.asdict(c) for c in stats.calls],
        "authoring": {
            "budget_s": host.config.authoring_budget_s,
            "max_calls": host.config.authoring_max_calls,
            "wall_s": stats.authoring_wall_s,
            "calls": stats.authoring_calls,
            "end": stats.authoring_end,
        },
        "rejected_targets": loop.stats.outcomes[TickOutcome.REJECTED],
        "faults": loop.stats.outcomes[TickOutcome.FAULT],
        "watchdog_trips": loop.stats.watchdog_trips,
        "holding_ticks": loop.stats.outcomes[TickOutcome.HOLDING],
    }
    programs = folder / "programs"
    programs.mkdir(parents=True, exist_ok=True)
    for version, source in host.sources.items():
        (programs / f"v{version}_{authors.get(version, 'unknown')}.py").write_text(source)
    return record


def agent_record(run: AgentRun | None, clock_prompt: str) -> dict:
    """The agent half of episode.json."""

    return {
        "model": "gpt-6-astra",
        "reasoning_effort": "medium",
        "explicit_clock_prompt": True,
        "clock_prompt": clock_prompt,
        "model_calls": run.model_calls if run else None,
        "tokens": run.tokens if run else None,
        "api_equivalent_usd": round(run.api_equivalent_usd, 4) if run else None,
        "models_seen": sorted(run.models) if run else [],
        "agent_errors": run.errors if run else ["agent thread did not finish"],
        "program_attempts": run.program_attempts if run else [],
        "program_rejections": sum(not a["accepted"] for a in run.program_attempts) if run else None,
        "program_retries": sum(a["retry"] for a in run.program_attempts) if run else None,
    }


def run_episode(
    condition: str, scenario: str, clock: ClockMode, folder: Path, max_ticks: int, latency_scale: float = 1.0
) -> dict:
    config = live_config(condition, clock, max_ticks, latency_scale)
    host = LiveHost(FakeEnv(SCENARIOS[scenario]), FAKE_BRIEF, config)
    url = host.serve()
    done = threading.Event()
    clock_prompt = clock_text(
        clock, max_ticks / CONTROL_HZ, latency_scale, config.authoring_budget_s, config.authoring_max_calls
    )
    worker, result = start_agents(condition, url, folder, FAKE_BRIEF, clock_prompt, done)
    host.run()
    done.set()
    worker.join(timeout=300)
    host.close()
    record = {**host_record(host, condition, scenario, folder), **agent_record(result.get("run"), clock_prompt)}
    (folder / "episode.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def run_remote_agents(condition: str, url: str, folder: Path, poll_s: float = 1.0) -> dict:
    """Run agents against a host in another process (the pod, through the SSH tunnel) until it ends.

    Returns the agent half of episode.json; the host process writes the other half.
    """

    info = live_client.request(url, "info", "driver")
    brief = Brief.from_dict(info["brief"])
    clock_prompt = clock_text(
        ClockMode(info["clock_mode"]), info["horizon_s"], info["latency_scale"],
        info["authoring_budget_s"], info["authoring_max_calls"],
    )
    done = threading.Event()
    worker, result = start_agents(condition, url, folder, brief, clock_prompt, done)
    failures = 0
    while failures < 5:
        time.sleep(poll_s)
        try:
            if live_client.request(url, "status", "driver")["done"]:
                break
            failures = 0
        except OSError:
            failures += 1
    done.set()
    worker.join(timeout=300)
    record = agent_record(result.get("run"), clock_prompt)
    if failures >= 5:
        record["agent_errors"].append("host became unreachable before the episode ended")
    return record


def summarize(folder: Path) -> str:
    """Markdown table over every episode.json under folder, one row per condition cell."""

    records = [json.loads(path.read_text()) for path in sorted(folder.glob("*/episode.json"))]
    cells: dict[tuple, list[dict]] = {}
    for r in records:
        key = (r["scenario"], r["clock_mode"], r["condition"], bool(r.get("explicit_clock_prompt")))
        cells.setdefault(key, []).append(r)

    def median(values: list[float]) -> str:
        values = sorted(values)
        return f"{values[len(values) // 2]:.1f}" if values else "none"

    lines = [
        "| scenario | clock | cond | clock prompt | success | median sim s (success) | median wall s | "
        "calls/ep | first program tick | rewrite swaps (tick) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(cells):
        rows = cells[key]
        wins = [r for r in rows if r["success"]]
        first = [r["swaps"][0]["tick"] for r in rows if r["swaps"]]
        rewrites = [
            str(s["tick"]) for r in rows for s in r["swaps"][1:] if s["author"] not in ("host",)
        ] if key[2] != "per_step" else []
        lines.append(
            f"| {key[0]} | {key[1]} | {key[2]} | {'yes' if key[3] else 'no'} | {len(wins)}/{len(rows)} | "
            f"{median([r['sim_time_to_success_s'] for r in wins])} | {median([r['wall_time_s'] for r in rows])} | "
            f"{sum(r['model_calls'] or 0 for r in rows) / len(rows):.1f} | {median(first)} | "
            f"{', '.join(rewrites) or 'none'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--scenario", choices=tuple(SCENARIOS))
    parser.add_argument("--clock", choices=[m.value for m in ClockMode], default=ClockMode.NON_PAUSING.value)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-ticks", type=int, default=1800)
    parser.add_argument("--latency-scale", type=float, default=1.0, help="virtual clock: ticks per latency second / 15")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", action="store_true", help="only print the table for episodes under --out")
    args = parser.parse_args()
    if args.summarize:
        print(summarize(args.out), end="")
        return
    for index in range(args.episodes):
        stamp = time.strftime("%Y%m%dT%H%M%S")
        folder = args.out / f"{args.condition}_{args.scenario}_{args.clock}_{stamp}_{index}"
        folder.mkdir(parents=True)
        record = run_episode(
            args.condition, args.scenario, ClockMode(args.clock), folder, args.max_ticks, args.latency_scale
        )
        summary = {k: record[k] for k in ("condition", "scenario", "clock_mode", "success", "end_reason",
                                          "sim_time_s", "wall_time_s", "model_calls")}
        print(json.dumps({**summary, "swaps": len(record["swaps"]), "folder": str(folder)}), flush=True)


if __name__ == "__main__":
    main()
