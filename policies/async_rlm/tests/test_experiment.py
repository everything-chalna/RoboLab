# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.experiment import EXTRA_LATENCIES_S, EpisodeSpec, markdown_table, run_episode, sweep


def test_metrics_fields_and_json_round_trip():
    metrics = run_episode(EpisodeSpec("C", "faulty_rewrite", ClockMode.NON_PAUSING, 0.0))
    data = json.loads(json.dumps(asdict(metrics)))
    assert data["success"] is True
    assert (data["swaps"], data["rollbacks"], data["faults"]) == (3, 1, 1)
    assert data["holding_ticks"] == 15
    assert len(data["plan_age_at_swap_s"]) == 3
    assert all(age > 0 for age in data["plan_age_at_swap_s"])
    assert data["agent_calls"] > 3


def test_paused_mode_keeps_sim_time_and_charges_wall_time():
    fast = run_episode(EpisodeSpec("A", "calibrated", ClockMode.PAUSED, 0.0))
    slow = run_episode(EpisodeSpec("A", "calibrated", ClockMode.PAUSED, 16.0))
    assert fast.sim_time_to_success_s == slow.sim_time_to_success_s
    assert slow.wall_time_s > fast.wall_time_s


def test_sweep_covers_every_cell_and_renders():
    results = sweep(max_ticks=200)
    assert len(results) == 4 * 2 * 3 * len(EXTRA_LATENCIES_S)
    table = markdown_table(results)
    assert table.count("| A | paused |") == 4


def test_unsafe_rewrite_trips_watchdog_then_recovers():
    metrics = run_episode(EpisodeSpec("C", "unsafe_rewrite", ClockMode.NON_PAUSING, 0.0))
    assert metrics.success
    assert (metrics.rejected_targets, metrics.watchdog_trips, metrics.fallbacks) == (5, 1, 1)
