# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.env import FakeEnv, FakeEnvConfig
from policies.async_rlm.live import Brief, LiveConfig, LiveHost
from policies.async_rlm.live_client import Host, request
from policies.async_rlm.live_prompts import FAKE_BRIEF
from policies.async_rlm.mock import grasp_program

FAST = 300.0


def start(config):
    host = LiveHost(FakeEnv(), FAKE_BRIEF, config)
    url = host.serve()
    runner = threading.Thread(target=host.run, daemon=True)
    return host, url, runner


def test_non_pausing_agent_program_lifts_cube_over_http():
    host, url, runner = start(LiveConfig(hz=FAST, max_ticks=600))
    runner.start()
    agent = Host("writer", url)
    view = agent.view()
    assert view["images"]["wrist_cam"].shape == (64, 64, 3)
    result = agent.propose(grasp_program(FakeEnvConfig().object_xy))
    assert result["accepted"]
    runner.join(timeout=10)
    host.close()
    assert host.stats.end_reason == "success"
    assert host.loop.swap_log[0].to_version == 1


def test_paused_clock_stops_while_agent_thinks():
    host, url, runner = start(LiveConfig(clock_mode=ClockMode.PAUSED, hz=FAST, max_ticks=600))
    runner.start()
    agent = Host("thinker", url)
    agent.view()
    before = agent.status()["tick"]
    time.sleep(0.3)
    assert agent.status()["tick"] == before
    agent.propose(grasp_program(FakeEnvConfig().object_xy))
    while not agent.wait_ticks(30)["done"]:
        pass
    runner.join(timeout=10)
    host.close()
    assert host.stats.end_reason == "success"
    assert host.stats.paused_wall_s >= 0.25


def test_single_program_condition_refuses_second_program():
    host, url, runner = start(LiveConfig(hz=FAST, max_ticks=30, max_programs=1))
    agent = Host("writer", url)
    agent.view()
    assert agent.propose(grasp_program((0.5, 0.0)))["accepted"]
    second = agent.propose(grasp_program((0.5, 0.0)))
    host.close()
    assert not second["accepted"] and "1 program" in second["reason"]


def test_live_view_carries_no_object_coordinates():
    config = FakeEnvConfig(object_xy=(0.6173, 0.1789))
    host = LiveHost(FakeEnv(config), FAKE_BRIEF, LiveConfig())
    text = str(host.view("probe"))
    assert "0.6173" not in text and "0.1789" not in text


def test_paused_clock_waits_for_a_reserved_agent_until_it_waits():
    host, url, runner = start(LiveConfig(clock_mode=ClockMode.PAUSED, hz=FAST, max_ticks=600))
    runner.start()
    parent = Host("parent", url)
    parent.reserve("child")
    waiter = threading.Thread(target=parent.wait_ticks, args=(5,), daemon=True)
    waiter.start()
    time.sleep(0.3)
    assert parent.status()["tick"] == 0
    child = Host("child", url)
    child.wait_ticks(5)
    waiter.join(timeout=5)
    assert child.status()["tick"] >= 5
    host.close()


def test_clock_starts_only_after_every_expected_agent_registers():
    config = LiveConfig(hz=FAST, max_ticks=600, expected_agents=("parent", "child"))
    host, url, runner = start(config)
    runner.start()
    parent = Host("parent", url)
    time.sleep(0.3)
    status = parent.status()
    assert not status["started"] and status["tick"] == 0
    Host("child", url)
    assert parent.wait_ticks(3)["tick"] >= 3
    host.close()
    assert host.stats.prestart_wall_s >= 0.25
    assert set(host.stats.checkin_s) == {"parent", "child"} and host.stats.missing_at_start == []


def test_prestart_timeout_starts_the_clock_and_names_the_missing_agent():
    config = LiveConfig(hz=FAST, max_ticks=30, expected_agents=("parent", "late"), prestart_timeout_s=0.3)
    host, url, runner = start(config)
    runner.start()
    Host("parent", url)
    runner.join(timeout=10)
    host.close()
    assert host.stats.end_reason == "horizon"
    assert host.stats.missing_at_start == ["late"]


def test_paused_clock_runs_freely_once_the_single_writer_leaves():
    host, url, runner = start(LiveConfig(clock_mode=ClockMode.PAUSED, hz=FAST, max_ticks=600, max_programs=1))
    runner.start()
    writer = Host("writer", url)
    writer.view()
    assert writer.propose(grasp_program(FakeEnvConfig().object_xy))["accepted"]
    writer.leave()
    runner.join(timeout=10)
    host.close()
    assert host.stats.end_reason == "success"


def test_info_round_trips_the_brief_and_clock_over_http():
    config = LiveConfig(clock_mode=ClockMode.PAUSED, max_ticks=300, expected_agents=("writer",))
    host = LiveHost(FakeEnv(), FAKE_BRIEF, config)
    url = host.serve()
    info = request(url, "info", "driver")
    host.close()
    assert Brief.from_dict(info["brief"]) == FAKE_BRIEF
    assert info["clock_mode"] == "paused" and info["horizon_s"] == 20.0 and info["expected_agents"] == ["writer"]
    assert not host.stats.checkin_s


def test_virtual_clock_lands_a_call_after_its_latency_in_ticks():
    host, url, runner = start(LiveConfig(clock_mode=ClockMode.VIRTUAL, hz=15.0, max_ticks=600))
    runner.start()
    agent = Host("agent", url)
    time.sleep(0.2)
    assert agent.status()["tick"] == 0
    request(url, "call_start", "agent")
    time.sleep(0.4)
    assert agent.status()["tick"] <= 6
    landed = request(url, "call_end", "agent", latency_s=2.0)
    assert landed["tick"] == 30
    time.sleep(0.2)
    assert agent.status()["tick"] == 30
    host.close()
    assert [(c.start_tick, c.land_tick) for c in host.stats.calls] == [(0, 30)]


def test_virtual_clock_runs_during_a_sub_call_while_the_root_delegates():
    host, url, runner = start(LiveConfig(clock_mode=ClockMode.VIRTUAL, hz=15.0, max_ticks=600))
    runner.start()
    root = Host("root", url)
    root.reserve("sub1")
    request(url, "delegate", "root", on=True)
    request(url, "call_start", "sub1")
    assert request(url, "call_end", "sub1", latency_s=1.0)["tick"] == 15
    request(url, "leave", "sub1")
    request(url, "delegate", "root", on=False)
    time.sleep(0.2)
    assert root.status()["tick"] == 15
    root.leave()
    assert host.drain(timeout_s=1.0) == []
    host.close()


def test_latency_scale_multiplies_the_ticks_a_call_costs():
    config = LiveConfig(clock_mode=ClockMode.VIRTUAL, hz=15.0, max_ticks=600, latency_scale=2.0)
    host, url, runner = start(config)
    runner.start()
    Host("agent", url)
    request(url, "call_start", "agent")
    assert request(url, "call_end", "agent", latency_s=1.0)["tick"] == 30
    host.close()


class SlowEnv(FakeEnv):
    """Renders slower than the control rate, like RoboLab's ~3 Hz cameras."""

    def apply(self, target) -> None:
        time.sleep(0.1)
        super().apply(target)


def test_virtual_clock_answers_calls_while_the_env_steps_slower_than_real_time():
    host = LiveHost(SlowEnv(), FAKE_BRIEF, LiveConfig(clock_mode=ClockMode.VIRTUAL, hz=15.0, max_ticks=600))
    url = host.serve()
    threading.Thread(target=host.run, daemon=True).start()
    Host("agent", url)
    request(url, "call_start", "agent")
    time.sleep(0.5)
    landed = request(url, "call_end", "agent", latency_s=0.4)
    host.close()
    assert landed["tick"] == 6
    assert [(c.start_tick, c.land_tick) for c in host.stats.calls] == [(0, 6)]


def authoring_config(budget_s=30.0, max_calls=None):
    return LiveConfig(
        clock_mode=ClockMode.VIRTUAL, hz=15.0, max_ticks=600, authoring_budget_s=budget_s,
        authoring_max_calls=max_calls,
    )


def test_robot_stays_frozen_while_the_first_program_is_written():
    host, url, runner = start(authoring_config())
    runner.start()
    writer = Host("writer", url)
    request(url, "call_start", "writer")
    time.sleep(0.3)
    assert request(url, "call_end", "writer", latency_s=20.0)["tick"] == 0
    assert writer.status()["moving"] is False
    assert writer.propose(grasp_program(FakeEnvConfig().object_xy))["accepted"]
    writer.wait_ticks(3)
    writer.leave()
    host.close()
    assert host.stats.authoring_end == "program"
    assert host.stats.authoring_calls == 1
    assert [(c.start_tick, c.land_tick, c.authoring) for c in host.stats.calls] == [(0, 0, True)]


def test_robot_starts_moving_when_the_authoring_budget_runs_out():
    host, url, runner = start(authoring_config(budget_s=0.3))
    runner.start()
    agent = Host("writer", url)
    time.sleep(0.2)
    assert agent.status()["tick"] == 0
    agent.wait_ticks(2)
    agent.leave()
    host.close()
    assert host.stats.authoring_end == "budget"
    assert host.stats.authoring_wall_s >= 0.3


def test_a_call_running_when_the_robot_starts_is_charged_from_that_moment():
    host, url, runner = start(authoring_config())
    runner.start()
    root = Host("root", url)
    root.reserve("sub1")
    request(url, "call_start", "sub1")
    time.sleep(0.3)
    assert root.propose(grasp_program(FakeEnvConfig().object_xy))["accepted"]
    root.leave()
    time.sleep(0.4)
    landed = request(url, "call_end", "sub1", latency_s=20.0)["tick"]
    host.close()
    assert 4 <= landed <= 9
    assert host.stats.calls[0].authoring


def test_robot_starts_moving_when_the_authoring_calls_are_used_up():
    host, url, runner = start(authoring_config(max_calls=1))
    runner.start()
    agent = Host("writer", url)
    request(url, "call_start", "writer")
    request(url, "call_end", "writer", latency_s=1.0)
    assert agent.status()["moving"] is True
    request(url, "call_start", "writer")
    assert request(url, "call_end", "writer", latency_s=1.0)["tick"] >= 15
    agent.leave()
    host.close()
    assert host.stats.authoring_end == "calls"
    assert [c.authoring for c in host.stats.calls] == [True, False]
