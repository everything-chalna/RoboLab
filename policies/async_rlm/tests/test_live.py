# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time

from policies.async_rlm.agents import ClockMode
from policies.async_rlm.env import FakeEnv, FakeEnvConfig
from policies.async_rlm.live import LiveConfig, LiveHost
from policies.async_rlm.live_client import Host
from policies.async_rlm.mock import grasp_program

FAST = 300.0


def start(config):
    host = LiveHost(FakeEnv(), "lift the cube", config)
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
    host = LiveHost(FakeEnv(config), "lift the cube", LiveConfig())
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
