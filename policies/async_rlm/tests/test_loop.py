# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from policies.async_rlm.env import FakeEnv
from policies.async_rlm.loop import HostLoop, LoopConfig
from policies.async_rlm.registry import FALLBACK_VERSION
from policies.async_rlm.watchdog import TickOutcome, Watchdog

DESCEND = '''
def control(obs, state):
    x, y, z = obs.ee_pos
    return {"position": [x, y, max(0.1, z - 0.02)], "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
'''

JUMP_WHEN_LOW = '''
def control(obs, state):
    x, y, z = obs.ee_pos
    if z < 0.2:
        return {"position": [x + 0.2, y, z], "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
    return {"position": [x, y, z - 0.02], "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
'''

CRASH_WHEN_LOW = '''
def control(obs, state):
    x, y, z = obs.ee_pos
    if z < 0.2:
        return 1 / 0
    return {"position": [x, y, z - 0.02], "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
'''


class ProposeAt:
    """Agent side that proposes fixed sources at fixed ticks."""

    def __init__(self, schedule):
        self.schedule = dict(schedule)
        self.results = {}

    def advance(self, tick, host):
        if tick in self.schedule:
            self.results[tick] = host.propose(self.schedule[tick], "test", tick)


def run(schedule, ticks=60):
    loop = HostLoop(FakeEnv(), ProposeAt(schedule), "test", LoopConfig(max_ticks=ticks))
    loop.run()
    return loop


def test_robot_holds_until_a_program_arrives():
    loop = run({10: DESCEND}, ticks=20)
    assert loop.stats.outcomes[TickOutcome.HOLDING] == 10
    assert loop.swap_log[0].tick == 10
    assert loop.env.observe().ee_pos[2] < FakeEnv().observe().ee_pos[2]


def test_rejected_targets_hold_and_trip_watchdog():
    loop = run({0: JUMP_WHEN_LOW})
    assert loop.stats.outcomes[TickOutcome.REJECTED] == 5
    assert loop.stats.watchdog_trips == 1
    assert loop.registry.current.version == FALLBACK_VERSION
    assert [e.kind for e in loop.events].count("watchdog_trip") == 1


def test_fault_rolls_back_to_previous_program():
    loop = run({0: DESCEND, 3: CRASH_WHEN_LOW})
    kinds = [r.kind for r in loop.swap_log]
    assert kinds == ["swap", "swap", "rollback"]
    assert loop.registry.current.version == 1
    assert loop.stats.outcomes[TickOutcome.FAULT] == 1


def test_watchdog_streak_resets_on_good_tick():
    dog = Watchdog(trip_after=3)
    pattern = [TickOutcome.FAULT, TickOutcome.REJECTED, TickOutcome.APPLIED, TickOutcome.FAULT, TickOutcome.FAULT]
    assert [dog.observe(o) for o in pattern] == [False] * 5
    assert dog.observe(TickOutcome.REJECTED) is True
