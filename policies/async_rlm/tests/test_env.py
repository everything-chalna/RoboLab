# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from policies.async_rlm.contract import SafeTarget
from policies.async_rlm.env import DOWN_QUAT, FakeEnv, RoboLabAdapter


def drive(env, position, gripper, ticks):
    for _ in range(ticks):
        env.apply(SafeTarget(position, DOWN_QUAT, gripper))


def test_eef_speed_is_bounded():
    env = FakeEnv()
    start = env.observe().ee_pos
    drive(env, (0.75, 0.3, 0.05), 0.0, 1)
    moved = sum((a - b) ** 2 for a, b in zip(env.observe().ee_pos, start)) ** 0.5
    assert moved == pytest.approx(env.config.max_speed_m_per_tick)


def test_grasp_on_cube_lifts_to_success():
    env = FakeEnv()
    x, y = env.config.object_xy
    drive(env, (x, y, 0.12), 0.0, 40)
    drive(env, (x, y, 0.02), 0.0, 15)
    drive(env, (x, y, 0.02), 1.0, 4)
    assert env.observe().gripper_pos == env.config.grasp_width
    drive(env, (x, y, 0.2), 1.0, 20)
    assert env.succeeded()


def test_closing_beside_cube_closes_empty():
    env = FakeEnv()
    x, y = env.config.object_xy
    drive(env, (x + 0.03, y, 0.12), 0.0, 40)
    drive(env, (x + 0.03, y, 0.02), 0.0, 15)
    drive(env, (x + 0.03, y, 0.2), 1.0, 25)
    assert env.observe().gripper_pos == 1.0
    assert not env.succeeded()


def test_robolab_adapter_is_a_stub():
    with pytest.raises(NotImplementedError):
        RoboLabAdapter().observe()
