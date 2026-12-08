# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from policies.async_rlm.contract import SafeTarget
from policies.async_rlm.env import DOWN_QUAT, FakeEnv
from policies.async_rlm.safety import Rejected, SafetyChecker


@pytest.fixture
def setup():
    observation = FakeEnv().observe()
    return SafetyChecker(), observation, SafeTarget.hold(observation)


def raw(position, quaternion=DOWN_QUAT, gripper=0.0):
    return {"position": list(position), "quaternion_wxyz": list(quaternion), "gripper": gripper}


def shifted(observation, dx=0.0, dy=0.0, dz=0.0):
    x, y, z = observation.ee_pos
    return (x + dx, y + dy, z + dz)


def test_small_step_is_accepted(setup):
    checker, observation, last = setup
    result = checker.check(raw(shifted(observation, dz=-0.03)), observation, last)
    assert isinstance(result, SafeTarget)


@pytest.mark.parametrize(
    "candidate, reason",
    [
        (None, "mapping"),
        ({"position": [0.5, 0.0, 0.3]}, "mapping"),
        (raw((0.5, 0.0)), "position"),
        (raw((0.5, math.nan, 0.3)), "position"),
        (raw((0.5, 0.0, 0.3), quaternion=(0, 0, 0, 0)), "nonzero"),
        (raw((0.5, 0.0, 0.3), quaternion=(1, 0, 0)), "quaternion"),
        (raw((0.5, 0.0, 0.3), gripper=1.5), "gripper"),
        (raw((0.5, 0.0, 0.3), gripper=True), "gripper"),
        (raw((0.5, 0.0, 0.9)), "workspace"),
    ],
)
def test_static_violations_are_rejected(setup, candidate, reason):
    checker, observation, last = setup
    result = checker.check(candidate, observation, last)
    assert isinstance(result, Rejected) and reason in result.reason


def test_offset_from_measured_is_bounded(setup):
    checker, observation, last = setup
    result = checker.check(raw(shifted(observation, dx=0.06)), observation, last)
    assert isinstance(result, Rejected) and "from the measured EEF" in result.reason


def test_step_from_last_safe_target_is_bounded(setup):
    checker, observation, _ = setup
    far_last = SafeTarget(shifted(observation, dx=-0.05), DOWN_QUAT, 0.0)
    result = checker.check(raw(shifted(observation, dx=0.04)), observation, far_last)
    assert isinstance(result, Rejected) and "in one tick" in result.reason


def test_rotation_is_bounded(setup):
    checker, observation, last = setup
    half = 0.5 / 2
    tilted = (math.cos(half), math.sin(half), 0.0, 0.0)
    result = checker.check(raw(observation.ee_pos, quaternion=tilted), observation, last)
    assert isinstance(result, Rejected) and "rotates" in result.reason
