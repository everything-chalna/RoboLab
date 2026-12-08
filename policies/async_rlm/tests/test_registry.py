# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from policies.async_rlm.env import FakeEnv
from policies.async_rlm.registry import FALLBACK_VERSION, Fault, ProgramRegistry, compile_controller, lint_controller
from policies.async_rlm.safety import Rejected, SafetyChecker

HOLD = '''
def control(obs, state):
    return {"position": list(obs.ee_pos), "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
'''

CRASH_WHEN_CLOSED = '''
def control(obs, state):
    if obs.gripper_pos > 0.5:
        return undefined_helper(obs)
    return {"position": list(obs.ee_pos), "quaternion_wxyz": list(obs.ee_quat), "gripper": 0.0}
'''


def window():
    return [FakeEnv().observe()]


def registry(timer=None):
    checker = SafetyChecker()
    return ProgramRegistry(checker, timer=timer) if timer else ProgramRegistry(checker)


def test_candidate_waits_for_tick_boundary():
    reg = registry()
    program = reg.propose(HOLD, "rewriter", window(), based_on_tick=3)
    assert reg.current is None
    record = reg.commit_pending(tick=7)
    assert reg.current is program
    assert (record.kind, record.from_version, record.to_version, record.plan_age_ticks) == ("swap", None, 1, 4)
    assert reg.commit_pending(tick=8) is None


def test_newer_candidate_replaces_staged_one():
    reg = registry()
    reg.propose(HOLD, "a", window(), 0)
    second = reg.propose(HOLD, "b", window(), 0)
    reg.commit_pending(tick=1)
    assert reg.current is second


def test_compile_error_and_missing_entry_point_are_rejected():
    reg = registry()
    assert isinstance(reg.propose("def control(:", "x", window(), 0), Rejected)
    assert isinstance(reg.propose("x = 1", "x", window(), 0), Rejected)
    assert isinstance(reg.propose("import os\ndef control(obs, state): pass", "x", window(), 0), Rejected)


def test_smoke_test_rejects_unsafe_output():
    bad = "def control(obs, state):\n    return {'position': [9, 9, 9], 'quaternion_wxyz': [1, 0, 0, 0], 'gripper': 0}"
    result = registry().propose(bad, "x", window(), 0)
    assert isinstance(result, Rejected) and "workspace" in result.reason


def test_fault_rolls_back_to_previous_version():
    reg = registry()
    reg.propose(HOLD, "w", window(), 0)
    reg.commit_pending(tick=1)
    reg.propose(CRASH_WHEN_CLOSED, "w", window(), 0)
    reg.commit_pending(tick=2)
    closed = replace(FakeEnv().observe(), gripper_pos=1.0)
    assert isinstance(reg.run(closed), Fault)
    record = reg.rollback(tick=3, reason="fault")
    assert (record.kind, record.from_version, record.to_version) == ("rollback", 2, 1)


def test_rollback_without_history_installs_fallback():
    reg = registry()
    reg.propose(HOLD, "w", window(), 0)
    reg.commit_pending(tick=1)
    record = reg.rollback(tick=2, reason="fault")
    assert record.kind == "fallback" and reg.current.version == FALLBACK_VERSION


def test_overrun_is_a_fault():
    clock = iter([0.0, 1.0])
    reg = registry(timer=lambda: next(clock))
    result = reg.propose(HOLD, "w", window(), 0)
    assert isinstance(result, Rejected) and "time budget" in result.reason


def test_swap_log_is_tick_ordered():
    reg = registry()
    for tick in range(1, 4):
        reg.propose(HOLD, "w", window(), 0)
        reg.commit_pending(tick)
    assert [r.tick for r in reg.log] == [1, 2, 3]
    assert [r.to_version for r in reg.log] == [1, 2, 3]


def test_lint_rejects_an_import_with_its_line_and_the_fix():
    source = "import math\n" + HOLD
    problem = lint_controller(source)
    assert problem.startswith("line 1: import statements are not allowed")
    assert "math.sqrt(...)" in problem
    assert compile_controller(source) == Rejected("lint: " + problem)


def test_lint_rejects_forbidden_builtins_dunders_and_a_wrong_entry():
    assert "open does not exist here" in lint_controller(HOLD.replace("list(obs.ee_pos)", "open('x')"))
    assert "attribute __class__" in lint_controller(HOLD.replace("obs.ee_pos", "obs.__class__"))
    assert "exactly two arguments" in lint_controller(HOLD.replace("(obs, state)", "(obs)"))
    assert "must define control" in lint_controller(HOLD.replace("def control", "def ctl"))
    assert lint_controller(HOLD) is None
    assert lint_controller("def control(obs, state):\n    sum = 1\n    return sum\n") is None
