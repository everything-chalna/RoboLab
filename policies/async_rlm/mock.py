# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mocked model: scripted replies per role with configurable latency.

The scripts stand in for an LLM. Each scenario fixes a knowledge sequence:
the cube position estimates the agent side holds, in order. The first
program uses the first estimate; each rewrite uses the next one. The scripts
read only the AgentView variables, never FakeEnv internals, but the
estimates themselves are given, not inferred from images. Results therefore
measure the plumbing, not agent intelligence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

from policies.async_rlm.agents import ModelReply, ModelRequest
from policies.async_rlm.env import FakeEnvConfig
from policies.async_rlm.registry import compile_controller
from policies.async_rlm.safety import Rejected

XY = tuple[float, float]

_GRASP_TEMPLATE = '''
GOAL_XY = ({x!r}, {y!r})
HOVER_Z = 0.12
GRASP_Z = 0.02
LIFT_Z = 0.25
STEP = 0.04
TOL = 0.004


def control(obs, state):
    x, y, z = obs.ee_pos
    g = obs.gripper_pos
    if "phase" not in state:
        state["phase"] = "lift" if 0.55 <= g <= 0.95 else ("release" if g > 0.05 else "approach")
    gx, gy = GOAL_XY

    def toward(tx, ty, tz, grip):
        dx, dy, dz = tx - x, ty - y, tz - z
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        s = min(1.0, STEP / d) if d > 0 else 0.0
        return {{"position": [x + dx * s, y + dy * s, z + dz * s], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper": grip}}

    def near(tx, ty, tz):
        return math.sqrt((tx - x) ** 2 + (ty - y) ** 2 + (tz - z) ** 2) < TOL

    phase = state["phase"]
    if phase == "release":
        if g <= 0.05 and z >= HOVER_Z - TOL:
            state["phase"] = "approach"
        return toward(x, y, HOVER_Z, 0.0)
    if phase == "approach":
        if near(gx, gy, HOVER_Z):
            state["phase"] = "descend"
        return toward(gx, gy, HOVER_Z, 0.0)
    if phase == "descend":
        if near(gx, gy, GRASP_Z):
            state["phase"] = "close"
        return toward(gx, gy, GRASP_Z, 0.0)
    if phase == "close":
        if g >= 0.55:
            state["phase"] = "lift"
        return {close_expr}
    return {lift_expr}
'''

Bug = Literal["crash", "unsafe"]
_CLOSE = "toward(gx, gy, GRASP_Z, 1.0)"
_LIFT = "toward(x, y, LIFT_Z, 1.0)"
_BUGS: dict[Bug, dict[str, str]] = {
    "crash": {"close_expr": "close_gripper(" + _CLOSE + ")", "lift_expr": _LIFT},
    "unsafe": {"close_expr": _CLOSE, "lift_expr": "{**" + _LIFT + ', "position": [x, y, LIFT_Z]}'},
}


def grasp_program(xy: XY, *, bug: Bug | None = None) -> str:
    """Pick-and-lift controller for a cube believed to sit at ``xy``.

    Both bugs sit in phases a smoke window recorded before the grasp never
    reaches. ``crash`` calls an undefined helper when closing; ``unsafe``
    jumps the lift target straight to LIFT_Z, which the checker rejects.
    """

    exprs = _BUGS[bug] if bug else {"close_expr": _CLOSE, "lift_expr": _LIFT}
    return _GRASP_TEMPLATE.format(x=xy[0], y=xy[1], **exprs)


def constant_program(raw: dict) -> str:
    return f"def control(obs, state):\n    return {raw!r}\n"


@dataclass(frozen=True)
class Scenario:
    name: str
    env: FakeEnvConfig
    estimates: tuple[XY, ...]
    first_rewrite_bug: Bug | None = None

    def rewrites(self) -> list[str]:
        programs = [grasp_program(xy) for xy in self.estimates[1:]]
        if self.first_rewrite_bug and programs:
            programs.insert(0, grasp_program(self.estimates[1], bug=self.first_rewrite_bug))
        return programs


def _scenarios() -> dict[str, Scenario]:
    env = FakeEnvConfig()
    true_xy = env.object_xy
    miscalibrated = (true_xy[0] + 0.03, true_xy[1])
    return {
        scenario.name: scenario
        for scenario in (
            Scenario("calibrated", env, (true_xy,)),
            Scenario("miscalibrated", env, (miscalibrated, true_xy)),
            Scenario("faulty_rewrite", env, (miscalibrated, true_xy), first_rewrite_bug="crash"),
            Scenario("unsafe_rewrite", env, (miscalibrated, true_xy), first_rewrite_bug="unsafe"),
        )
    }


SCENARIOS = _scenarios()

EMPTY_GRASP_READING = 0.95
STALL_WINDOW_TICKS = 45
STALL_DISTANCE_M = 0.005


def detect_failure(variables) -> str:
    """Failure-detector script: an empty grasp or a stalled EEF, from proprioception only."""

    obs = variables["obs"]
    if obs.gripper_pos >= EMPTY_GRASP_READING:
        return f"empty_grasp: gripper reading {obs.gripper_pos:.2f} at z={obs.ee_pos[2]:.3f}"
    history = variables["history"]
    if variables["current_version"] is not None and len(history) >= STALL_WINDOW_TICKS:
        recent = history[-STALL_WINDOW_TICKS:]
        travel = max(math.dist(o.ee_pos, recent[-1].ee_pos) for o in recent)
        if travel < STALL_DISTANCE_M:
            return f"stalled: EEF moved {travel * 1000:.1f} mm over {STALL_WINDOW_TICKS} ticks"
    return ""


def summarize_progress(variables) -> str:
    history = variables["history"]
    first, last = history[0], history[-1]
    return (
        f"ticks {first.tick}-{last.tick}: z {first.ee_pos[2]:.3f}->{last.ee_pos[2]:.3f}, "
        f"gripper {last.gripper_pos:.2f}, program v{variables['current_version']}"
    )


class _PerStepScript:
    """Per-step baseline: one held target per call from the same knowledge sequence."""

    def __init__(self, scenario: Scenario) -> None:
        self._estimates = list(scenario.estimates)
        self._index = 0
        self._state: dict = {}
        self._controller = self._compile()

    def _compile(self):
        controller = compile_controller(grasp_program(self._estimates[self._index]))
        assert not isinstance(controller, Rejected)
        return controller

    def __call__(self, request: ModelRequest) -> ModelReply:
        obs = request.variables["obs"]
        if obs.gripper_pos >= EMPTY_GRASP_READING and self._state.get("phase") == "lift":
            self._index = min(self._index + 1, len(self._estimates) - 1)
            self._controller, self._state = self._compile(), {}
        return ModelReply(constant_program(self._controller(obs, self._state)))


@dataclass
class ScriptedModel:
    """Deterministic stand-in for the model. Latency is base plus injected extra delay."""

    scenario: Scenario
    per_step: bool = False
    base_latency_s: float = 1.0
    extra_latency_s: float = 0.0
    _rewrites: list[str] = field(init=False)
    _scripts: dict[str, Callable[[ModelRequest], ModelReply]] = field(init=False)

    def __post_init__(self) -> None:
        self._rewrites = self.scenario.rewrites()
        initial = grasp_program(self.scenario.estimates[0])
        self._scripts = {
            "parent": _PerStepScript(self.scenario) if self.per_step else (lambda _: ModelReply(initial)),
            "progress_analyst": lambda r: ModelReply(summarize_progress(r.variables)),
            "failure_detector": lambda r: ModelReply(detect_failure(r.variables)),
            "program_rewriter": lambda _: ModelReply(self._rewrites.pop(0) if self._rewrites else ""),
        }

    def latency_s(self, request: ModelRequest) -> float:
        return self.base_latency_s + self.extra_latency_s

    def complete(self, request: ModelRequest) -> ModelReply:
        return self._scripts[request.role](request)
