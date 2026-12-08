# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side safety checker. The agent side never holds a reference to it."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from policies.async_rlm.contract import Observation, SafeTarget, Vec3


@dataclass(frozen=True)
class SafetyLimits:
    """Bounds every applied target must satisfy.

    ``max_offset_m`` and ``max_rotation_rad`` match Agent-EEF's defaults
    (``max_translation_m``, ``max_rotation_rad`` in ``agent_eef.py``): a target
    may lie at most that far from the measured pose. ``max_step_m`` bounds how
    far the target may move between consecutive ticks.
    """

    workspace_min: Vec3 = (0.2, -0.4, 0.0)
    workspace_max: Vec3 = (0.8, 0.4, 0.6)
    max_offset_m: float = 0.05
    max_step_m: float = 0.08
    max_rotation_rad: float = 0.35
    gripper_min: float = 0.0
    gripper_max: float = 1.0
    program_budget_s: float = 0.02


@dataclass(frozen=True)
class Rejected:
    reason: str


TARGET_KEYS = frozenset({"position", "quaternion_wxyz", "gripper"})


def _finite_vector(value: Any, size: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return None
    result = tuple(float(item) for item in value)
    return result if all(math.isfinite(item) for item in result) else None


def _rotation_between(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return 2.0 * math.acos(min(1.0, dot))


class SafetyChecker:
    def __init__(self, limits: SafetyLimits = SafetyLimits()) -> None:
        self.limits = limits

    def validate(self, raw: object) -> SafeTarget | Rejected:
        """State-independent checks: shape, finiteness, workspace, gripper range."""

        limits = self.limits
        if not isinstance(raw, Mapping) or set(raw) != TARGET_KEYS:
            return Rejected(f"target must be a mapping with exactly {sorted(TARGET_KEYS)}")
        position = _finite_vector(raw["position"], 3)
        if position is None:
            return Rejected("position must be 3 finite numbers")
        quaternion = _finite_vector(raw["quaternion_wxyz"], 4)
        if quaternion is None:
            return Rejected("quaternion_wxyz must be 4 finite numbers")
        norm = math.sqrt(sum(q * q for q in quaternion))
        if norm < 1e-9:
            return Rejected("quaternion_wxyz must be nonzero")
        gripper = _finite_vector([raw["gripper"]], 1)
        if gripper is None or not limits.gripper_min <= gripper[0] <= limits.gripper_max:
            return Rejected(f"gripper must be a finite number in [{limits.gripper_min}, {limits.gripper_max}]")
        if any(p < lo or p > hi for p, lo, hi in zip(position, limits.workspace_min, limits.workspace_max)):
            return Rejected("position lies outside the workspace box")
        return SafeTarget(position, tuple(q / norm for q in quaternion), gripper[0])

    def check(self, raw: object, measured: Observation, last_safe: SafeTarget) -> SafeTarget | Rejected:
        """Full per-tick check: validate, then bound offset, rotation and step."""

        target = self.validate(raw)
        if isinstance(target, Rejected):
            return target
        limits = self.limits
        offset = math.dist(target.position, measured.ee_pos)
        if offset > limits.max_offset_m + 1e-12:
            return Rejected(f"target is {offset:.4f} m from the measured EEF; limit {limits.max_offset_m} m")
        step = math.dist(target.position, last_safe.position)
        if step > limits.max_step_m + 1e-12:
            return Rejected(f"target moved {step:.4f} m in one tick; limit {limits.max_step_m} m")
        rotation = _rotation_between(target.quaternion_wxyz, measured.ee_quat)
        if rotation > limits.max_rotation_rad + 1e-12:
            return Rejected(f"target rotates {rotation:.4f} rad from the measured EEF; limit {limits.max_rotation_rad}")
        return target
