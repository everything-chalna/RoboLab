# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Environment adapters: a kinematic FakeEnv for CPU runs and a RoboLab stub."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from policies.async_rlm.contract import CAMERA_NAMES, GRIPPER_CLOSED_THRESHOLD, Image, Observation, SafeTarget, Vec3

DOWN_QUAT = (1.0, 0.0, 0.0, 0.0)


class Env(Protocol):
    def observe(self) -> Observation: ...

    def apply(self, target: SafeTarget) -> None:
        """Advance one control tick toward the target."""

    def succeeded(self) -> bool:
        """Host-side success check; never exposed to the agent side."""


@dataclass(frozen=True)
class FakeEnvConfig:
    object_xy: tuple[float, float] = (0.55, 0.10)
    object_half_height: float = 0.02
    start_ee: Vec3 = (0.45, -0.05, 0.30)
    max_speed_m_per_tick: float = 0.01
    gripper_rate_per_tick: float = 0.25
    grasp_tolerance_xy_m: float = 0.015
    grasp_tolerance_z_m: float = 0.02
    grasp_width: float = 0.6
    success_height_m: float = 0.15
    image_size: int = 16
    workspace_min: Vec3 = (0.2, -0.4, 0.0)
    workspace_max: Vec3 = (0.8, 0.4, 0.6)


class FakeEnv:
    """Pure-python kinematic EEF with a toy grasp.

    The EEF moves straight toward the target at a bounded speed. Closing the
    gripper on the cube stops the reading at ``grasp_width`` and attaches
    the cube; closing on nothing runs the reading to 1.0. Success means the
    attached cube is lifted to ``success_height_m``.
    """

    def __init__(self, config: FakeEnvConfig = FakeEnvConfig()) -> None:
        self.config = config
        self._tick = 0
        self._ee = config.start_ee
        self._quat = DOWN_QUAT
        self._gripper = 0.0
        self._object = (config.object_xy[0], config.object_xy[1], config.object_half_height)
        self._attached = False

    def observe(self) -> Observation:
        return Observation(
            tick=self._tick,
            ee_pos=self._ee,
            ee_quat=self._quat,
            gripper_pos=self._gripper,
            images=tuple(self._render(name) for name in CAMERA_NAMES),
        )

    def apply(self, target: SafeTarget) -> None:
        config = self.config
        delta = tuple(t - p for t, p in zip(target.position, self._ee))
        distance = math.sqrt(sum(d * d for d in delta))
        scale = min(1.0, config.max_speed_m_per_tick / distance) if distance > 0 else 0.0
        self._ee = tuple(p + d * scale for p, d in zip(self._ee, delta))
        self._quat = target.quaternion_wxyz
        self._gripper = self._next_gripper(target.gripper)
        if self._attached:
            self._object = (self._ee[0], self._ee[1], max(config.object_half_height, self._ee[2]))
        self._tick += 1

    def succeeded(self) -> bool:
        return self._attached and self._object[2] >= self.config.success_height_m

    def _next_gripper(self, command: float) -> float:
        config = self.config
        if command < GRIPPER_CLOSED_THRESHOLD:
            self._attached = False
            return max(0.0, self._gripper - config.gripper_rate_per_tick)
        if self._attached:
            return self._gripper
        closed = min(1.0, self._gripper + config.gripper_rate_per_tick)
        if closed >= config.grasp_width and self._cube_between_fingers():
            self._attached = True
            return config.grasp_width
        return closed

    def _cube_between_fingers(self) -> bool:
        config = self.config
        dx, dy = self._ee[0] - self._object[0], self._ee[1] - self._object[1]
        return (
            math.hypot(dx, dy) <= config.grasp_tolerance_xy_m
            and abs(self._ee[2] - self._object[2]) <= config.grasp_tolerance_z_m
        )

    def _render(self, camera: str) -> Image:
        """Coarse top-down occupancy frame; the wrist view is centred on the EEF."""

        config = self.config
        size = config.image_size
        lo, hi = config.workspace_min, config.workspace_max
        centre = (self._ee[0], self._ee[1]) if camera == "wrist_cam" else ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
        span = 0.2 if camera == "wrist_cam" else hi[0] - lo[0]
        pixels = bytearray(size * size)
        for point, value in ((self._object, 255), (self._ee, 128)):
            col = int((point[0] - centre[0]) / span * size + size / 2)
            row = int((point[1] - centre[1]) / span * size + size / 2)
            if 0 <= col < size and 0 <= row < size:
                pixels[row * size + col] = value
        return Image(size, size, bytes(pixels))


class RoboLabAdapter:
    """Stub for Phase 2: maps a RoboLab DROID observation onto ``Observation``.

    The adapter will read ``ee_pos``, ``ee_quat``, ``gripper_pos`` and the three
    ``CAMERA_NAMES`` RGB views, and send each ``SafeTarget`` through
    ``policies.ai_native.direct_api.eef_specs.DROID_SPEC`` as an absolute-IK action.
    """

    def observe(self) -> Observation:
        raise NotImplementedError("RoboLabAdapter needs Isaac Sim; Phase 2 implements it")

    def apply(self, target: SafeTarget) -> None:
        raise NotImplementedError("RoboLabAdapter needs Isaac Sim; Phase 2 implements it")

    def succeeded(self) -> bool:
        raise NotImplementedError("RoboLabAdapter needs Isaac Sim; Phase 2 implements it")
