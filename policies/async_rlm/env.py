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

    def terminated(self) -> bool:
        """True once the env has ended the episode on its own (success, failure or its time limit)."""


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
    workspace_min: Vec3 = (0.2, -0.4, 0.0)
    workspace_max: Vec3 = (0.8, 0.4, 0.6)
    nudge: Nudge | None = None
    slip: Slip | None = None


@dataclass(frozen=True)
class Nudge:
    """Moves the cube by (dx, dy) the first time the open EEF descends below trigger_z."""

    trigger_z: float
    dx: float
    dy: float


@dataclass(frozen=True)
class Slip:
    """The held cube slips out once when it is first lifted to trigger_z and lands at (dx, dy) on the table."""

    trigger_z: float
    dx: float
    dy: float


@dataclass(frozen=True)
class OrthoCamera:
    """Orthographic camera: pixel (row, col) maps linearly onto two world axes.

    Column c covers world axis ``col_axis`` from ``col_min`` (c = 0) to
    ``col_max`` (c = width); row r covers ``row_axis`` from ``row_start``
    (r = 0) to ``row_end`` (r = height). ``centred_on_eef`` shifts both
    ranges so the EEF sits at the image centre.
    """

    name: str
    size: int
    col_axis: int
    col_min: float
    col_max: float
    row_axis: int
    row_start: float
    row_end: float
    centred_on_eef: bool = False

    def pixel(self, point: Vec3, eef: Vec3) -> tuple[int, int]:
        shift_col = eef[self.col_axis] if self.centred_on_eef else 0.0
        shift_row = eef[self.row_axis] if self.centred_on_eef else 0.0
        col = (point[self.col_axis] - shift_col - self.col_min) / (self.col_max - self.col_min) * self.size
        row = (point[self.row_axis] - shift_row - self.row_start) / (self.row_end - self.row_start) * self.size
        return int(math.floor(row)), int(math.floor(col))

    def describe(self) -> str:
        axes = "xyz"
        frame = "relative to the EEF" if self.centred_on_eef else "in the robot base frame"
        return (
            f"{self.name}: {self.size}x{self.size} RGB, orthographic, {frame}. "
            f"Column 0..{self.size} spans {axes[self.col_axis]} = {self.col_min}..{self.col_max} m; "
            f"row 0..{self.size} spans {axes[self.row_axis]} = {self.row_start}..{self.row_end} m."
        )


CAMERAS = (
    OrthoCamera(CAMERA_NAMES[0], 96, 0, 0.2, 0.8, 1, -0.3, 0.3),
    OrthoCamera(CAMERA_NAMES[1], 96, 0, 0.2, 0.8, 2, 0.6, 0.0),
    OrthoCamera(CAMERA_NAMES[2], 64, 0, -0.1, 0.1, 1, -0.1, 0.1, centred_on_eef=True),
)
CAMERA_GUIDE = "\n".join(camera.describe() for camera in CAMERAS)
TABLE_RGB = (200, 200, 200)
CUBE_RGB = (220, 30, 30)
EEF_RGB = (30, 60, 220)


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
        self._nudged = False
        self._slipped = False

    def observe(self) -> Observation:
        return Observation(
            tick=self._tick,
            ee_pos=self._ee,
            ee_quat=self._quat,
            gripper_pos=self._gripper,
            images=tuple(self._render(camera) for camera in CAMERAS),
        )

    def apply(self, target: SafeTarget) -> None:
        config = self.config
        delta = tuple(t - p for t, p in zip(target.position, self._ee))
        distance = math.sqrt(sum(d * d for d in delta))
        scale = min(1.0, config.max_speed_m_per_tick / distance) if distance > 0 else 0.0
        self._ee = tuple(p + d * scale for p, d in zip(self._ee, delta))
        self._maybe_nudge()
        self._quat = target.quaternion_wxyz
        self._gripper = self._next_gripper(target.gripper)
        if self._attached:
            self._object = (self._ee[0], self._ee[1], max(config.object_half_height, self._ee[2]))
            self._maybe_slip()
        self._tick += 1

    def succeeded(self) -> bool:
        return self._attached and self._object[2] >= self.config.success_height_m

    def terminated(self) -> bool:
        return False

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

    def _maybe_nudge(self) -> None:
        nudge = self.config.nudge
        if nudge is None or self._nudged or self._attached or self._ee[2] >= nudge.trigger_z:
            return
        self._nudged = True
        x, y, z = self._object
        self._object = (x + nudge.dx, y + nudge.dy, z)

    def _maybe_slip(self) -> None:
        slip = self.config.slip
        if slip is None or self._slipped or self._object[2] < slip.trigger_z:
            return
        self._slipped = True
        self._attached = False
        x, y, _ = self._object
        self._object = (x + slip.dx, y + slip.dy, self.config.object_half_height)

    def _render(self, camera: OrthoCamera) -> Image:
        size = camera.size
        pixels = bytearray(bytes(TABLE_RGB) * size * size)
        half = self.config.object_half_height
        for point, rgb, radius in ((self._object, CUBE_RGB, half), (self._ee, EEF_RGB, 0.006)):
            lo = camera.pixel(tuple(c - radius for c in point), self._ee)
            hi = camera.pixel(tuple(c + radius for c in point), self._ee)
            for row in range(max(0, min(lo[0], hi[0])), min(size, max(lo[0], hi[0]) + 1)):
                for col in range(max(0, min(lo[1], hi[1])), min(size, max(lo[1], hi[1]) + 1)):
                    offset = (row * size + col) * 3
                    pixels[offset:offset + 3] = bytes(rgb)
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
