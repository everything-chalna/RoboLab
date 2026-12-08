# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observation and target types shared by the host loop and the agent side.

The observation carries only what RoboLab's Agent-EEF policy gives its model:
three RGB views plus the measured end-effector pose and gripper reading
(``policies/ai_native/common/agent_eef.py``, ``DESIGN.md``). Joint state,
depth, object poses and predicates have no field here, so no adapter can pass
them through.
"""

from __future__ import annotations

from dataclasses import dataclass

CAMERA_NAMES = ("over_shoulder_left_camera", "over_shoulder_right_camera", "wrist_cam")
PROPRIO_KEYS = ("ee_pos", "ee_quat", "gripper_pos")
CONTROL_HZ = 15.0
GRIPPER_CLOSED_THRESHOLD = 0.5

Vec3 = tuple[float, float, float]
QuatWXYZ = tuple[float, float, float, float]


@dataclass(frozen=True)
class Image:
    """Grayscale camera frame, row-major, one byte per pixel."""

    width: int
    height: int
    pixels: bytes


@dataclass(frozen=True)
class Observation:
    """One control step of non-privileged sensing."""

    tick: int
    ee_pos: Vec3
    ee_quat: QuatWXYZ
    gripper_pos: float
    images: tuple[Image, Image, Image]


@dataclass(frozen=True)
class SafeTarget:
    """An EEF target that passed the host safety checker; only the checker builds one."""

    position: Vec3
    quaternion_wxyz: QuatWXYZ
    gripper: float

    @classmethod
    def hold(cls, observation: Observation) -> SafeTarget:
        closed = observation.gripper_pos >= GRIPPER_CLOSED_THRESHOLD
        return cls(observation.ee_pos, observation.ee_quat, 1.0 if closed else 0.0)
