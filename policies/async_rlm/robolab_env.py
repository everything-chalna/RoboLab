# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RoboLab adapter: drives one DROID RobolabEnv (num_envs 1) through the host's Env protocol.

Observations carry only Agent-EEF fields: three RGB cameras and the measured
``ee_pos``, ``ee_quat`` and ``gripper_pos`` in the DROID robot-root frame.
Each host tick turns the checked EEF target into one bounded joint-position
action with RoboLab's own ``DroidJointTargetAdapter`` and runs one env step
(decimation 8 at 120 Hz physics = 15 Hz control). Import this module only
after Isaac Sim has launched.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch

from policies.ai_native.agentic.droid_joint_target import DroidJointTargetAdapter
from policies.ai_native.common.agent_eef import AgentEEFPlan, EffectorState
from policies.ai_native.common.prompts import DROID_EEF_FRAME_PROMPT, DROID_ROBOT_PROMPT
from policies.async_rlm.contract import CAMERA_NAMES, GRIPPER_CLOSED_THRESHOLD, Image, Observation, SafeTarget
from policies.async_rlm.live import Brief
from policies.async_rlm.safety import SafetyLimits
from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz

ROBOLAB_LIMITS = SafetyLimits(workspace_min=(0.15, -0.6, 0.0), workspace_max=(0.95, 0.6, 0.9))


def robolab_brief(goal: str, image_size: tuple[int, int]) -> Brief:
    width, height = image_size
    return Brief(
        goal=goal,
        robot=f"""{DROID_ROBOT_PROMPT} The simulator is Isaac Sim (NVIDIA RoboLab).
{DROID_EEF_FRAME_PROMPT}
The table-mount plane is z = 0. Each tick the host converts the target into one bounded
joint-position step (at most 0.02 m and 0.1 rad toward the target), so a target several
centimetres away takes several ticks to reach. Gripper command: 0 = open, 1 = closed; the gripper
reading obs.gripper_pos is 0 open to 1 closed and carries a little noise.""",
        cameras=f"""Cameras, each {width}x{height} RGB: over_shoulder_left_camera and over_shoulder_right_camera are
fixed above and behind the robot base on its left and right, looking at the table;
wrist_cam is mounted on the gripper and moves with it.""",
        limits=ROBOLAB_LIMITS,
    )


class _Lab2Data:
    """Articulation data as torch tensors with WXYZ quaternions, whatever the Isaac Lab major version."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        value = as_torch(getattr(self._data, name))
        return quat_isaaclab_to_wxyz(value) if name.endswith("quat_w") else value


class _Lab2Jacobians:
    def __init__(self, view: Any) -> None:
        self._view = view

    def get_jacobians(self) -> torch.Tensor:
        return as_torch(self._view.get_jacobians())


class _Lab2Robot:
    def __init__(self, robot: Any) -> None:
        self._robot = robot
        self.data = _Lab2Data(robot.data)
        self.root_physx_view = _Lab2Jacobians(robot.root_physx_view)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)


class _Lab2Env:
    """What DroidJointTargetAdapter reads of the env, in the Isaac Lab 2 form it was written for.

    On Isaac Lab 3 (isaac60, the only stack that starts on 595-branch drivers) articulation
    buffers are Warp arrays and quaternions are XYZW; the adapter calls .detach() and reads WXYZ.
    """

    def __init__(self, env: Any) -> None:
        self.num_envs = env.num_envs
        self.scene = {DroidJointTargetAdapter.asset_name: _Lab2Robot(env.scene[DroidJointTargetAdapter.asset_name])}


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return as_torch(value).detach().cpu().numpy()


class RoboLabEnv:
    """Env protocol over a reset RobolabEnv; env_id 0 only."""

    def __init__(self, env: Any, image_width: int = 224) -> None:
        if int(env.num_envs) != 1:
            raise ValueError("the live host drives exactly one RoboLab env")
        self._env = env
        self._adapter = DroidJointTargetAdapter()
        self._adapter.bind_environment(_Lab2Env(env))
        self._image_width = image_width
        env.reset()
        self._obs, _ = env.reset()
        self._tick = 0

    def observe(self) -> Observation:
        proprio = self._obs["proprio_obs"]
        return Observation(
            tick=self._tick,
            ee_pos=tuple(float(v) for v in _numpy(proprio["ee_pos"])[0]),
            ee_quat=tuple(float(v) for v in _numpy(proprio["ee_quat"])[0]),
            gripper_pos=float(_numpy(proprio["gripper_pos"]).reshape(-1)[0]),
            images=tuple(self._image(name) for name in CAMERA_NAMES),
        )

    def _image(self, name: str) -> Image:
        frame = _numpy(self._obs["image_obs"][name])[0][..., :3].astype(np.uint8)
        height = round(frame.shape[0] * self._image_width / frame.shape[1])
        small = cv2.resize(frame, (self._image_width, height), interpolation=cv2.INTER_AREA)
        return Image(self._image_width, height, np.ascontiguousarray(small).tobytes())

    def apply(self, target: SafeTarget) -> None:
        state = EffectorState(
            np.asarray(target.position, dtype=np.float64),
            np.asarray(target.quaternion_wxyz, dtype=np.float64),
            bool(target.gripper >= GRIPPER_CLOSED_THRESHOLD),
        )
        plan = AgentEEFPlan(
            actions=np.zeros((1, 8), dtype=np.float32), status="ok", tool_name="async_rlm", note="",
            feedback=None, metadata={}, commanded_state={"arm": state},
        )
        action, _ = self._adapter.action_for_plan(plan, env_id=0)
        actions = torch.as_tensor(np.asarray(action, dtype=np.float32)[None], device=self._env.device)
        self._obs, *_ = self._env.step(actions)
        self._tick += 1

    def succeeded(self) -> bool:
        return bool(self._env.all_terminated and self._env.get_env_results()[0]["success"])

    def terminated(self) -> bool:
        return bool(self._env.all_terminated)
