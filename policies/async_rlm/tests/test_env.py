# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io

import pytest

from policies.async_rlm.contract import SafeTarget
from policies.async_rlm.env import (
    CAMERAS,
    CUBE_RGB,
    DOWN_QUAT,
    EEF_RGB,
    FakeEnv,
    FakeEnvConfig,
    Nudge,
    RoboLabAdapter,
    Slip,
)
from policies.async_rlm.png import encode_png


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


def _rgb_at(image, row, col):
    offset = (row * image.width + col) * 3
    return tuple(image.pixels[offset:offset + 3])


def test_cameras_render_cube_where_calibration_says():
    env = FakeEnv()
    observation = env.observe()
    x, y = env.config.object_xy
    cube = (x, y, env.config.object_half_height)
    for camera, image in zip(CAMERAS, observation.images):
        row, col = camera.pixel(cube, observation.ee_pos)
        if 0 <= row < camera.size and 0 <= col < camera.size:
            assert _rgb_at(image, row, col) == CUBE_RGB, camera.name
    wrist = CAMERAS[2]
    assert _rgb_at(observation.images[2], wrist.size // 2, wrist.size // 2) == EEF_RGB


def test_nudge_moves_cube_once_during_descent():
    config = FakeEnvConfig(nudge=Nudge(trigger_z=0.09, dx=0.05, dy=0.0))
    env = FakeEnv(config)
    x, y = config.object_xy
    drive(env, (x, y, 0.12), 0.0, 40)
    drive(env, (x, y, 0.02), 0.0, 15)
    drive(env, (x, y, 0.02), 1.0, 25)
    assert env.observe().gripper_pos == 1.0
    overhead = env.observe().images[0]
    row, col = CAMERAS[0].pixel((x + 0.05, y, 0.02), env.observe().ee_pos)
    assert _rgb_at(overhead, row, col) == CUBE_RGB


def test_png_round_trips_through_pillow():
    pil = pytest.importorskip("PIL.Image")
    image = FakeEnv().observe().images[0]
    decoded = pil.open(io.BytesIO(encode_png(image)))
    assert decoded.size == (image.width, image.height)
    assert decoded.convert("RGB").tobytes() == image.pixels


def test_slip_drops_cube_once_and_leaves_gripper_empty():
    config = FakeEnvConfig(slip=Slip(trigger_z=0.08, dx=-0.05, dy=0.0))
    env = FakeEnv(config)
    x, y = config.object_xy
    drive(env, (x, y, 0.12), 0.0, 40)
    drive(env, (x, y, 0.02), 0.0, 15)
    drive(env, (x, y, 0.02), 1.0, 4)
    drive(env, (x, y, 0.2), 1.0, 25)
    assert env.observe().gripper_pos == 1.0 and not env.succeeded()
    drive(env, (x, y, 0.2), 0.0, 5)
    drive(env, (x - 0.05, y, 0.02), 0.0, 25)
    drive(env, (x - 0.05, y, 0.02), 1.0, 4)
    drive(env, (x - 0.05, y, 0.2), 1.0, 25)
    assert env.succeeded()
