# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import math

import pytest

from policies.async_rlm.contract import CAMERA_NAMES, PROPRIO_KEYS, Observation, SafeTarget
from policies.async_rlm.env import DOWN_QUAT, FakeEnv, FakeEnvConfig
from policies.async_rlm.observations import AgentView, ObservationBuffer

PRIVILEGED_WORDS = ("object", "joint", "depth", "predicate", "success", "attached", "contact", "gt")


def recorded(ticks=5, config=FakeEnvConfig()):
    env = FakeEnv(config)
    buffer = ObservationBuffer(capacity=3)
    for _ in range(ticks):
        buffer.append(env.observe())
        env.apply(SafeTarget((0.45, -0.05, 0.25), DOWN_QUAT, 0.0))
    return buffer


def test_ring_buffer_keeps_latest_in_order():
    buffer = recorded(ticks=5)
    assert len(buffer) == 3
    assert [o.tick for o in buffer.window(10)] == [2, 3, 4]
    assert [o.tick for o in buffer.window(2)] == [3, 4]
    assert buffer.latest.tick == 4


def test_out_of_order_append_is_refused():
    buffer = recorded(ticks=2)
    with pytest.raises(ValueError):
        buffer.append(buffer.window(2)[0])


def test_observation_fields_match_agent_eef_contract():
    fields = {f.name for f in dataclasses.fields(Observation)}
    assert fields == {"tick", "images", *PROPRIO_KEYS}


def test_contract_keys_match_robolab_droid_spec():
    eef_specs = pytest.importorskip("policies.ai_native.direct_api.eef_specs")
    run_config = pytest.importorskip("policies.ai_native.agentic.run_config")
    effector = eef_specs.DROID_SPEC.effectors[0]
    assert PROPRIO_KEYS == (effector.position_key, effector.quaternion_key, effector.gripper_key)
    assert CAMERA_NAMES == run_config.DEFAULT_CAMERAS["droid"]


def test_view_exposes_no_privileged_names():
    view = AgentView.capture("lift the cube", recorded(), 3, (), None)
    names = set(view.variables()) | {f.name for f in dataclasses.fields(view)}
    leaked = [n for n in names if any(word in n.lower() for word in PRIVILEGED_WORDS)]
    assert leaked == []


def _floats(value):
    if isinstance(value, float):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _floats(item)
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _floats(getattr(value, field.name))


def test_view_carries_no_object_coordinates():
    config = FakeEnvConfig(object_xy=(0.6173, 0.1789))
    view = AgentView.capture("lift the cube", recorded(config=config), 3, (), None)
    values = list(_floats(list(view.variables().values())))
    assert values
    assert not any(math.isclose(v, c, abs_tol=1e-9) for v in values for c in config.object_xy)


def test_view_is_read_only():
    view = AgentView.capture("lift the cube", recorded(), 3, (), None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.goal = "other"
    with pytest.raises(TypeError):
        view.variables()["obs"] = None
