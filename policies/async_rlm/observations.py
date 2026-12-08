# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observation ring buffer and the read-only view the agent side reads."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from policies.async_rlm.contract import Observation
from policies.async_rlm.registry import SwapRecord


class ObservationBuffer:
    """Fixed-capacity ring buffer; append and latest are O(1), a window of k is O(k)."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._items: deque[Observation] = deque(maxlen=capacity)

    def append(self, observation: Observation) -> None:
        if self._items and observation.tick <= self._items[-1].tick:
            raise ValueError("observations must arrive in increasing tick order")
        self._items.append(observation)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def latest(self) -> Observation:
        return self._items[-1]

    def window(self, count: int) -> tuple[Observation, ...]:
        start = max(0, len(self._items) - count)
        return tuple(self._items[index] for index in range(start, len(self._items)))


@dataclass(frozen=True)
class AgentView:
    """Snapshot handed to an agent call, exposed as REPL-style variables.

    Holds only the goal text, recorded observations, and the swap log. The
    snapshot is immutable, so an agent cannot write back into host state.
    """

    goal: str
    history: tuple[Observation, ...]
    swap_log: tuple[SwapRecord, ...]
    current_version: int | None

    @classmethod
    def capture(
        cls, goal: str, buffer: ObservationBuffer, history_length: int, swap_log, current_version
    ) -> AgentView:
        return cls(goal, buffer.window(history_length), tuple(swap_log), current_version)

    @property
    def obs(self) -> Observation:
        return self.history[-1]

    def variables(self) -> Mapping[str, object]:
        latest = self.obs
        return MappingProxyType(
            {
                "goal": self.goal,
                "obs": latest,
                "history": self.history,
                "ee_pos": latest.ee_pos,
                "ee_quat": latest.ee_quat,
                "gripper_pos": latest.gripper_pos,
                "images": latest.images,
                "swap_log": self.swap_log,
                "current_version": self.current_version,
            }
        )
