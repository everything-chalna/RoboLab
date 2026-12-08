# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Watchdog over per-tick outcomes."""

from __future__ import annotations

from enum import Enum


class TickOutcome(Enum):
    APPLIED = "applied"
    HOLDING = "holding"
    REJECTED = "rejected"
    FAULT = "fault"


BAD_OUTCOMES = frozenset({TickOutcome.REJECTED, TickOutcome.FAULT})


class Watchdog:
    """Trips after ``trip_after`` consecutive rejected or faulted ticks, then rearms."""

    def __init__(self, trip_after: int = 5) -> None:
        if trip_after < 1:
            raise ValueError("trip_after must be positive")
        self.trip_after = trip_after
        self._streak = 0

    def observe(self, outcome: TickOutcome) -> bool:
        self._streak = self._streak + 1 if outcome in BAD_OUTCOMES else 0
        if self._streak < self.trip_after:
            return False
        self._streak = 0
        return True
