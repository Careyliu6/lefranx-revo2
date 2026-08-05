"""Filtering for Quest 3 to Revo 2 joint actions."""

import math
from collections.abc import Mapping
from numbers import Real

from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS


class ExponentialMovingAverage:
    """Apply one EMA update per new landmark sample."""

    def __init__(self, coefficient: float) -> None:
        self.coefficient = coefficient
        self._previous = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0)

    def seed(self, previous: Mapping[str, float]) -> None:
        """Replace filter history with one exact, validated measured state."""
        if set(previous) != set(PUBLIC_ACTION_FIELDS):
            raise ValueError("EMA seed must contain exactly the six public action fields")

        seeded: dict[str, float] = {}
        for field in PUBLIC_ACTION_FIELDS:
            value = previous[field]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("Every EMA seed value must be a real number, not bool")
            if not math.isfinite(value):
                raise ValueError("Every EMA seed value must be finite")
            seeded[field] = float(value)
        self._previous = seeded

    def update(self, current: Mapping[str, float]) -> dict[str, float]:
        """Filter the six current joint values and retain an independent state."""
        filtered = {
            field: self.coefficient * current[field] + (1.0 - self.coefficient) * self._previous[field]
            for field in PUBLIC_ACTION_FIELDS
        }
        self._previous = filtered
        return filtered.copy()
