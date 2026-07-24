"""Filtering for Quest 3 to Revo 2 joint actions."""

from collections.abc import Mapping

from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS


class ExponentialMovingAverage:
    """Apply one EMA update per new landmark sample."""

    def __init__(self, coefficient: float) -> None:
        self.coefficient = coefficient
        self._previous = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0)

    def update(self, current: Mapping[str, float]) -> dict[str, float]:
        """Filter the six current joint values and retain an independent state."""
        filtered = {
            field: self.coefficient * current[field]
            + (1.0 - self.coefficient) * self._previous[field]
            for field in PUBLIC_ACTION_FIELDS
        }
        self._previous = filtered
        return filtered.copy()
