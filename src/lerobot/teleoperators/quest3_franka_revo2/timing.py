"""Receive-time freshness checks for the composite Quest stream."""

from enum import Enum
from numbers import Integral
from typing import Any

import numpy as np

STALE_NS = 250_000_000


class TimestampInvariantError(RuntimeError):
    """Raised when monotonic receive timestamps violate their ordering."""


class Freshness(Enum):
    FRESH = "fresh"
    STALE = "stale"


def _timestamp(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer nanosecond timestamp")
    result = int(value)
    if result < 0:
        raise TimestampInvariantError(f"{name} must be nonnegative")
    return result


def freshness(*, now_ns: int, recv_ts_ns: int) -> Freshness:
    """Classify one receive timestamp in the PC monotonic clock domain."""
    now = _timestamp(now_ns, name="now_ns")
    received = _timestamp(recv_ts_ns, name="recv_ts_ns")
    age = now - received
    if age < 0:
        raise TimestampInvariantError("receive timestamp is in the future; age is negative")
    return Freshness.FRESH if age < STALE_NS else Freshness.STALE
