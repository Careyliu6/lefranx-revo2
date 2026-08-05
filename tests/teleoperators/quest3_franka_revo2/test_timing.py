import importlib

import pytest


def _timing():
    return importlib.import_module("lerobot.teleoperators.quest3_franka_revo2.timing")


@pytest.mark.parametrize(
    ("age_ns", "expected"),
    ((249_999_999, "FRESH"), (250_000_000, "STALE")),
)
def test_freshness_has_exact_250ms_boundary(age_ns, expected):
    timing = _timing()
    now_ns = 1_000_000_000

    actual = timing.freshness(now_ns=now_ns, recv_ts_ns=now_ns - age_ns)

    assert actual.name == expected


def test_freshness_rejects_negative_age_as_terminal_invariant_failure():
    timing = _timing()

    with pytest.raises(timing.TimestampInvariantError, match="future|negative"):
        timing.freshness(now_ns=100, recv_ts_ns=101)
