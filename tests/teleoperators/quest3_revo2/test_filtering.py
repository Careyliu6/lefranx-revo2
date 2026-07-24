import pytest

from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.teleoperators.quest3_revo2.filtering import ExponentialMovingAverage


def test_ema_uses_zero_initial_state_and_current_sample_coefficient() -> None:
    ema = ExponentialMovingAverage(coefficient=0.3)
    first_sample = dict.fromkeys(PUBLIC_ACTION_FIELDS, 1.0)

    first_output = ema.update(first_sample)
    second_output = ema.update(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.5))

    assert first_output == pytest.approx(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.3))
    assert second_output == pytest.approx(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.36))
    assert first_output is not second_output
