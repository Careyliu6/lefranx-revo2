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


def test_ema_seed_copies_measured_state_for_the_next_update() -> None:
    ema = ExponentialMovingAverage(coefficient=0.25)
    measured = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.4)

    ema.seed(measured)
    measured["right_index_proximal_joint.pos"] = 9.0

    assert ema.update(dict.fromkeys(PUBLIC_ACTION_FIELDS, 1.2)) == pytest.approx(
        dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.6)
    )


@pytest.mark.parametrize(
    ("previous", "error_type", "message"),
    (
        (
            dict.fromkeys(PUBLIC_ACTION_FIELDS[:-1], 0.0),
            ValueError,
            "exactly",
        ),
        (
            dict.fromkeys((*PUBLIC_ACTION_FIELDS, "unexpected"), 0.0),
            ValueError,
            "exactly",
        ),
        (
            {
                **dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0),
                "right_thumb_proximal_joint.pos": True,
            },
            TypeError,
            "real",
        ),
        (
            {
                **dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0),
                "right_thumb_proximal_joint.pos": "0.0",
            },
            TypeError,
            "real",
        ),
        (
            {
                **dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0),
                "right_thumb_proximal_joint.pos": float("nan"),
            },
            ValueError,
            "finite",
        ),
        (
            {
                **dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0),
                "right_thumb_proximal_joint.pos": float("inf"),
            },
            ValueError,
            "finite",
        ),
    ),
    ids=("missing", "extra", "bool", "non-real", "nan", "infinity"),
)
def test_ema_seed_rejects_invalid_measured_state(previous, error_type, message) -> None:
    ema = ExponentialMovingAverage(coefficient=0.3)

    with pytest.raises(error_type, match=message):
        ema.seed(previous)
