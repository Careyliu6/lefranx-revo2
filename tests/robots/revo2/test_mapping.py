import math

import pytest

from lerobot.robots.revo2.revo2 import (
    PUBLIC_ACTION_FIELDS,
    radians_action_to_sdk_positions,
    sdk_positions_to_radians,
)

UPPER_LIMITS = (1.03, 1.57, 1.41, 1.41, 1.41, 1.41)


def test_radians_action_maps_to_sdk_thumb_thumbaux_and_finger_order() -> None:
    action = {
        field: upper * fraction
        for field, upper, fraction in zip(
            PUBLIC_ACTION_FIELDS,
            UPPER_LIMITS,
            (0.0, 0.25, 0.5, 0.75, 1.0, 0.001),
            strict=True,
        )
    }

    assert radians_action_to_sdk_positions(action) == [0, 250, 500, 750, 1000, 1]


def test_radians_action_clips_to_urdf_limits_before_quantizing() -> None:
    action = dict(
        zip(
            PUBLIC_ACTION_FIELDS,
            (-1.0, 10.0, 0.0, 0.0, 0.0, 0.0),
            strict=True,
        )
    )

    assert radians_action_to_sdk_positions(action) == [0, 1000, 0, 0, 0, 0]


def test_radians_action_rounds_exact_half_sdk_step_up() -> None:
    action = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0)
    action["right_index_proximal_joint.pos"] = 1.41 / 2000

    assert radians_action_to_sdk_positions(action)[2] == 1


@pytest.mark.parametrize("invalid", (math.nan, math.inf, -math.inf, "bad"))
def test_radians_action_rejects_non_finite_or_non_numeric_values(invalid: object) -> None:
    action = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0)
    action["right_ring_proximal_joint.pos"] = invalid

    with pytest.raises(ValueError, match="right_ring_proximal_joint.pos"):
        radians_action_to_sdk_positions(action)


def test_radians_action_requires_exact_public_schema() -> None:
    action = dict.fromkeys(PUBLIC_ACTION_FIELDS[:-1], 0.0)

    with pytest.raises(ValueError, match="exactly match"):
        radians_action_to_sdk_positions(action)


def test_sdk_positions_map_back_to_same_radian_schema() -> None:
    observation = sdk_positions_to_radians([0, 250, 500, 750, 1000, 1])

    assert tuple(observation) == PUBLIC_ACTION_FIELDS
    assert observation == pytest.approx(
        {
            field: upper * position / 1000
            for field, upper, position in zip(
                PUBLIC_ACTION_FIELDS,
                UPPER_LIMITS,
                (0, 250, 500, 750, 1000, 1),
                strict=True,
            )
        }
    )


@pytest.mark.parametrize(
    "positions",
    (
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, -1],
        [0, 0, 0, 0, 0, 1001],
        [0, 0, 0, 0, 0, 1.5],
    ),
)
def test_sdk_positions_reject_malformed_status_data(positions: list[object]) -> None:
    with pytest.raises(ValueError, match="SDK positions"):
        sdk_positions_to_radians(positions)
