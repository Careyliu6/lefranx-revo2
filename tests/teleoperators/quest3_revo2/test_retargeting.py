import math
from dataclasses import replace

import pytest
from hand_tracking_sdk import JointName, WristPose

from lerobot.robots.revo2_urdf.model import ACTIVE_JOINTS, PUBLIC_ACTION_FIELDS, PUBLIC_TO_URDF_JOINT
from lerobot.teleoperators.quest3_revo2.retargeting import (
    RetargetingGeometryError,
    calibration_quantities,
    retarget,
)

from .conftest import bend_finger, make_open_frame, move_thumb_inward, transform_frame, with_points


def test_open_hand_retargets_to_zero_in_public_schema_order() -> None:
    frame = make_open_frame()
    zero = calibration_quantities(frame)

    action = retarget(frame, zero)

    assert tuple(action) == PUBLIC_ACTION_FIELDS
    assert action == pytest.approx(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0), abs=1e-9)


@pytest.mark.parametrize(
    ("finger", "field", "input_span_rad"),
    (
        ("thumb", "right_thumb_proximal_joint.pos", math.radians(90.0)),
        ("index", "right_index_proximal_joint.pos", math.radians(110.0)),
        ("middle", "right_middle_proximal_joint.pos", math.radians(110.0)),
        ("ring", "right_ring_proximal_joint.pos", math.radians(110.0)),
        ("little", "right_pinky_proximal_joint.pos", math.radians(110.0)),
    ),
)
def test_each_selected_flexion_channel_is_independent(
    finger: str,
    field: str,
    input_span_rad: float,
) -> None:
    open_frame = make_open_frame()
    zero = calibration_quantities(open_frame)

    action = retarget(bend_finger(open_frame, finger, 0.6), zero)

    upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits[1]
    expected = 0.6 * upper * 0.9 / input_span_rad
    assert action[field] == pytest.approx(expected)
    assert action == pytest.approx(
        {candidate: expected if candidate == field else 0.0 for candidate in PUBLIC_ACTION_FIELDS},
        abs=1e-7,
    )


def test_sixty_degree_thumb_inward_motion_maps_to_guarded_metacarpal_range() -> None:
    open_frame = make_open_frame()
    zero = calibration_quantities(open_frame)

    action = retarget(
        move_thumb_inward(open_frame, math.radians(60.0)),
        zero,
        thumb_flexion_input_span_rad=math.radians(90.0),
        finger_flexion_input_span_rad=math.radians(110.0),
        thumb_input_span_rad=math.radians(60.0),
        output_range_scale=0.9,
    )

    assert action["right_thumb_metacarpal_joint.pos"] == pytest.approx(1.57 * 0.9)


@pytest.mark.parametrize(
    ("finger", "field", "input_span_rad"),
    (
        ("thumb", "right_thumb_proximal_joint.pos", math.radians(90.0)),
        ("index", "right_index_proximal_joint.pos", math.radians(110.0)),
        ("middle", "right_middle_proximal_joint.pos", math.radians(110.0)),
        ("ring", "right_ring_proximal_joint.pos", math.radians(110.0)),
        ("little", "right_pinky_proximal_joint.pos", math.radians(110.0)),
    ),
)
def test_full_human_flexion_maps_to_ninety_percent_robot_range(
    finger: str,
    field: str,
    input_span_rad: float,
) -> None:
    open_frame = make_open_frame()

    action = retarget(
        bend_finger(open_frame, finger, input_span_rad),
        calibration_quantities(open_frame),
        thumb_flexion_input_span_rad=math.radians(90.0),
        finger_flexion_input_span_rad=math.radians(110.0),
        thumb_input_span_rad=math.radians(60.0),
        output_range_scale=0.9,
    )

    upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits[1]
    assert action[field] == pytest.approx(upper * 0.9)


def test_retargeting_ignores_wrist_pose_translation_and_orientation() -> None:
    open_frame = make_open_frame()
    posed_frame = bend_finger(open_frame, "middle", 0.4)
    changed_wrist = replace(
        posed_frame,
        wrist=WristPose(-100.0, 200.0, 300.0, -0.5, 0.5, -0.5, 0.5),
    )

    expected = retarget(posed_frame, calibration_quantities(open_frame))

    assert retarget(changed_wrist, calibration_quantities(open_frame)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "transform",
    (
        lambda point: (point[0] + 11.0, point[1] - 7.0, point[2] + 3.5),
        lambda point: (-point[1] + 1.0, point[0] + 2.0, point[2] - 4.0),
        lambda point: (-point[0], point[1], point[2]),
    ),
)
def test_retargeting_is_invariant_to_translation_rotation_and_reflection(transform) -> None:
    open_frame = make_open_frame()
    posed_frame = move_thumb_inward(bend_finger(open_frame, "index", 0.5), math.radians(20.0))
    expected = retarget(posed_frame, calibration_quantities(open_frame))

    transformed_open = transform_frame(open_frame, transform)
    transformed_pose = transform_frame(posed_frame, transform)

    assert retarget(transformed_pose, calibration_quantities(transformed_open)) == pytest.approx(expected)


def test_retargeting_clips_each_channel_to_guarded_urdf_limits() -> None:
    open_frame = make_open_frame()
    posed = move_thumb_inward(open_frame, math.radians(60.0))
    for finger in ("thumb", "index", "middle", "ring", "little"):
        posed = bend_finger(posed, finger, 2.0)

    action = retarget(posed, calibration_quantities(open_frame))

    assert action == pytest.approx(
        {
            field: ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits[1] * 0.9
            for field in PUBLIC_ACTION_FIELDS
        }
    )


def test_outward_or_more_open_changes_clip_to_zero() -> None:
    open_frame = bend_finger(make_open_frame(), "index", 0.5)
    zero = calibration_quantities(open_frame)
    current = move_thumb_inward(make_open_frame(), math.radians(-10.0))

    action = retarget(current, zero)

    assert action["right_index_proximal_joint.pos"] == 0.0
    assert action["right_thumb_metacarpal_joint.pos"] == 0.0


@pytest.mark.parametrize(
    "malformed",
    (
        lambda frame: with_points(frame, {JointName.INDEX_TIP: (math.nan, 0.0, 0.0)}),
        lambda frame: with_points(frame, {JointName.INDEX_TIP: (math.inf, 0.0, 0.0)}),
        lambda frame: with_points(
            frame, {JointName.RING_TIP: frame.get_joint(JointName.THUMB_TIP)}
        ),
        lambda frame: with_points(
            frame, {JointName.INDEX_INTERMEDIATE: frame.get_joint(JointName.INDEX_PROXIMAL)}
        ),
        lambda frame: with_points(
            frame,
            {
                JointName.INDEX_PROXIMAL: (0.0, 1.0, 0.0),
                JointName.MIDDLE_PROXIMAL: (0.0, 2.0, 0.0),
                JointName.LITTLE_PROXIMAL: (0.0, 3.0, 0.0),
            },
        ),
        lambda frame: with_points(
            frame,
            {
                JointName.THUMB_PROXIMAL: (-0.25, 0.25, 0.5),
                JointName.THUMB_DISTAL: (-0.25, 0.25, 0.8),
                JointName.THUMB_TIP: (-0.25, 0.25, 1.1),
            },
        ),
        lambda frame: with_points(
            frame,
            {
                JointName.INDEX_PROXIMAL: (0.0, 0.0, 1.0),
                JointName.LITTLE_PROXIMAL: (1.0, 0.0, 1.0),
            },
        ),
    ),
    ids=(
        "nan",
        "infinity",
        "repeated-point",
        "zero-bone",
        "collinear-palm",
        "zero-thumb-projection",
        "zero-index-projection",
    ),
)
def test_illegal_geometry_is_rejected(malformed) -> None:
    with pytest.raises(RetargetingGeometryError):
        calibration_quantities(malformed(make_open_frame()))


@pytest.mark.parametrize(
    ("start", "end"),
    (
        (JointName.WRIST, JointName.THUMB_METACARPAL),
        (JointName.THUMB_METACARPAL, JointName.THUMB_PROXIMAL),
        (JointName.THUMB_PROXIMAL, JointName.THUMB_DISTAL),
        (JointName.THUMB_DISTAL, JointName.THUMB_TIP),
        (JointName.WRIST, JointName.INDEX_PROXIMAL),
        (JointName.INDEX_PROXIMAL, JointName.INDEX_INTERMEDIATE),
        (JointName.INDEX_INTERMEDIATE, JointName.INDEX_DISTAL),
        (JointName.INDEX_DISTAL, JointName.INDEX_TIP),
        (JointName.WRIST, JointName.MIDDLE_PROXIMAL),
        (JointName.MIDDLE_PROXIMAL, JointName.MIDDLE_INTERMEDIATE),
        (JointName.MIDDLE_INTERMEDIATE, JointName.MIDDLE_DISTAL),
        (JointName.MIDDLE_DISTAL, JointName.MIDDLE_TIP),
        (JointName.WRIST, JointName.RING_PROXIMAL),
        (JointName.RING_PROXIMAL, JointName.RING_INTERMEDIATE),
        (JointName.RING_INTERMEDIATE, JointName.RING_DISTAL),
        (JointName.RING_DISTAL, JointName.RING_TIP),
        (JointName.WRIST, JointName.LITTLE_PROXIMAL),
        (JointName.LITTLE_PROXIMAL, JointName.LITTLE_INTERMEDIATE),
        (JointName.LITTLE_INTERMEDIATE, JointName.LITTLE_DISTAL),
        (JointName.LITTLE_DISTAL, JointName.LITTLE_TIP),
    ),
)
def test_every_bone_consumed_by_sdk_curl_is_prevalidated(start: JointName, end: JointName) -> None:
    frame = make_open_frame()

    with pytest.raises(RetargetingGeometryError):
        calibration_quantities(with_points(frame, {end: frame.get_joint(start)}))
