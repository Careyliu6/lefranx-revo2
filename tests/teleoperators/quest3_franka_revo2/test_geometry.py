import importlib
import math

import numpy as np
import pytest
from hand_tracking_sdk import WristPose


def _geometry():
    return importlib.import_module("lerobot.teleoperators.quest3_franka_revo2.geometry")


def test_homogeneous_validator_returns_defensive_float64_copy_and_rejects_invalid_data():
    validate = _geometry().validate_homogeneous_transform
    source = np.eye(4, dtype=np.float32)

    actual = validate(source, name="known_pose")

    assert actual.dtype == np.float64
    assert actual.shape == (4, 4)
    assert actual is not source
    source[0, 3] = 42.0
    assert actual[0, 3] == 0.0

    invalid_cases = (
        np.eye(3),
        np.eye(4, dtype=bool),
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
        np.array(
            [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        np.diag([-1.0, 1.0, 1.0, 1.0]),
        np.array(
            [
                [1.0, 0.0, 0.0, np.nan],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    for invalid in invalid_cases:
        with pytest.raises((TypeError, ValueError)):
            validate(invalid, name="invalid")


def _rotation(axis: str, angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])
    if axis == "y":
        return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _quaternion(axis: str, angle: float) -> tuple[float, float, float, float]:
    vector = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[axis]
    sine = math.sin(angle / 2.0)
    return (*(component * sine for component in vector), math.cos(angle / 2.0))


def _matrix_to_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    # Independent test helper for the positive-trace fixtures used below.
    scale = math.sqrt(float(np.trace(rotation)) + 1.0) * 2.0
    return (
        (rotation[2, 1] - rotation[1, 2]) / scale,
        (rotation[0, 2] - rotation[2, 0]) / scale,
        (rotation[1, 0] - rotation[0, 1]) / scale,
        0.25 * scale,
    )


def _transform(rotation: np.ndarray, translation: tuple[float, float, float]) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def _relative(target: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.linalg.inv(reference) @ target


def _rotation_angle(rotation: np.ndarray) -> float:
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return math.acos(float(cosine))


def test_wrist_validation_normalizes_nonzero_quaternion_and_rejects_bad_packets():
    normalize = _geometry().normalize_wrist_pose

    sample = normalize(WristPose(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 2.0))

    np.testing.assert_array_equal(sample.position, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(sample.quaternion_xyzw, np.array([0.0, 0.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="zero"):
        normalize(WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        normalize(WristPose(np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    with pytest.raises(TypeError, match="real"):
        normalize(WristPose(True, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))


def test_wrist_pose_distance_uses_euclidean_position_and_shortest_quaternion_angle():
    distance = _geometry().wrist_pose_distance
    first = WristPose(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0)
    second = WristPose(
        1.03,
        2.04,
        3.0,
        0.0,
        0.0,
        math.sin(math.radians(7.5)),
        math.cos(math.radians(7.5)),
    )

    position_m, rotation_rad = distance(first, second)

    assert position_m == pytest.approx(0.05)
    assert rotation_rad == pytest.approx(math.radians(15.0))


def test_wrist_pose_distance_is_quaternion_sign_invariant():
    distance = _geometry().wrist_pose_distance
    first = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    equivalent = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)

    assert distance(first, equivalent) == pytest.approx((0.0, 0.0))


@pytest.mark.parametrize(
    "scale",
    (
        1e-16,
        1e-200,
        np.nextafter(0.0, 1.0),
        1e200,
        np.finfo(np.float64).max,
    ),
)
def test_wrist_validation_normalizes_every_finite_nonzero_quaternion_scale(scale):
    sample = _geometry().normalize_wrist_pose(WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, scale))

    np.testing.assert_array_equal(
        sample.quaternion_xyzw,
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    np.testing.assert_array_equal(sample.rotation, np.eye(3))


def test_reference_pose_is_exact_for_nontrivial_wrist_and_robot_reference():
    mapper = _geometry().QuestRelativePoseMapper()
    wrist = WristPose(0.4, -0.2, 0.8, *_quaternion("z", math.pi / 3.0))
    robot_reference = _transform(_rotation("y", -0.4), (0.5, -0.3, 0.7))

    mapper.set_reference(wrist, robot_reference)
    result = mapper.update(wrist)

    assert result.jump_detected is False
    np.testing.assert_allclose(result.target, robot_reference, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("quest_delta", "expected_h_delta"),
    (
        ((0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)),
        ((0.0, 0.1, 0.0), (0.0, 0.1, 0.0)),
        ((0.0, 0.0, 0.1), (0.0, 0.0, 0.1)),
    ),
)
def test_quest_translation_uses_measured_signed_h_basis(quest_delta, expected_h_delta):
    map_delta = _geometry().map_quest_relative_pose
    reference = WristPose(0.3, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0)
    current = WristPose(
        reference.x + quest_delta[0],
        reference.y + quest_delta[1],
        reference.z + quest_delta[2],
        reference.qx,
        reference.qy,
        reference.qz,
        reference.qw,
    )

    translation, rotation = map_delta(reference, current)

    np.testing.assert_allclose(translation, expected_h_delta, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(rotation, np.eye(3), rtol=0.0, atol=1e-12)


def test_nonidentity_reference_uses_spatial_not_static_body_conjugation():
    map_delta = _geometry().map_quest_relative_pose
    reference_rotation = _rotation("z", math.pi / 2.0)
    spatial_delta = _rotation("x", 0.3)
    current_rotation = spatial_delta @ reference_rotation
    reference = WristPose(0.0, 0.0, 0.0, *_matrix_to_quaternion(reference_rotation))
    current = WristPose(0.1, 0.0, 0.0, *_matrix_to_quaternion(current_rotation))
    c_hq = np.diag([-1.0, 1.0, 1.0])

    translation, rotation = map_delta(reference, current)

    np.testing.assert_allclose(translation, np.array([-0.1, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(rotation, c_hq @ spatial_delta @ c_hq.T, atol=1e-12)
    wrong_body_translation = c_hq @ (reference_rotation.T @ np.array([0.1, 0.0, 0.0]))
    assert not np.allclose(translation, wrong_body_translation)


@pytest.mark.parametrize("axis", ("x", "y", "z"))
def test_spatial_quest_rotations_use_measured_signed_h_basis(axis):
    map_delta = _geometry().map_quest_relative_pose
    delta = _rotation(axis, 0.25)
    reference = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    current = WristPose(0.0, 0.0, 0.0, *_matrix_to_quaternion(delta))
    c_hq = np.diag([-1.0, 1.0, 1.0])

    _, actual = map_delta(reference, current)

    np.testing.assert_allclose(actual, c_hq @ delta @ c_hq.T, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(actual.T @ actual, np.eye(3), atol=1e-12)
    assert np.linalg.det(actual) == pytest.approx(1.0)


def test_raw_jump_detector_treats_q_and_minus_q_as_the_same_pose():
    detector = _geometry().RawWristJumpDetector()
    quaternion = _quaternion("y", 0.4)
    detector.reset(WristPose(0.0, 0.0, 0.0, *quaternion))

    result = detector.update(WristPose(0.0, 0.0, 0.0, *(-value for value in quaternion)))

    assert result.jump_detected is False
    assert np.dot(result.sample.quaternion_xyzw, quaternion) > 0.0


@pytest.mark.parametrize("kind", ("translation", "rotation"))
def test_jump_detector_allows_boundary_but_detects_a_clear_excess(kind):
    geometry = _geometry()
    at_limit = geometry.RawWristJumpDetector()
    over_limit = geometry.RawWristJumpDetector()
    reference = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    at_limit.reset(reference)
    over_limit.reset(reference)
    if kind == "translation":
        exact = WristPose(geometry.WRIST_JUMP_TRANSLATION_M, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        over = WristPose(
            geometry.WRIST_JUMP_TRANSLATION_M + 1e-6,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
    else:
        exact = WristPose(
            0.0,
            0.0,
            0.0,
            *_quaternion("z", geometry.WRIST_JUMP_ROTATION_RAD - 1e-6),
        )
        over = WristPose(
            0.0,
            0.0,
            0.0,
            *_quaternion("z", geometry.WRIST_JUMP_ROTATION_RAD + 1e-6),
        )

    assert at_limit.update(exact).jump_detected is False
    assert over_limit.update(over).jump_detected is True


@pytest.mark.parametrize("relation", ("before", "equal", "after"))
@pytest.mark.parametrize("kind", ("translation", "rotation"))
def test_jump_threshold_scalar_uses_exact_floating_point_strict_greater_than(kind, relation):
    geometry = _geometry()
    threshold = (
        geometry.WRIST_JUMP_TRANSLATION_M if kind == "translation" else geometry.WRIST_JUMP_ROTATION_RAD
    )
    values = {
        "before": np.nextafter(threshold, -np.inf),
        "equal": threshold,
        "after": np.nextafter(threshold, np.inf),
    }

    assert bool(geometry._strictly_above(values[relation], threshold)) is (relation == "after")


@pytest.mark.parametrize("relation", ("before", "equal", "after"))
@pytest.mark.parametrize("kind", ("translation", "rotation"))
def test_raw_jump_detector_uses_exact_floating_point_threshold(
    monkeypatch,
    kind,
    relation,
):
    geometry = _geometry()
    threshold = (
        geometry.WRIST_JUMP_TRANSLATION_M if kind == "translation" else geometry.WRIST_JUMP_ROTATION_RAD
    )
    steps = {
        "before": np.nextafter(threshold, -np.inf),
        "equal": threshold,
        "after": np.nextafter(threshold, np.inf),
    }
    detector = geometry.RawWristJumpDetector()
    detector.reset(WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    if kind == "translation":
        current = WristPose(steps[relation], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    else:
        monkeypatch.setattr(
            geometry,
            "_quaternion_distance",
            lambda _first, _second: steps[relation],
        )
        current = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    result = detector.update(current)

    assert result.jump_detected is (relation == "after")


def test_raw_jump_detector_uses_isolated_history_not_caller_mutable_results():
    geometry = _geometry()
    reference = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    detector = geometry.RawWristJumpDetector()

    reset_sample = detector.reset(reference)
    reset_sample.position[0] = 1.0
    reset_sample.quaternion_xyzw[:] = np.array([1.0, 0.0, 0.0, 0.0])
    reset_sample.rotation[:] = _rotation("x", math.pi)
    assert detector.update(reference).jump_detected is False

    first = detector.update(WristPose(0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    first.sample.position[0] = 1.0
    first.sample.quaternion_xyzw[:] = np.array([1.0, 0.0, 0.0, 0.0])
    first.sample.rotation[:] = _rotation("x", math.pi)
    repeated = detector.update(WristPose(0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    assert repeated.jump_detected is False


def test_relative_filter_does_not_project_translation_or_rotation_to_an_envelope():
    geometry = _geometry()
    pose_filter = geometry.RelativePoseFilter()
    translation = np.zeros(3)
    rotation = np.eye(3)
    for _ in range(20):
        translation, rotation = pose_filter.update(
            np.array([0.5, 0.0, 0.0]),
            _rotation("z", 2.0 * math.pi / 3.0),
        )

    assert np.linalg.norm(translation) > 0.4
    assert _rotation_angle(rotation) > math.pi / 2.0


def test_relative_filter_starts_at_identity_and_applies_locked_alpha_with_shortest_slerp():
    pose_filter = _geometry().RelativePoseFilter()
    pose_filter.reset()

    initial_translation, initial_rotation = pose_filter.current
    np.testing.assert_array_equal(initial_translation, np.zeros(3))
    np.testing.assert_array_equal(initial_rotation, np.eye(3))

    translation, rotation = pose_filter.update(
        np.array([0.1, 0.0, 0.0]),
        _rotation("z", 0.2),
    )

    np.testing.assert_allclose(translation, np.array([0.03, 0.0, 0.0]), atol=1e-12)
    assert _rotation_angle(rotation) == pytest.approx(0.06)


def test_mapper_detects_raw_jump_before_envelope_or_filter_and_emits_no_target():
    mapper = _geometry().QuestRelativePoseMapper()
    reference = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    mapper.set_reference(reference, np.eye(4))

    result = mapper.update(WristPose(0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))

    assert result.jump_detected is True
    assert result.target is None


def test_mapper_filters_bounded_relative_pose_before_composing_robot_reference():
    mapper = _geometry().QuestRelativePoseMapper()
    robot_reference = _transform(_rotation("y", 0.4), (0.4, 0.2, 0.6))
    reference = WristPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    mapper.set_reference(reference, robot_reference)

    result = mapper.update(WristPose(0.1, 0.0, 0.0, *_quaternion("z", 0.2)))
    relative = _relative(result.target, robot_reference)

    np.testing.assert_allclose(relative[:3, 3], np.array([-0.03, 0.0, 0.0]), atol=1e-12)
    expected_mapped_rotation = _geometry().C_HQ @ _rotation("z", 0.06) @ _geometry().C_HQ.T
    np.testing.assert_allclose(relative[:3, :3], expected_mapped_rotation, atol=1e-12)
