"""Landmark-only retargeting from a Quest 3 right hand to Revo 2 joints."""

import math
from collections.abc import Sequence

from hand_tracking_sdk import HandFrame, JointName, finger_curl_angles

from lerobot.robots.revo2_urdf.model import (
    ACTIVE_JOINTS,
    PUBLIC_ACTION_FIELDS,
    PUBLIC_TO_URDF_JOINT,
)

_EPSILON = 1e-12

_FINGER_CHAINS = (
    (
        JointName.WRIST,
        JointName.THUMB_METACARPAL,
        JointName.THUMB_PROXIMAL,
        JointName.THUMB_DISTAL,
        JointName.THUMB_TIP,
    ),
    (
        JointName.WRIST,
        JointName.INDEX_PROXIMAL,
        JointName.INDEX_INTERMEDIATE,
        JointName.INDEX_DISTAL,
        JointName.INDEX_TIP,
    ),
    (
        JointName.WRIST,
        JointName.MIDDLE_PROXIMAL,
        JointName.MIDDLE_INTERMEDIATE,
        JointName.MIDDLE_DISTAL,
        JointName.MIDDLE_TIP,
    ),
    (
        JointName.WRIST,
        JointName.RING_PROXIMAL,
        JointName.RING_INTERMEDIATE,
        JointName.RING_DISTAL,
        JointName.RING_TIP,
    ),
    (
        JointName.WRIST,
        JointName.LITTLE_PROXIMAL,
        JointName.LITTLE_INTERMEDIATE,
        JointName.LITTLE_DISTAL,
        JointName.LITTLE_TIP,
    ),
)


class RetargetingGeometryError(ValueError):
    """Raised when landmarks cannot define the required hand geometry."""


def _subtract(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(first, second, strict=True))


def _dot(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    return sum(a * b for a, b in zip(first, second, strict=True))


def _cross(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _norm(vector: tuple[float, float, float]) -> float:
    return math.sqrt(_dot(vector, vector))


def _normalize(
    vector: tuple[float, float, float],
    description: str,
) -> tuple[float, float, float]:
    length = _norm(vector)
    if length <= _EPSILON:
        raise RetargetingGeometryError(f"{description} has zero length")
    return tuple(value / length for value in vector)


def _project_to_plane(
    vector: tuple[float, float, float],
    normal: tuple[float, float, float],
    description: str,
) -> tuple[float, float, float]:
    projected = tuple(
        value - _dot(vector, normal) * normal_component
        for value, normal_component in zip(vector, normal, strict=True)
    )
    if _norm(projected) <= _EPSILON:
        raise RetargetingGeometryError(f"{description} has zero projection in the palm plane")
    return projected


def validate_landmarks(frame: HandFrame) -> None:
    """Reject malformed landmarks before any curl or palm geometry consumer."""
    points = frame.landmarks.points
    if len(points) != len(JointName):
        raise RetargetingGeometryError(f"Expected {len(JointName)} hand landmarks")

    normalized_points: list[tuple[float, float, float]] = []
    for point in points:
        if len(point) != 3 or not all(math.isfinite(value) for value in point):
            raise RetargetingGeometryError("Every landmark coordinate must be finite")
        normalized_points.append(point)

    if len(set(normalized_points)) != len(normalized_points):
        raise RetargetingGeometryError("Repeated landmark point")

    for chain in _FINGER_CHAINS:
        for start, end in zip(chain[:-1], chain[1:], strict=True):
            if _norm(_subtract(frame.get_joint(end), frame.get_joint(start))) <= _EPSILON:
                raise RetargetingGeometryError(f"Zero-length bone: {start.value} to {end.value}")


def _thumb_palm_angle(frame: HandFrame) -> float:
    wrist = frame.get_joint(JointName.WRIST)
    index = frame.get_joint(JointName.INDEX_PROXIMAL)
    middle = frame.get_joint(JointName.MIDDLE_PROXIMAL)
    little = frame.get_joint(JointName.LITTLE_PROXIMAL)

    lateral = _normalize(_subtract(little, index), "Index-to-little palm axis")
    middle_from_wrist = _subtract(middle, wrist)
    longitudinal_remainder = tuple(
        value - _dot(middle_from_wrist, lateral) * lateral_component
        for value, lateral_component in zip(middle_from_wrist, lateral, strict=True)
    )
    longitudinal = _normalize(longitudinal_remainder, "Palm longitudinal axis")
    normal = _normalize(_cross(lateral, longitudinal), "Palm normal")

    thumb_direction = _subtract(
        frame.get_joint(JointName.THUMB_PROXIMAL),
        frame.get_joint(JointName.THUMB_METACARPAL),
    )
    index_direction = _subtract(index, wrist)
    thumb_projected = _project_to_plane(thumb_direction, normal, "Thumb proximal bone")
    index_projected = _project_to_plane(index_direction, normal, "Index reference")

    return math.atan2(
        _dot(normal, _cross(thumb_projected, index_projected)),
        _dot(thumb_projected, index_projected),
    )


def calibration_quantities(frame: HandFrame) -> tuple[float, ...]:
    """Return five selected curls plus landmark-relative thumb palm angle."""
    validate_landmarks(frame)
    curls = finger_curl_angles(frame)
    quantities = (
        curls["thumb"][1],
        _thumb_palm_angle(frame),
        curls["index"][1],
        curls["middle"][1],
        curls["ring"][1],
        curls["little"][1],
    )
    if not all(math.isfinite(value) for value in quantities):
        raise RetargetingGeometryError("Retargeting quantities must be finite")
    return quantities


def retarget(
    frame: HandFrame,
    zero: Sequence[float],
    *,
    thumb_flexion_input_span_rad: float = math.radians(45.0),
    thumb_input_span_rad: float = math.radians(30.0),
    finger_flexion_input_span_rad: float = math.radians(110.0),
    output_range_scale: float = 1.0,
) -> dict[str, float]:
    """Map calibrated human-hand motion into a configured fraction of Revo 2 travel."""
    if len(zero) != len(PUBLIC_ACTION_FIELDS) or not all(math.isfinite(value) for value in zero):
        raise ValueError("Calibration zero must contain six finite values")
    input_spans = (
        thumb_flexion_input_span_rad,
        thumb_input_span_rad,
        finger_flexion_input_span_rad,
        finger_flexion_input_span_rad,
        finger_flexion_input_span_rad,
        finger_flexion_input_span_rad,
    )
    if not all(math.isfinite(span) and span > 0.0 for span in input_spans):
        raise ValueError("Retargeting input spans must be finite and positive")
    if not math.isfinite(output_range_scale) or not 0.0 < output_range_scale <= 1.0:
        raise ValueError("output_range_scale must be finite and in (0, 1]")

    current = calibration_quantities(frame)
    deltas = [value - offset for value, offset in zip(current, zero, strict=True)]
    deltas[1] = math.atan2(math.sin(deltas[1]), math.cos(deltas[1]))

    action: dict[str, float] = {}
    for field, delta, input_span in zip(PUBLIC_ACTION_FIELDS, deltas, input_spans, strict=True):
        lower, upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits
        guarded_upper = lower + (upper - lower) * output_range_scale
        value = lower + delta * (guarded_upper - lower) / input_span
        action[field] = min(max(value, lower), guarded_upper)
    return action
