"""Strict transforms and relative Quest wrist geometry."""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np

from lerobot.robots.franka_fer.franka_fer import TRANSFORM_TOLERANCE

TRANSFORM_ATOL = TRANSFORM_TOLERANCE
TRANSFORM_RTOL = 0.0
C_HQ = np.diag([-1.0, 1.0, 1.0])
TRANSLATION_SCALE = 1.0
ROTATION_SCALE = 1.0
WRIST_JUMP_TRANSLATION_M = 0.15
WRIST_JUMP_ROTATION_RAD = math.pi / 4.0
POSE_FILTER_ALPHA = 0.3


class TransformValidationError(ValueError):
    """Raised when data cannot represent a rigid homogeneous transform."""


@dataclass(frozen=True)
class WristSample:
    """One validated Quest wrist sample in Unity world coordinates."""

    position: np.ndarray
    quaternion_xyzw: np.ndarray
    rotation: np.ndarray


def _copy_wrist_sample(sample: WristSample, *, readonly: bool = False) -> WristSample:
    position = np.array(sample.position, dtype=np.float64, copy=True)
    quaternion = np.array(sample.quaternion_xyzw, dtype=np.float64, copy=True)
    rotation = np.array(sample.rotation, dtype=np.float64, copy=True)
    if readonly:
        position.setflags(write=False)
        quaternion.setflags(write=False)
        rotation.setflags(write=False)
    return WristSample(
        position=position,
        quaternion_xyzw=quaternion,
        rotation=rotation,
    )


@dataclass(frozen=True)
class WristJumpResult:
    """A sign-continuous raw wrist sample and its adjacent-sample jump result."""

    sample: WristSample
    jump_detected: bool


@dataclass(frozen=True)
class PoseMappingResult:
    """One mapped target, or an explicit raw reference-reset detection."""

    jump_detected: bool
    target: np.ndarray | None


def validate_homogeneous_transform(value: Any, *, name: str) -> np.ndarray:
    """Return a defensive normal ``float64`` rigid transform."""
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TransformValidationError(f"{name} must be a 4x4 real matrix") from exc
    if raw.shape != (4, 4):
        raise TransformValidationError(f"{name} must have shape (4, 4)")
    for item in raw.flat:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Real):
            raise TypeError(f"{name} entries must be real numbers, not bool")

    transform = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(transform)):
        raise TransformValidationError(f"{name} entries must be finite")
    if not np.allclose(
        transform[3],
        np.array([0.0, 0.0, 0.0, 1.0]),
        rtol=TRANSFORM_RTOL,
        atol=TRANSFORM_ATOL,
    ):
        raise TransformValidationError(f"{name} bottom row must be [0, 0, 0, 1]")

    rotation = transform[:3, :3]
    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        rtol=TRANSFORM_RTOL,
        atol=TRANSFORM_ATOL,
    ):
        raise TransformValidationError(f"{name} rotation must be orthonormal")
    if not np.isclose(
        np.linalg.det(rotation),
        1.0,
        rtol=TRANSFORM_RTOL,
        atol=TRANSFORM_ATOL,
    ):
        raise TransformValidationError(f"{name} rotation determinant must be +1")
    return transform


def _validated_real_vector(value: Any, *, size: int, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly {size} real values") from exc
    if raw.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},)")
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Real):
            raise TypeError(f"{name} values must be real numbers, not bool")
    result = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} values must be finite")
    return result


def _validate_rotation(value: Any, *, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TransformValidationError(f"{name} must be a 3x3 real matrix") from exc
    if raw.shape != (3, 3):
        raise TransformValidationError(f"{name} must have shape (3, 3)")
    transform = np.eye(4, dtype=object)
    transform[:3, :3] = raw
    return validate_homogeneous_transform(transform, name=name)[:3, :3]


def _normalize_quaternion(value: Any, *, name: str) -> np.ndarray:
    quaternion = _validated_real_vector(value, size=4, name=name)
    scale = float(np.max(np.abs(quaternion)))
    if scale == 0.0:
        raise ValueError(f"{name} quaternion has zero norm")
    scaled = quaternion / scale
    return scaled / float(np.linalg.norm(scaled))


def _quaternion_to_rotation(quaternion_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = quaternion_xyzw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    matrix = _validate_rotation(rotation, name="rotation")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            ]
        )
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quaternion = np.array(
            [
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            ]
        )
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quaternion = np.array(
            [
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    quaternion = _normalize_quaternion(quaternion, name="rotation")
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return quaternion


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    first = _normalize_quaternion(first, name="first SLERP")
    second = _normalize_quaternion(second, name="second SLERP")
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize_quaternion(first + fraction * (second - first), name="SLERP result")
    angle = math.acos(dot)
    sine = math.sin(angle)
    first_weight = math.sin((1.0 - fraction) * angle) / sine
    second_weight = math.sin(fraction * angle) / sine
    return _normalize_quaternion(
        first_weight * first + second_weight * second,
        name="SLERP result",
    )


def _quaternion_distance(first: np.ndarray, second: np.ndarray) -> float:
    dot = abs(float(np.dot(first, second)))
    return 2.0 * math.acos(float(np.clip(dot, -1.0, 1.0)))


def _strictly_above(value: float, threshold: float) -> bool:
    return bool(value > threshold)


def normalize_wrist_pose(wrist: Any) -> WristSample:
    """Validate and normalize ``x,y,z,qx,qy,qz,qw`` wrist data."""
    try:
        values = (wrist.x, wrist.y, wrist.z, wrist.qx, wrist.qy, wrist.qz, wrist.qw)
    except AttributeError as exc:
        raise TypeError("wrist must expose x,y,z,qx,qy,qz,qw") from exc
    numeric = _validated_real_vector(values, size=7, name="wrist")
    quaternion = _normalize_quaternion(numeric[3:], name="wrist")
    return WristSample(
        position=numeric[:3].copy(),
        quaternion_xyzw=quaternion,
        rotation=_quaternion_to_rotation(quaternion),
    )


def _as_wrist_sample(wrist: Any) -> WristSample:
    if isinstance(wrist, WristSample):
        return wrist
    return normalize_wrist_pose(wrist)


def wrist_pose_distance(first: Any, second: Any) -> tuple[float, float]:
    """Return Euclidean position and shortest-path rotation distances between wrists."""
    first_sample = _as_wrist_sample(first)
    second_sample = _as_wrist_sample(second)
    return (
        float(np.linalg.norm(second_sample.position - first_sample.position)),
        _quaternion_distance(first_sample.quaternion_xyzw, second_sample.quaternion_xyzw),
    )


def map_quest_relative_pose(reference: Any, current: Any) -> tuple[np.ndarray, np.ndarray]:
    """Map the exact Quest spatial relative pose into reference-H axes."""
    reference_sample = _as_wrist_sample(reference)
    current_sample = _as_wrist_sample(current)
    delta_position_q = current_sample.position - reference_sample.position
    delta_rotation_q = current_sample.rotation @ reference_sample.rotation.T
    return (
        TRANSLATION_SCALE * (C_HQ @ delta_position_q),
        C_HQ @ delta_rotation_q @ C_HQ.T,
    )


class RawWristJumpDetector:
    """Track adjacent raw wrist packets independently of pose filtering."""

    def __init__(self) -> None:
        self._previous: WristSample | None = None

    def clear(self) -> None:
        self._previous = None

    def reset(self, wrist: Any) -> WristSample:
        sample = normalize_wrist_pose(wrist)
        self._previous = _copy_wrist_sample(sample, readonly=True)
        return _copy_wrist_sample(sample)

    def update(self, wrist: Any) -> WristJumpResult:
        previous = self._previous
        if previous is None:
            raise RuntimeError("raw wrist jump history has no reference")
        sample = normalize_wrist_pose(wrist)
        if np.dot(previous.quaternion_xyzw, sample.quaternion_xyzw) < 0.0:
            sample = WristSample(
                position=sample.position,
                quaternion_xyzw=-sample.quaternion_xyzw,
                rotation=sample.rotation,
            )
        translation_step = float(np.linalg.norm(sample.position - previous.position))
        rotation_step = _quaternion_distance(
            previous.quaternion_xyzw,
            sample.quaternion_xyzw,
        )
        self._previous = _copy_wrist_sample(sample, readonly=True)
        return WristJumpResult(
            sample=_copy_wrist_sample(sample),
            jump_detected=(
                _strictly_above(translation_step, WRIST_JUMP_TRANSLATION_M)
                or _strictly_above(rotation_step, WRIST_JUMP_ROTATION_RAD)
            ),
        )


class RelativePoseFilter:
    """EMA translation and shortest-path quaternion SLERP on relative poses."""

    def __init__(self, alpha: float = POSE_FILTER_ALPHA) -> None:
        if not isinstance(alpha, Real) or isinstance(alpha, (bool, np.bool_)):
            raise TypeError("pose filter alpha must be a real number")
        if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
            raise ValueError("pose filter alpha must be finite and in (0, 1]")
        self._alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self._translation = np.zeros(3, dtype=np.float64)
        self._quaternion = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    @property
    def current(self) -> tuple[np.ndarray, np.ndarray]:
        return self._translation.copy(), _quaternion_to_rotation(self._quaternion)

    def update(self, translation: Any, rotation: Any) -> tuple[np.ndarray, np.ndarray]:
        current_translation = _validated_real_vector(
            translation,
            size=3,
            name="relative translation",
        )
        current_quaternion = _rotation_to_quaternion(rotation)
        self._translation = self._alpha * current_translation + (1.0 - self._alpha) * self._translation
        self._quaternion = _slerp(
            self._quaternion,
            current_quaternion,
            self._alpha,
        )
        return self.current


class QuestRelativePoseMapper:
    """Own one frozen reference, raw jump history, and relative-pose filter."""

    def __init__(self) -> None:
        self._reference_wrist: WristSample | None = None
        self._robot_reference: np.ndarray | None = None
        self._jump_detector = RawWristJumpDetector()
        self._filter = RelativePoseFilter()

    def reset(self) -> None:
        self._reference_wrist = None
        self._robot_reference = None
        self._jump_detector.clear()
        self._filter.reset()

    def set_reference(self, wrist: Any, o_t_h0: Any) -> None:
        reference_wrist = normalize_wrist_pose(wrist)
        robot_reference = validate_homogeneous_transform(o_t_h0, name="O_T_H0")
        self._reference_wrist = reference_wrist
        self._robot_reference = robot_reference
        self._jump_detector.reset(wrist)
        self._filter.reset()

    def update(self, wrist: Any) -> PoseMappingResult:
        reference_wrist = self._reference_wrist
        robot_reference = self._robot_reference
        if reference_wrist is None or robot_reference is None:
            raise RuntimeError("Quest relative mapper has no reference")
        raw = self._jump_detector.update(wrist)
        if raw.jump_detected:
            return PoseMappingResult(jump_detected=True, target=None)

        translation, rotation = map_quest_relative_pose(reference_wrist, raw.sample)
        if ROTATION_SCALE != 1.0:
            rotation_quaternion = _rotation_to_quaternion(rotation)
            rotation = _quaternion_to_rotation(
                _slerp(
                    np.array([0.0, 0.0, 0.0, 1.0]),
                    rotation_quaternion,
                    ROTATION_SCALE,
                )
            )
        filtered_translation, filtered_rotation = self._filter.update(
            translation,
            rotation,
        )
        relative_transform = np.eye(4, dtype=np.float64)
        relative_transform[:3, :3] = filtered_rotation
        relative_transform[:3, 3] = filtered_translation
        target = validate_homogeneous_transform(
            robot_reference @ relative_transform,
            name="O_T_H_target",
        )
        return PoseMappingResult(jump_detected=False, target=target)
