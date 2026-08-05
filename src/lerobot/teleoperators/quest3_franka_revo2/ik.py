"""Fail-closed adapter for the local weighted Franka IK bridge."""

import importlib
import math
from numbers import Real
from typing import Any

import numpy as np

from lerobot.robots.franka_fer.franka_fer import FR3_LOWER_LIMITS, FR3_UPPER_LIMITS
from lerobot.robots.franka_fer.franka_fer_config import HOME_POSITION

from .geometry import validate_homogeneous_transform

WEIGHT_MANIPULABILITY = 1.0
WEIGHT_NEUTRAL = 2.0
WEIGHT_CURRENT = 2.0
JOINT_WEIGHTS = (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
IK_TRANSLATION_TOLERANCE_M = 1e-4
IK_ROTATION_TOLERANCE_RAD = 1e-4


class WeightedIKError(RuntimeError):
    """Raised when the native bridge cannot produce a verified FR3 solution."""


def load_weighted_ik_bridge() -> Any:
    """Import the editable native module only at the runtime adapter boundary."""
    return importlib.import_module("weighted_ik_bridge")


def _validate_joint_vector(value: Any, *, name: str) -> np.ndarray:
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly seven real joints") from exc
    if raw.shape != (7,):
        raise ValueError(f"{name} must have shape (7,)")
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Real):
            raise TypeError(f"{name} joints must be real numbers, not bool")
    joints = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(joints)):
        raise ValueError(f"{name} joints must be finite")
    if np.any(joints < FR3_LOWER_LIMITS) or np.any(joints > FR3_UPPER_LIMITS):
        raise ValueError(f"{name} exceeds an FR3 hard joint limit")
    return joints


def _rotation_error(actual: np.ndarray, expected: np.ndarray) -> float:
    relative = actual.T @ expected
    left, _, right_t = np.linalg.svd(relative)
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(left @ right_t)
    nearest_rotation = left @ correction @ right_t
    cosine = float(np.clip((np.trace(nearest_rotation) - 1.0) / 2.0, -1.0, 1.0))
    return math.acos(cosine)


class WeightedIKAdapter:
    """Map a validated H target through flange and virtual solver frames."""

    def __init__(self, *, bridge: Any | None = None) -> None:
        if bridge is None:
            try:
                bridge = load_weighted_ik_bridge()
            except Exception as exc:
                raise WeightedIKError("failed to import weighted IK bridge") from exc
        self._bridge = bridge
        try:
            self._solver = self._bridge.WeightedIKSolver(
                neutral_pose=np.array(HOME_POSITION, dtype=np.float64),
                weight_manip=WEIGHT_MANIPULABILITY,
                weight_neutral=WEIGHT_NEUTRAL,
                weight_current=WEIGHT_CURRENT,
                joint_weights=JOINT_WEIGHTS,
                verbose=False,
            )
        except Exception as exc:
            raise WeightedIKError("failed to construct weighted IK solver") from exc

    def validate_measured_fk(
        self,
        measured_q: Any,
        measured_o_t_ee: Any,
        measured_f_t_ee: Any,
    ) -> None:
        """Verify a measured TCP pose against flange FK without solving."""
        joints = _validate_joint_vector(measured_q, name="measured_q")
        observed_ee = validate_homogeneous_transform(
            measured_o_t_ee,
            name="measured O_T_EE",
        )
        flange_to_ee = validate_homogeneous_transform(
            measured_f_t_ee,
            name="measured F_T_EE",
        )
        try:
            predicted_flange = validate_homogeneous_transform(
                self._bridge.flange_fk(joints),
                name="bridge measured flange FK",
            )
        except Exception as exc:
            raise WeightedIKError("weighted IK bridge measured FK validation failed") from exc
        predicted_ee = validate_homogeneous_transform(
            predicted_flange @ flange_to_ee,
            name="weighted IK predicted measured O_T_EE",
        )
        translation_error = float(np.linalg.norm(predicted_ee[:3, 3] - observed_ee[:3, 3]))
        rotation_error = _rotation_error(
            predicted_ee[:3, :3],
            observed_ee[:3, :3],
        )
        if translation_error > IK_TRANSLATION_TOLERANCE_M or rotation_error > IK_ROTATION_TOLERANCE_RAD:
            raise WeightedIKError(
                f"measured FK pose mismatch: translation={translation_error}, rotation={rotation_error}"
            )

    def solve(
        self,
        o_t_h_target: Any,
        current_q: Any,
        f_t_ee: Any,
    ) -> np.ndarray:
        """Return seven verified FR3 joints, with no fallback behavior."""
        target = validate_homogeneous_transform(
            o_t_h_target,
            name="O_T_H_target",
        )
        current = _validate_joint_vector(current_q, name="current_q")
        flange_to_ee = validate_homogeneous_transform(f_t_ee, name="F_T_EE")

        try:
            flange_to_virtual = validate_homogeneous_transform(
                self._bridge.fixed_F_T_V(),
                name="bridge F_T_V",
            )
        except Exception as exc:
            raise WeightedIKError("weighted IK bridge returned invalid F_T_V") from exc

        flange_target = target @ np.linalg.inv(flange_to_ee)
        virtual_target = validate_homogeneous_transform(
            flange_target @ flange_to_virtual,
            name="O_T_V_target",
        )
        position = np.ascontiguousarray(virtual_target[:3, 3], dtype=np.float64)
        orientation = np.ascontiguousarray(
            virtual_target[:3, :3].reshape(9, order="C"),
            dtype=np.float64,
        )
        try:
            result = self._solver.solve_q7_optimized(
                target_position=position,
                target_orientation=orientation,
                current_pose=current.copy(),
                q7_min=float(FR3_LOWER_LIMITS[6]),
                q7_max=float(FR3_UPPER_LIMITS[6]),
            )
        except Exception as exc:
            raise WeightedIKError("weighted IK native solve failed") from exc

        try:
            success = result.success
        except AttributeError as exc:
            raise WeightedIKError("weighted IK result is missing success") from exc
        if not isinstance(success, (bool, np.bool_)):
            raise WeightedIKError("weighted IK result success must be bool")
        if not success:
            raise WeightedIKError("weighted IK solver reported unsuccessful result")
        try:
            joints = _validate_joint_vector(
                result.joint_angles,
                name="weighted IK result",
            )
        except Exception as exc:
            raise WeightedIKError("weighted IK result joints are invalid") from exc

        try:
            predicted_flange = validate_homogeneous_transform(
                self._bridge.flange_fk(joints),
                name="bridge flange FK",
            )
        except Exception as exc:
            raise WeightedIKError("weighted IK bridge FK validation failed") from exc
        predicted_h = validate_homogeneous_transform(
            predicted_flange @ flange_to_ee,
            name="weighted IK predicted O_T_H",
        )
        translation_error = float(np.linalg.norm(predicted_h[:3, 3] - target[:3, 3]))
        rotation_error = _rotation_error(predicted_h[:3, :3], target[:3, :3])
        if translation_error > IK_TRANSLATION_TOLERANCE_M or rotation_error > IK_ROTATION_TOLERANCE_RAD:
            raise WeightedIKError(
                f"weighted IK FK pose mismatch: translation={translation_error}, rotation={rotation_error}"
            )
        return joints.copy()
