"""Desk profile and composite Franka transform validation."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.robots.franka_fer.franka_fer import TRANSFORM_NAMES

from .geometry import (
    TRANSFORM_ATOL,
    TRANSFORM_RTOL,
    validate_homogeneous_transform,
)

DESK_PROFILE_NAME = "Revo2_right_lsr"
DESK_TCP_ROLL_RAD = 0.0
DESK_TCP_PITCH_RAD = 0.0
DESK_TCP_YAW_RAD = -math.pi / 2.0
DESK_TCP_TRANSLATION_M = (0.0, 0.0, 0.029)
DESK_PROFILE_ROOT_KEYS = {"id", "name", "inertial", "tcp", "deviceId"}


class ProfileValidationError(ValueError):
    """Raised when Desk profile or observed transform data is invalid."""


@dataclass(frozen=True)
class ValidatedProfileObservation:
    """Validated transform chain with the project alias ``H == EE``."""

    O_T_H: np.ndarray
    O_T_EE: np.ndarray
    F_T_EE: np.ndarray
    F_T_NE: np.ndarray
    NE_T_EE: np.ndarray
    profile_f_t_ee: np.ndarray


def reconstruct_observation_transform(
    observation: Mapping[str, Any],
    transform_name: str,
) -> np.ndarray:
    """Rebuild one already row/column-addressed composite observation matrix."""
    if transform_name not in TRANSFORM_NAMES:
        raise ValueError(f"unknown Franka transform name: {transform_name!r}")
    expected_fields = tuple(
        f"arm_{transform_name}.r{row}c{column}" for row in range(4) for column in range(4)
    )
    missing = [field for field in expected_fields if field not in observation]
    if missing:
        raise ProfileValidationError(f"{transform_name} observation is missing exact fields: {missing}")

    values: list[float] = []
    for field in expected_fields:
        value = observation[field]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{transform_name} field {field} must be a real number, not bool")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ProfileValidationError(f"{transform_name} field {field} must be finite")
        values.append(numeric)
    matrix = np.array(values, dtype=np.float64).reshape((4, 4), order="C")
    return validate_homogeneous_transform(matrix, name=transform_name)


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProfileValidationError(f"Desk profile {field} must be an object")
    return value


def _require_exact_keys(value: Mapping[str, Any], *, field: str, keys: set[str]) -> None:
    if set(value) != keys:
        raise ProfileValidationError(f"Desk profile {field} must contain exactly {sorted(keys)}")


def _profile_number(value: Any, *, field: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"Desk profile {field} must be a real number, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ProfileValidationError(f"Desk profile {field} must be finite")
    return result


def _profile_string(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ProfileValidationError(f"Desk profile {field} must be a nonempty string")
    return value


def _require_locked_value(actual: float, expected: float, *, field: str) -> None:
    if not math.isclose(
        actual,
        expected,
        rel_tol=TRANSFORM_RTOL,
        abs_tol=TRANSFORM_ATOL,
    ):
        raise ProfileValidationError(f"Desk profile {field} must be {expected!r}, got {actual!r}")


def load_desk_profile(path: str | Path) -> np.ndarray:
    """Load and derive the locked effective flange-to-Revo2-wrist transform."""
    profile_path = Path(path)
    try:
        with profile_path.open(encoding="utf-8") as profile_file:
            document = json.load(profile_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProfileValidationError(f"failed to load Desk profile {profile_path}") from exc

    root = _require_mapping(document, field="root")
    _require_exact_keys(
        root,
        field="root",
        keys=DESK_PROFILE_ROOT_KEYS,
    )
    _profile_string(root["id"], field="id")
    name = _profile_string(root["name"], field="name")
    _require_mapping(root["inertial"], field="inertial")
    _profile_string(root["deviceId"], field="deviceId")
    if name != DESK_PROFILE_NAME:
        raise ProfileValidationError(f"Desk profile name must be {DESK_PROFILE_NAME!r}")
    tcp = _require_mapping(root["tcp"], field="tcp")
    _require_exact_keys(tcp, field="tcp", keys={"rotation", "translation"})
    rotation = _require_mapping(tcp["rotation"], field="tcp.rotation")
    translation = _require_mapping(tcp["translation"], field="tcp.translation")
    _require_exact_keys(
        rotation,
        field="tcp.rotation",
        keys={"roll", "pitch", "yaw"},
    )
    _require_exact_keys(
        translation,
        field="tcp.translation",
        keys={"x", "y", "z"},
    )

    roll = _profile_number(rotation["roll"], field="tcp.rotation.roll")
    pitch = _profile_number(rotation["pitch"], field="tcp.rotation.pitch")
    yaw = _profile_number(rotation["yaw"], field="tcp.rotation.yaw")
    x = _profile_number(translation["x"], field="tcp.translation.x")
    y = _profile_number(translation["y"], field="tcp.translation.y")
    z = _profile_number(translation["z"], field="tcp.translation.z")
    for field, actual, expected in (
        ("tcp.rotation.roll", roll, DESK_TCP_ROLL_RAD),
        ("tcp.rotation.pitch", pitch, DESK_TCP_PITCH_RAD),
        ("tcp.rotation.yaw", yaw, DESK_TCP_YAW_RAD),
        ("tcp.translation.x", x, DESK_TCP_TRANSLATION_M[0]),
        ("tcp.translation.y", y, DESK_TCP_TRANSLATION_M[1]),
        ("tcp.translation.z", z, DESK_TCP_TRANSLATION_M[2]),
    ):
        _require_locked_value(actual, expected, field=field)

    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    transform = np.array(
        [
            [cosine, -sine, 0.0, x],
            [sine, cosine, 0.0, y],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return validate_homogeneous_transform(transform, name="Desk profile F_T_EE")


def validate_profile_observation(
    observation: Mapping[str, Any],
    profile_path: str | Path,
) -> ValidatedProfileObservation:
    """Validate the observed Franka chain and effective configured TCP."""
    transforms = {name: reconstruct_observation_transform(observation, name) for name in TRANSFORM_NAMES}
    profile_transform = load_desk_profile(profile_path)
    if not np.allclose(
        transforms["F_T_EE"],
        transforms["F_T_NE"] @ transforms["NE_T_EE"],
        rtol=TRANSFORM_RTOL,
        atol=TRANSFORM_ATOL,
    ):
        raise ProfileValidationError("observed F_T_EE transform chain is inconsistent")
    if not np.allclose(
        transforms["F_T_EE"],
        profile_transform,
        rtol=TRANSFORM_RTOL,
        atol=TRANSFORM_ATOL,
    ):
        raise ProfileValidationError("observed F_T_EE does not match the configured Desk profile")
    return ValidatedProfileObservation(
        O_T_H=transforms["O_T_EE"].copy(),
        O_T_EE=transforms["O_T_EE"].copy(),
        F_T_EE=transforms["F_T_EE"].copy(),
        F_T_NE=transforms["F_T_NE"].copy(),
        NE_T_EE=transforms["NE_T_EE"].copy(),
        profile_f_t_ee=profile_transform.copy(),
    )
