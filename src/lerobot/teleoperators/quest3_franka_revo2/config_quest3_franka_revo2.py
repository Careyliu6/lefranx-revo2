"""Locked software configuration for the composite Quest teleoperator."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from lerobot.robots.franka_fer.franka_fer import FR3_LOWER_LIMITS, FR3_UPPER_LIMITS
from lerobot.robots.franka_fer.franka_fer_config import HOME_POSITION

from ..config import TeleoperatorConfig
from .geometry import (
    POSE_FILTER_ALPHA,
    ROTATION_SCALE,
    TRANSLATION_SCALE,
    WRIST_JUMP_ROTATION_RAD,
    WRIST_JUMP_TRANSLATION_M,
)
from .ik import (
    JOINT_WEIGHTS,
    WEIGHT_CURRENT,
    WEIGHT_MANIPULABILITY,
    WEIGHT_NEUTRAL,
)
from .timing import STALE_NS

QUEST_HOST = "127.0.0.1"
QUEST_PORT = 8001
DESK_PROFILE_PATH = Path(
    "/home/ubuntu/scince_manipulation/lefranx_revo2_ws/configs/Revo2_right_lsr.endeffector-profile.json"
)
CONNECT_CALIBRATION_TIMEOUT_S = 30.0
MIN_STABLE_CALIBRATION_DURATION_S = 0.5
MIN_NEW_LANDMARK_FRAMES = 20
CALIBRATION_OPEN_THRESHOLD_RAD = math.radians(15.0)
CALIBRATION_STD_THRESHOLD_RAD = math.radians(2.0)
HAND_EMA_ALPHA = 0.3
THUMB_FLEXION_INPUT_SPAN_RAD = math.radians(45.0)
THUMB_INPUT_SPAN_RAD = math.radians(30.0)
FINGER_FLEXION_INPUT_SPAN_RAD = math.radians(110.0)
OUTPUT_RANGE_SCALE = 1.0
RESUME_POSITION_TOLERANCE_M = 0.05
RESUME_ROTATION_TOLERANCE_RAD = math.radians(15.0)


def _require_locked_number(field: str, actual: Any, expected: int | float) -> None:
    if isinstance(expected, int):
        if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, Integral):
            raise TypeError(f"{field} must be an integer")
        numeric: int | float = int(actual)
    else:
        if isinstance(actual, (bool, np.bool_)) or not isinstance(actual, Real):
            raise TypeError(f"{field} must be a real number, not bool")
        numeric = float(actual)
        if not math.isfinite(numeric):
            raise ValueError(f"{field} must be finite")
    if numeric != expected:
        raise ValueError(f"{field} is locked to {expected!r}")


def _require_locked_vector(field: str, actual: Any, expected: tuple[float, ...]) -> None:
    if not isinstance(actual, tuple) or len(actual) != len(expected):
        raise TypeError(f"{field} must be a {len(expected)}-element tuple")
    normalized: list[float] = []
    for value in actual:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{field} values must be real numbers, not bool")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{field} values must be finite")
        normalized.append(numeric)
    if tuple(normalized) != expected:
        raise ValueError(f"{field} is locked to {expected!r}")


@TeleoperatorConfig.register_subclass("quest3_franka_revo2")
@dataclass
class Quest3FrankaRevo2Config(TeleoperatorConfig):
    """Locked composite Quest 3, Franka, and Revo 2 software configuration."""

    host: str = QUEST_HOST
    port: int = QUEST_PORT
    desk_profile_path: Path = DESK_PROFILE_PATH

    component_stale_threshold_s: float = STALE_NS / 1e9
    connect_calibration_timeout_s: float = CONNECT_CALIBRATION_TIMEOUT_S
    min_stable_calibration_duration_s: float = MIN_STABLE_CALIBRATION_DURATION_S
    min_new_landmark_frames: int = MIN_NEW_LANDMARK_FRAMES
    calibration_open_threshold_rad: float = CALIBRATION_OPEN_THRESHOLD_RAD
    calibration_std_threshold_rad: float = CALIBRATION_STD_THRESHOLD_RAD
    hand_ema_alpha: float = HAND_EMA_ALPHA
    thumb_flexion_input_span_rad: float = THUMB_FLEXION_INPUT_SPAN_RAD
    thumb_input_span_rad: float = THUMB_INPUT_SPAN_RAD
    finger_flexion_input_span_rad: float = FINGER_FLEXION_INPUT_SPAN_RAD
    output_range_scale: float = OUTPUT_RANGE_SCALE

    translation_scale: float = TRANSLATION_SCALE
    rotation_scale: float = ROTATION_SCALE
    wrist_jump_translation_m: float = WRIST_JUMP_TRANSLATION_M
    wrist_jump_rotation_rad: float = WRIST_JUMP_ROTATION_RAD
    pose_filter_alpha: float = POSE_FILTER_ALPHA
    resume_position_tolerance_m: float = RESUME_POSITION_TOLERANCE_M
    resume_rotation_tolerance_rad: float = RESUME_ROTATION_TOLERANCE_RAD

    ik_weight_manip: float = WEIGHT_MANIPULABILITY
    ik_weight_neutral: float = WEIGHT_NEUTRAL
    ik_weight_current: float = WEIGHT_CURRENT
    ik_joint_weights: tuple[float, ...] = JOINT_WEIGHTS
    ik_q7_min: float = float(FR3_LOWER_LIMITS[6])
    ik_q7_max: float = float(FR3_UPPER_LIMITS[6])
    ik_neutral_pose: tuple[float, ...] = tuple(HOME_POSITION)

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or self.host != QUEST_HOST:
            raise ValueError(f"host is locked to {QUEST_HOST!r}")
        _require_locked_number("port", self.port, QUEST_PORT)
        if not isinstance(self.desk_profile_path, Path):
            raise TypeError("desk_profile_path must be an absolute pathlib.Path")
        if not self.desk_profile_path.is_absolute():
            raise ValueError("desk_profile_path must be absolute")
        if self.desk_profile_path != DESK_PROFILE_PATH:
            raise ValueError(f"desk_profile_path is locked to {DESK_PROFILE_PATH}")

        for field, expected in (
            ("component_stale_threshold_s", STALE_NS / 1e9),
            ("connect_calibration_timeout_s", CONNECT_CALIBRATION_TIMEOUT_S),
            ("min_stable_calibration_duration_s", MIN_STABLE_CALIBRATION_DURATION_S),
            ("min_new_landmark_frames", MIN_NEW_LANDMARK_FRAMES),
            ("calibration_open_threshold_rad", CALIBRATION_OPEN_THRESHOLD_RAD),
            ("calibration_std_threshold_rad", CALIBRATION_STD_THRESHOLD_RAD),
            ("hand_ema_alpha", HAND_EMA_ALPHA),
            ("thumb_flexion_input_span_rad", THUMB_FLEXION_INPUT_SPAN_RAD),
            ("thumb_input_span_rad", THUMB_INPUT_SPAN_RAD),
            ("finger_flexion_input_span_rad", FINGER_FLEXION_INPUT_SPAN_RAD),
            ("output_range_scale", OUTPUT_RANGE_SCALE),
            ("translation_scale", TRANSLATION_SCALE),
            ("rotation_scale", ROTATION_SCALE),
            ("wrist_jump_translation_m", WRIST_JUMP_TRANSLATION_M),
            ("wrist_jump_rotation_rad", WRIST_JUMP_ROTATION_RAD),
            ("pose_filter_alpha", POSE_FILTER_ALPHA),
            ("resume_position_tolerance_m", RESUME_POSITION_TOLERANCE_M),
            ("resume_rotation_tolerance_rad", RESUME_ROTATION_TOLERANCE_RAD),
            ("ik_weight_manip", WEIGHT_MANIPULABILITY),
            ("ik_weight_neutral", WEIGHT_NEUTRAL),
            ("ik_weight_current", WEIGHT_CURRENT),
            ("ik_q7_min", float(FR3_LOWER_LIMITS[6])),
            ("ik_q7_max", float(FR3_UPPER_LIMITS[6])),
        ):
            _require_locked_number(field, getattr(self, field), expected)
        _require_locked_vector("ik_joint_weights", self.ik_joint_weights, JOINT_WEIGHTS)
        _require_locked_vector(
            "ik_neutral_pose",
            self.ik_neutral_pose,
            tuple(HOME_POSITION),
        )
