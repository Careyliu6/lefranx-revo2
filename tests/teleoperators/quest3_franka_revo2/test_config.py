import importlib
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _config():
    return importlib.import_module("lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2")


def test_config_locks_the_single_endpoint_and_resolves_profile_from_working_directory(
    monkeypatch,
    tmp_path,
):
    config_module = _config()
    monkeypatch.chdir(tmp_path)

    config = config_module.Quest3FrankaRevo2Config()

    assert config.host == "127.0.0.1"
    assert config.port == 8001
    assert config.desk_profile_path == (
        tmp_path / "configs" / "Revo2_right_lsr.endeffector-profile.json"
    )
    assert config.component_stale_threshold_s == 0.25
    assert config.connect_calibration_timeout_s == 30.0
    assert config.min_stable_calibration_duration_s == 0.5
    assert config.min_new_landmark_frames == 20
    assert config.calibration_open_threshold_rad == math.radians(15.0)
    assert config.calibration_std_threshold_rad == math.radians(2.0)
    assert config.hand_ema_alpha == 0.3
    assert config.thumb_flexion_input_span_rad == math.radians(45.0)
    assert config.thumb_input_span_rad == math.radians(30.0)
    assert config.finger_flexion_input_span_rad == math.radians(110.0)
    assert config.output_range_scale == 1.0
    assert config.translation_scale == 1.0
    assert config.rotation_scale == 1.0
    assert config.wrist_jump_translation_m == 0.15
    assert config.wrist_jump_rotation_rad == math.pi / 4.0
    assert config.pose_filter_alpha == 0.3
    assert config.resume_position_tolerance_m == 0.05
    assert config.resume_rotation_tolerance_rad == math.radians(15.0)
    assert config.ik_weight_manip == 1.0
    assert config.ik_weight_neutral == 2.0
    assert config.ik_weight_current == 2.0
    assert config.ik_joint_weights == (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert config.ik_q7_min == -3.0196
    assert config.ik_q7_max == 3.0196
    assert config.ik_neutral_pose == (
        0.0,
        -1.3089969389957472,
        0.0,
        -2.8797932657906435,
        0.0,
        math.pi,
        0.0,
    )


def test_config_accepts_an_explicit_absolute_desk_profile_path(tmp_path):
    profile_path = tmp_path / "deployment" / "profile.json"

    config = _config().Quest3FrankaRevo2Config(desk_profile_path=profile_path)

    assert config.desk_profile_path == profile_path


NUMERIC_LOCKS = {
    "component_stale_threshold_s": 0.25,
    "connect_calibration_timeout_s": 30.0,
    "min_stable_calibration_duration_s": 0.5,
    "min_new_landmark_frames": 20,
    "calibration_open_threshold_rad": math.radians(15.0),
    "calibration_std_threshold_rad": math.radians(2.0),
    "hand_ema_alpha": 0.3,
    "thumb_flexion_input_span_rad": math.radians(45.0),
    "thumb_input_span_rad": math.radians(30.0),
    "finger_flexion_input_span_rad": math.radians(110.0),
    "output_range_scale": 1.0,
    "translation_scale": 1.0,
    "rotation_scale": 1.0,
    "wrist_jump_translation_m": 0.15,
    "wrist_jump_rotation_rad": math.pi / 4.0,
    "pose_filter_alpha": 0.3,
    "resume_position_tolerance_m": 0.05,
    "resume_rotation_tolerance_rad": math.radians(15.0),
    "ik_weight_manip": 1.0,
    "ik_weight_neutral": 2.0,
    "ik_weight_current": 2.0,
    "ik_q7_min": -3.0196,
    "ik_q7_max": 3.0196,
}


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        *[(field, True) for field in NUMERIC_LOCKS],
        *[(field, "not-a-real-number") for field in NUMERIC_LOCKS],
        *[(field, math.nan) for field in NUMERIC_LOCKS],
        *[
            (field, expected + (1 if isinstance(expected, int) else 1e-3))
            for field, expected in NUMERIC_LOCKS.items()
        ],
    ],
)
def test_every_numeric_setting_is_finite_nonbool_and_locked(field, bad_value):
    config_module = _config()

    with pytest.raises((TypeError, ValueError), match=field):
        config_module.Quest3FrankaRevo2Config(**{field: bad_value})


@pytest.mark.parametrize(
    ("field", "bad_value"),
    (
        ("resume_position_tolerance_m", 0.0500001),
        ("resume_rotation_tolerance_rad", math.radians(15.0) + 1e-9),
    ),
)
def test_resume_tolerances_reject_nearby_unlocked_values(field, bad_value):
    config_module = _config()

    with pytest.raises(ValueError, match=field):
        config_module.Quest3FrankaRevo2Config(**{field: bad_value})


@pytest.mark.parametrize(
    "kwargs",
    (
        {"host": "0.0.0.0"},
        {"host": 127},
        {"port": True},
        {"port": 9000},
        {"desk_profile_path": "profile.json"},
        {"ik_joint_weights": (2.0,) * 6},
        {"ik_joint_weights": (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, True)},
        {"ik_joint_weights": (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, math.nan)},
        {"ik_joint_weights": (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0)},
        {"ik_neutral_pose": (0.0,) * 6},
        {"ik_neutral_pose": (True, -1.3089969389957472, 0.0, -2.8797932657906435, 0.0, math.pi, 0.0)},
        {"ik_neutral_pose": (0.0, -1.3089969389957472, 0.0, -2.8797932657906435, 0.0, math.nan, 0.0)},
        {"ik_neutral_pose": (0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0)},
    ),
)
def test_structured_and_endpoint_settings_reject_wrong_types_shapes_and_values(kwargs):
    config_module = _config()

    with pytest.raises((TypeError, ValueError)):
        config_module.Quest3FrankaRevo2Config(**kwargs)


def test_importing_package_and_pure_modules_does_not_eagerly_import_native_bridge():
    code = """
import sys
import lerobot.teleoperators.quest3_franka_revo2
import lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2
import lerobot.teleoperators.quest3_franka_revo2.geometry
import lerobot.teleoperators.quest3_franka_revo2.timing
import lerobot.teleoperators.quest3_franka_revo2.profile
import lerobot.teleoperators.quest3_franka_revo2.ik
assert "weighted_ik_bridge" not in sys.modules
assert "lerobot.teleoperators.quest3_franka_revo2.quest3_franka_revo2" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path.cwd(),
        env=os.environ.copy(),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
