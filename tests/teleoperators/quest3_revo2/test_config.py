import math

from lerobot.teleoperators.quest3_revo2.config_quest3_revo2 import Quest3Revo2Config


def test_config_has_exact_registered_type_and_production_defaults() -> None:
    config = Quest3Revo2Config()

    assert config.type == "quest3_revo2"
    assert config.host == "127.0.0.1"
    assert config.port == 8001
    assert config.landmark_stale_threshold_s == 0.250
    assert config.connect_calibration_timeout_s == 30.0
    assert config.min_stable_calibration_duration_s == 0.5
    assert config.min_new_landmark_frames == 20
    assert config.open_hand_flexion_threshold_rad == math.radians(15.0)
    assert config.calibration_std_threshold_rad == math.radians(2.0)
    assert config.ema_coefficient == 0.3
    assert config.thumb_flexion_input_span_rad == math.radians(90.0)
    assert config.thumb_input_span_rad == math.radians(60.0)
    assert config.finger_flexion_input_span_rad == math.radians(110.0)
    assert config.output_range_scale == 0.9
