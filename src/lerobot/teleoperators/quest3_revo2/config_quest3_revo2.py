"""Configuration for Quest 3 right-hand input retargeted to Revo 2."""

import math
from dataclasses import dataclass

from ..config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("quest3_revo2")
@dataclass
class Quest3Revo2Config(TeleoperatorConfig):
    """Network, startup calibration, freshness, and filtering parameters."""

    host: str = "127.0.0.1"
    port: int = 8001
    landmark_stale_threshold_s: float = 0.250
    connect_calibration_timeout_s: float = 30.0
    min_stable_calibration_duration_s: float = 0.5
    min_new_landmark_frames: int = 20
    open_hand_flexion_threshold_rad: float = math.radians(15.0)
    calibration_std_threshold_rad: float = math.radians(2.0)
    ema_coefficient: float = 0.3
    thumb_flexion_input_span_rad: float = math.radians(90.0)
    thumb_input_span_rad: float = math.radians(60.0)
    finger_flexion_input_span_rad: float = math.radians(110.0)
    output_range_scale: float = 0.9
