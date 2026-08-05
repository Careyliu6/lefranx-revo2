"""Strict Quest 3 TCP input and startup-calibrated Revo 2 teleoperator."""

import time
from collections.abc import Mapping
from typing import Any

from hand_tracking_sdk import HandFilter, HandFrame

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS

from ..teleoperator import Teleoperator
from ._stream import _append_exception_cause, _QuestFrameStream, _ReadTimeoutPolicy
from .calibration import OpenHandCalibrator
from .config_quest3_revo2 import Quest3Revo2Config
from .filtering import ExponentialMovingAverage
from .retargeting import calibration_quantities, retarget


class Quest3Revo2(Teleoperator):
    """Consume right-hand Quest landmarks and produce six Revo 2 joint targets."""

    config_class = Quest3Revo2Config
    name = "quest3_revo2"

    def __init__(self, config: Quest3Revo2Config):
        self.config = config
        self.id = config.id
        self.calibration: dict[str, Any] = {}
        self._calibrator = OpenHandCalibrator(
            open_hand_flexion_threshold_rad=self.config.open_hand_flexion_threshold_rad,
            calibration_std_threshold_rad=self.config.calibration_std_threshold_rad,
            min_new_landmark_frames=self.config.min_new_landmark_frames,
            min_stable_calibration_duration_s=self.config.min_stable_calibration_duration_s,
        )
        self._stream = _QuestFrameStream(
            host=self.config.host,
            port=self.config.port,
            connect_timeout_s=self.config.connect_calibration_timeout_s,
            read_timeout_s=self.config.landmark_stale_threshold_s,
            hand_filter=HandFilter.RIGHT,
            on_frame=self._process_frame,
            thread_name="quest3-revo2-input",
            read_timeout_policy=_ReadTimeoutPolicy.TERMINAL,
        )
        self._condition = self._stream.condition
        self._connected = False
        self._last_landmark_ts_ns: int | None = None
        self._latest_landmark_ts_ns: int | None = None
        self._cached_action: dict[str, float] | None = None
        self._ema = ExponentialMovingAverage(self.config.ema_coefficient)

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(PUBLIC_ACTION_FIELDS, float)

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        with self._condition:
            return self._connected

    @property
    def is_calibrated(self) -> bool:
        with self._condition:
            return self._calibrator.zero is not None

    def _prepare_fresh_connection(self) -> int:
        self._connected = False
        self._calibrator.reset()
        self._last_landmark_ts_ns = None
        self._latest_landmark_ts_ns = None
        self._cached_action = None
        self._ema = ExponentialMovingAverage(self.config.ema_coefficient)
        return self._stream.start()

    def connect(self, calibrate: bool = True) -> None:
        if not calibrate:
            raise ValueError("Quest3Revo2 rejects calibrate=False; every connection needs a fresh zero")

        with self._condition:
            if self._connected or self._stream.thread is not None:
                raise DeviceAlreadyConnectedError(f"{self} already connected")
            generation = self._prepare_fresh_connection()

            deadline = time.monotonic() + self.config.connect_calibration_timeout_s
            while (
                self._calibrator.zero is None
                and self._stream.background_error is None
                and not self._stream.cancelled
                and generation == self._stream.generation
            ):
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0.0:
                    break
                self._condition.wait(remaining_s)

            owns_generation = generation == self._stream.generation
            background_error = self._stream.background_error if owns_generation else None
            calibrated = self._calibrator.zero is not None if owns_generation else False
            connection_cancelled = self._stream.cancelled or not owns_generation
            if calibrated and background_error is None and not connection_cancelled:
                self._connected = True
                return

        cleanup_error: Exception | None = None
        try:
            self._stop_stream(generation)
            with self._condition:
                self._clear_disconnected_state(generation)
        except Exception as exc:
            cleanup_error = exc

        if cleanup_error is not None:
            if background_error is not None:
                _append_exception_cause(cleanup_error, background_error)
            raise cleanup_error

        if background_error is not None:
            raise RuntimeError("Quest 3 input failed during connect/calibration") from background_error
        if connection_cancelled:
            raise RuntimeError("Quest 3 connection/calibration cancelled by disconnect")
        timeout = TimeoutError("Fresh open-hand calibration deadline expired")
        raise RuntimeError("Quest 3 connection/calibration timed out") from timeout

    def _process_frame(self, frame: HandFrame) -> None:
        landmark_ts_ns = frame.landmarks_recv_ts_ns
        with self._condition:
            if landmark_ts_ns == self._last_landmark_ts_ns:
                return
            self._last_landmark_ts_ns = landmark_ts_ns
            quantities = calibration_quantities(frame)

            zero = self._calibrator.zero
            if zero is None:
                zero = self._calibrator.update(quantities, landmark_ts_ns)
                if zero is None:
                    return

            current = retarget(
                frame,
                zero,
                thumb_flexion_input_span_rad=self.config.thumb_flexion_input_span_rad,
                thumb_input_span_rad=self.config.thumb_input_span_rad,
                finger_flexion_input_span_rad=self.config.finger_flexion_input_span_rad,
                output_range_scale=self.config.output_range_scale,
            )
            self._cached_action = self._ema.update(current)
            self._latest_landmark_ts_ns = landmark_ts_ns
            self._condition.notify_all()

    def calibrate(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        if not self.is_calibrated:
            raise RuntimeError("Quest 3 startup calibration has not completed")

    def configure(self) -> None:
        """No device configuration is required beyond strict stream setup."""

    def get_action(self) -> dict[str, float]:
        with self._condition:
            if not self._connected:
                raise DeviceNotConnectedError(f"{self} is not connected")
            latest_ts_ns = self._latest_landmark_ts_ns
            action = self._cached_action
            background_error = self._stream.background_error

        if latest_ts_ns is None or action is None:
            raise RuntimeError("Quest 3 connection has no calibrated landmark action")

        age_ns = time.monotonic_ns() - latest_ts_ns
        if age_ns > int(self.config.landmark_stale_threshold_s * 1e9):
            stale_error = RuntimeError("Latest Quest 3 landmarks are stale")
            if background_error is not None:
                raise stale_error from background_error
            raise stale_error
        if background_error is not None:
            raise RuntimeError("Quest 3 input failed") from background_error
        return action.copy()

    def send_feedback(self, feedback: Mapping[str, Any]) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        if feedback:
            raise ValueError("Quest3Revo2 feedback must be an empty mapping")

    def _stop_stream(self, expected_generation: int) -> None:
        self._stream.stop(expected_generation)

    def _clear_disconnected_state(self, expected_generation: int) -> None:
        if expected_generation != self._stream.generation:
            return
        self._connected = False
        self._calibrator.reset()
        self._last_landmark_ts_ns = None
        self._latest_landmark_ts_ns = None
        self._cached_action = None
        self._stream.clear(expected_generation)

    def disconnect(self) -> None:
        with self._condition:
            generation = self._stream.generation
            if self._stream.thread is not None and not self._connected:
                self._stream.request_cancel(generation)
        self._stop_stream(generation)
        with self._condition:
            self._clear_disconnected_state(generation)
