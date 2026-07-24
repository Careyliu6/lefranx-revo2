"""Strict Quest 3 TCP input and startup-calibrated Revo 2 teleoperator."""

import socket
import statistics
import threading
import time
from collections.abc import Iterator, Mapping
from typing import Any

from hand_tracking_sdk import (
    ErrorPolicy,
    HandFilter,
    HandFrame,
    HTSClient,
    HTSClientConfig,
    StreamOutput,
    TCPServerConfig,
    TCPServerLineReceiver,
    TransportClosedError,
    TransportDisconnectedError,
    TransportMode,
)

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS

from ..teleoperator import Teleoperator
from .config_quest3_revo2 import Quest3Revo2Config
from .filtering import ExponentialMovingAverage
from .retargeting import calibration_quantities, retarget

_FLEXION_QUANTITY_INDICES = (0, 2, 3, 4, 5)


class _StrictTCPServerLineReceiver(TCPServerLineReceiver):
    """Treat only empty pre-telemetry disconnects as transient."""

    def __init__(self, config: TCPServerConfig) -> None:
        super().__init__(config)
        self._cancel_requested = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._recv_had_disconnect = False
        self._recv_had_partial_disconnect = False

    def iter_lines(self) -> Iterator[str]:
        telemetry_started = False
        while not self._cancel_requested.is_set():
            self._recv_had_disconnect = False
            self._recv_had_partial_disconnect = False
            try:
                line = self.recv_line()
            except TransportDisconnectedError:
                if telemetry_started or self._recv_had_partial_disconnect:
                    raise
                continue
            if self._recv_had_partial_disconnect:
                raise TransportDisconnectedError("TCP client disconnected with incomplete data.")
            if telemetry_started and self._recv_had_disconnect:
                raise TransportDisconnectedError("TCP client disconnected.")
            if self._cancel_requested.is_set():
                return
            telemetry_started = True
            yield line

    def _drain_ready_client(self, client_socket: socket.socket) -> bool:
        disconnected = super()._drain_ready_client(client_socket)
        if disconnected:
            self._recv_had_disconnect = True
        return disconnected

    def _close_client_socket(self, client_socket: socket.socket) -> None:
        self._recv_had_partial_disconnect |= bool(self._client_buffers.get(client_socket))
        super()._close_client_socket(client_socket)

    def cancel_wait(self) -> None:
        """Wake a blocked SDK receive without waiting for its accept timeout."""
        self._cancel_requested.set()
        with self._lifecycle_lock:
            try:
                address = self.local_address
            except TransportClosedError:
                return
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as wake_socket:
                wake_socket.connect(address)
                wake_socket.sendall(b"\n")

    def close(self) -> None:
        with self._lifecycle_lock:
            super().close()


class Quest3Revo2(Teleoperator):
    """Consume right-hand Quest landmarks and produce six Revo 2 joint targets."""

    config_class = Quest3Revo2Config
    name = "quest3_revo2"

    def __init__(self, config: Quest3Revo2Config):
        self.config = config
        self.id = config.id
        self.calibration: dict[str, Any] = {}
        self._condition = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._receiver: _StrictTCPServerLineReceiver | None = None
        self._background_error: Exception | None = None
        self._connection_generation = 0
        self._connection_cancelled = False
        self._connected = False
        self._calibrated = False
        self._zero: tuple[float, ...] | None = None
        self._candidate_quantities: list[tuple[float, ...]] = []
        self._candidate_first_ts_ns: int | None = None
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
            return self._calibrated

    def _prepare_fresh_connection(self) -> int:
        self._connection_generation += 1
        self._stop_event = threading.Event()
        self._background_error = None
        self._connection_cancelled = False
        self._connected = False
        self._calibrated = False
        self._zero = None
        self._candidate_quantities = []
        self._candidate_first_ts_ns = None
        self._last_landmark_ts_ns = None
        self._latest_landmark_ts_ns = None
        self._cached_action = None
        self._ema = ExponentialMovingAverage(self.config.ema_coefficient)
        return self._connection_generation

    def _make_receiver(self) -> _StrictTCPServerLineReceiver:
        return _StrictTCPServerLineReceiver(
            TCPServerConfig(
                host=self.config.host,
                port=self.config.port,
                accept_timeout_s=self.config.connect_calibration_timeout_s,
                read_timeout_s=self.config.landmark_stale_threshold_s,
            )
        )

    def _make_client(self, receiver: _StrictTCPServerLineReceiver) -> HTSClient:
        client_config = HTSClientConfig(
            transport_mode=TransportMode.TCP_SERVER,
            host=self.config.host,
            port=self.config.port,
            timeout_s=self.config.landmark_stale_threshold_s,
            output=StreamOutput.FRAMES,
            hand_filter=HandFilter.RIGHT,
            error_policy=ErrorPolicy.STRICT,
            include_wall_time=False,
        )
        return HTSClient(client_config, receiver_factory=lambda _: receiver)

    def connect(self, calibrate: bool = True) -> None:
        if not calibrate:
            raise ValueError("Quest3Revo2 rejects calibrate=False; every connection needs a fresh zero")

        with self._condition:
            if self._connected or self._thread is not None:
                raise DeviceAlreadyConnectedError(f"{self} already connected")
            generation = self._prepare_fresh_connection()
            receiver = self._make_receiver()
            self._receiver = receiver
            self._thread = threading.Thread(
                target=self._stream_worker,
                args=(self._make_client(receiver),),
                name="quest3-revo2-input",
                daemon=True,
            )
            self._thread.start()

            deadline = time.monotonic() + self.config.connect_calibration_timeout_s
            while (
                not self._calibrated
                and self._background_error is None
                and not self._connection_cancelled
                and generation == self._connection_generation
            ):
                remaining_s = deadline - time.monotonic()
                if remaining_s <= 0.0:
                    break
                self._condition.wait(remaining_s)

            owns_generation = generation == self._connection_generation
            background_error = self._background_error if owns_generation else None
            calibrated = self._calibrated if owns_generation else False
            connection_cancelled = self._connection_cancelled or not owns_generation
            if calibrated and background_error is None and not connection_cancelled:
                self._connected = True
                return

        self._stop_stream(generation)
        with self._condition:
            self._clear_disconnected_state(generation)

        if background_error is not None:
            raise RuntimeError("Quest 3 input failed during connect/calibration") from background_error
        if connection_cancelled:
            raise RuntimeError("Quest 3 connection/calibration cancelled by disconnect")
        timeout = TimeoutError("Fresh open-hand calibration deadline expired")
        raise RuntimeError("Quest 3 connection/calibration timed out") from timeout

    def _stream_worker(self, client: HTSClient) -> None:
        try:
            for event in client.iter_events():
                if self._stop_event.is_set():
                    return
                if isinstance(event, HandFrame):
                    self._process_frame(event)
            if not self._stop_event.is_set():
                raise RuntimeError("Quest 3 input stream ended unexpectedly")
        except Exception as exc:
            if not self._stop_event.is_set():
                with self._condition:
                    if self._background_error is None:
                        self._background_error = exc
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._condition.notify_all()

    def _process_frame(self, frame: HandFrame) -> None:
        landmark_ts_ns = frame.landmarks_recv_ts_ns
        with self._condition:
            if landmark_ts_ns == self._last_landmark_ts_ns:
                return
            self._last_landmark_ts_ns = landmark_ts_ns
            quantities = calibration_quantities(frame)

            if not self._calibrated:
                zero = self._update_calibration(quantities, landmark_ts_ns)
                if zero is None:
                    return
                self._zero = zero
                self._calibrated = True

            if self._zero is None:
                raise RuntimeError("Calibration completed without a six-channel zero")
            current = retarget(
                frame,
                self._zero,
                thumb_input_span_rad=self.config.thumb_input_span_rad,
            )
            self._cached_action = self._ema.update(current)
            self._latest_landmark_ts_ns = landmark_ts_ns
            self._condition.notify_all()

    def _update_calibration(
        self,
        quantities: tuple[float, ...],
        landmark_ts_ns: int,
    ) -> tuple[float, ...] | None:
        if any(
            quantities[index] >= self.config.open_hand_flexion_threshold_rad
            for index in _FLEXION_QUANTITY_INDICES
        ):
            self._candidate_quantities = []
            self._candidate_first_ts_ns = None
            return None

        self._candidate_quantities.append(quantities)
        if self._candidate_first_ts_ns is None:
            self._candidate_first_ts_ns = landmark_ts_ns

        channel_samples = tuple(zip(*self._candidate_quantities, strict=True))
        if any(
            statistics.pstdev(samples) > self.config.calibration_std_threshold_rad
            for samples in channel_samples
        ):
            self._candidate_quantities = [quantities]
            self._candidate_first_ts_ns = landmark_ts_ns
            return None

        elapsed_s = (landmark_ts_ns - self._candidate_first_ts_ns) / 1e9
        if (
            len(self._candidate_quantities) < self.config.min_new_landmark_frames
            or elapsed_s < self.config.min_stable_calibration_duration_s
        ):
            return None

        return tuple(statistics.fmean(samples) for samples in channel_samples)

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
            background_error = self._background_error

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
        with self._condition:
            if expected_generation != self._connection_generation:
                return
            self._stop_event.set()
            receiver = self._receiver
            thread = self._thread
        if receiver is not None:
            receiver.cancel_wait()
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        if receiver is not None:
            receiver.close()
        with self._condition:
            if expected_generation != self._connection_generation:
                return
            if self._receiver is receiver:
                self._receiver = None
            if self._thread is thread:
                self._thread = None

    def _clear_disconnected_state(self, expected_generation: int) -> None:
        if expected_generation != self._connection_generation:
            return
        self._connected = False
        self._calibrated = False
        self._zero = None
        self._candidate_quantities = []
        self._candidate_first_ts_ns = None
        self._last_landmark_ts_ns = None
        self._latest_landmark_ts_ns = None
        self._cached_action = None
        self._background_error = None

    def disconnect(self) -> None:
        with self._condition:
            generation = self._connection_generation
            if self._thread is not None and not self._connected:
                self._connection_cancelled = True
                self._condition.notify_all()
        self._stop_stream(generation)
        with self._condition:
            self._clear_disconnected_state(generation)
