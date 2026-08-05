"""Single-owner Quest 3 teleoperator for a borrowed Franka + Revo 2 robot."""

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from numbers import Integral, Real
from typing import Any

import numpy as np
from hand_tracking_sdk import (
    HandFilter,
    HandFrame,
    HandLandmarks,
    HandSide,
    TransportDisconnectedError,
    WristPose,
)

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.franka_fer.franka_fer import (
    ACTION_FIELDS as ARM_ACTION_FIELDS,
    FR3_LOWER_LIMITS,
    FR3_UPPER_LIMITS,
)
from lerobot.robots.franka_revo2.franka_revo2 import (
    ARM_PREFIX,
    HAND_PREFIX,
    FrankaRevo2Robot,
)
from lerobot.robots.revo2_urdf.model import (
    ACTIVE_JOINTS,
    PUBLIC_ACTION_FIELDS,
    PUBLIC_TO_URDF_JOINT,
)
from lerobot.teleoperators.quest3_revo2._stream import (
    _append_exception_cause,
    _QuestFrameStream,
    _ReadTimeoutPolicy,
)
from lerobot.teleoperators.quest3_revo2.calibration import OpenHandCalibrator
from lerobot.teleoperators.quest3_revo2.filtering import ExponentialMovingAverage
from lerobot.teleoperators.quest3_revo2.retargeting import (
    calibration_quantities,
    retarget,
)

from ..teleoperator import (
    RobotAwareTeleoperator,
    TeleoperationExitRequested,
    Teleoperator,
)
from .config_quest3_franka_revo2 import Quest3FrankaRevo2Config
from .geometry import (
    QuestRelativePoseMapper,
    WristSample,
    normalize_wrist_pose,
    wrist_pose_distance,
)
from .ik import WeightedIKAdapter
from .pause_input import PauseKeySource, TerminalPauseKeySource
from .profile import ValidatedProfileObservation, validate_profile_observation
from .timing import (
    Freshness,
    TimestampInvariantError,
    freshness,
)

_ACTION_FIELDS = tuple(
    [*(f"{ARM_PREFIX}{field}" for field in ARM_ACTION_FIELDS)]
    + [*(f"{HAND_PREFIX}{field}" for field in PUBLIC_ACTION_FIELDS)]
)
PAUSE_POLL_INTERVAL_S = 0.05


class _Mode(Enum):
    UNREADY = auto()
    ACTIVE = auto()
    PAUSED_RECONNECT = auto()


class _PauseRequestedError(Exception):
    def __init__(self, transport_error: TransportDisconnectedError) -> None:
        super().__init__("Quest stream peer disconnected")
        self.transport_error = transport_error


@dataclass(frozen=True)
class RightFrameDelta:
    frame: HandFrame
    new_wrist: bool
    new_landmarks: bool
    wrist_ts_ns: int
    landmarks_ts_ns: int


@dataclass(frozen=True)
class _MeasuredArmState:
    arm: tuple[float, ...]
    profile: ValidatedProfileObservation


@dataclass(frozen=True)
class _MeasuredState:
    arm: tuple[float, ...]
    hand: dict[str, float]
    action: dict[str, float]
    profile: ValidatedProfileObservation


def _receive_timestamp(value: Any, *, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer nanosecond timestamp")
    timestamp = int(value)
    if timestamp < 0:
        raise TimestampInvariantError(f"{name} must be nonnegative")
    return timestamp


def _freeze_frame(frame: HandFrame) -> HandFrame:
    wrist = frame.wrist
    return HandFrame(
        side=frame.side,
        frame_id=str(frame.frame_id),
        wrist=WristPose(
            float(wrist.x),
            float(wrist.y),
            float(wrist.z),
            float(wrist.qx),
            float(wrist.qy),
            float(wrist.qz),
            float(wrist.qw),
        ),
        landmarks=HandLandmarks(
            points=tuple(tuple(float(component) for component in point) for point in frame.landmarks.points)
        ),
        sequence_id=int(frame.sequence_id),
        recv_ts_ns=int(frame.recv_ts_ns),
        recv_time_unix_ns=frame.recv_time_unix_ns,
        source_ts_ns=frame.source_ts_ns,
        wrist_recv_ts_ns=int(frame.wrist_recv_ts_ns),
        landmarks_recv_ts_ns=int(frame.landmarks_recv_ts_ns),
        source_frame_seq=frame.source_frame_seq,
    )


class Quest3FrankaRevo2(Teleoperator, RobotAwareTeleoperator):
    """Own one RIGHT-hand Quest stream and borrow one connected composite Robot."""

    config_class = Quest3FrankaRevo2Config
    name = "quest3_franka_revo2"

    def __init__(
        self,
        config: Quest3FrankaRevo2Config,
        *,
        _stream_factory: Callable[[Callable[[HandFrame], None]], Any] | None = None,
        _ik_adapter_factory: Callable[[], Any] | None = None,
        _pause_key_source_factory: Callable[[], PauseKeySource] = TerminalPauseKeySource,
        _monotonic_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.config = config
        self.id = config.id
        self.calibration: dict[str, Any] = {}
        self._monotonic_ns = _monotonic_ns
        self._pause_key_source_factory = _pause_key_source_factory
        self._ik_adapter = WeightedIKAdapter() if _ik_adapter_factory is None else _ik_adapter_factory()
        if _stream_factory is None:
            self._stream = _QuestFrameStream(
                host=self.config.host,
                port=self.config.port,
                connect_timeout_s=self.config.connect_calibration_timeout_s,
                read_timeout_s=self.config.component_stale_threshold_s,
                hand_filter=HandFilter.RIGHT,
                on_frame=self._process_frame,
                thread_name="quest3-franka-revo2-input",
                read_timeout_policy=_ReadTimeoutPolicy.CONTINUE,
            )
        else:
            self._stream = _stream_factory(self._process_frame)
        self._condition = self._stream.condition
        self._stream_lifecycle_lock = threading.Lock()
        self._calibrator = OpenHandCalibrator(
            open_hand_flexion_threshold_rad=self.config.calibration_open_threshold_rad,
            calibration_std_threshold_rad=self.config.calibration_std_threshold_rad,
            min_new_landmark_frames=self.config.min_new_landmark_frames,
            min_stable_calibration_duration_s=self.config.min_stable_calibration_duration_s,
        )
        self._wrist_mapper = QuestRelativePoseMapper()
        self._hand_ema = ExponentialMovingAverage(self.config.hand_ema_alpha)

        self._connected = False
        self._stream_generation: int | None = None
        self._connect_cancelled_generation: int | None = None
        self._robot = None
        self._arm = None
        self._hand = None
        self._first_measured_action_pending = False
        self._mode = _Mode.UNREADY

        self._last_seen_right_wrist_ts_ns: int | None = None
        self._last_seen_right_landmarks_ts_ns: int | None = None
        self._last_applied_right_wrist_ts_ns: int | None = None
        self._last_applied_right_landmarks_ts_ns: int | None = None
        self._last_applied_wrist: WristSample | None = None
        self._latest_right_wrist_frame: HandFrame | None = None
        self._latest_right_landmarks_frame: HandFrame | None = None
        self._pending_right_deltas: deque[RightFrameDelta] = deque()
        self._sensor_version = 0

        self._calibration_zero: tuple[float, ...] | None = None
        self._callback_terminal_error: Exception | None = None
        self._control_terminal_error: Exception | None = None
        self._active_arm_target: tuple[float, ...] | None = None
        self._active_hand_target: dict[str, float] | None = None
        self._active_action: dict[str, float] | None = None

    def _process_frame(self, frame: HandFrame) -> None:
        with self._condition:
            if self._callback_terminal_error is not None or self._control_terminal_error is not None:
                return
            try:
                if frame.side is not HandSide.RIGHT:
                    raise ValueError("Quest composite accepts only RIGHT hand frames")
                self._process_right_frame_locked(frame)
            except Exception as exc:
                self._callback_terminal_error = exc
                self._condition.notify_all()
                raise

    def _process_right_frame_locked(self, frame: HandFrame) -> None:
        wrist_ts_ns = _receive_timestamp(
            frame.wrist_recv_ts_ns,
            name="right wrist_recv_ts_ns",
        )
        landmarks_ts_ns = _receive_timestamp(
            frame.landmarks_recv_ts_ns,
            name="right landmarks_recv_ts_ns",
        )
        new_wrist = self._classify_component_timestamp(
            wrist_ts_ns,
            self._last_seen_right_wrist_ts_ns,
            name="right wrist receive timestamp",
        )
        new_landmarks = self._classify_component_timestamp(
            landmarks_ts_ns,
            self._last_seen_right_landmarks_ts_ns,
            name="right landmarks receive timestamp",
        )
        if not new_wrist and not new_landmarks:
            return

        if new_wrist:
            normalize_wrist_pose(frame.wrist)
        quantities = calibration_quantities(frame) if new_landmarks else None
        frozen = _freeze_frame(frame)
        next_zero = self._calibration_zero
        if new_landmarks and self._mode is _Mode.UNREADY and next_zero is None and quantities is not None:
            next_zero = self._calibrator.update(quantities, landmarks_ts_ns)

        if new_wrist:
            self._last_seen_right_wrist_ts_ns = wrist_ts_ns
            self._latest_right_wrist_frame = frozen
        if new_landmarks:
            self._last_seen_right_landmarks_ts_ns = landmarks_ts_ns
            self._latest_right_landmarks_frame = frozen
        self._calibration_zero = next_zero
        if self._mode is _Mode.ACTIVE:
            self._pending_right_deltas.append(
                RightFrameDelta(
                    frame=frozen,
                    new_wrist=new_wrist,
                    new_landmarks=new_landmarks,
                    wrist_ts_ns=wrist_ts_ns,
                    landmarks_ts_ns=landmarks_ts_ns,
                )
            )
        self._sensor_version += 1
        self._condition.notify_all()

    @staticmethod
    def _classify_component_timestamp(
        current: int,
        previous: int | None,
        *,
        name: str,
    ) -> bool:
        if previous is None:
            return True
        if current < previous:
            raise TimestampInvariantError(f"{name} regression")
        return current > previous

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(_ACTION_FIELDS, float)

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
            return self._connected and self._calibration_zero is not None

    def bind_robot(self, robot: Any) -> None:
        with self._condition:
            if self._mode is not _Mode.UNREADY or self._stream.thread is not None or self._robot is not None:
                raise DeviceAlreadyConnectedError(f"{self} already has a Robot binding or running stream")
            self._validate_candidate_robot(robot)
            self._robot = robot
            self._arm = robot.arm
            self._hand = robot.hand

    def connect(self, calibrate: bool = True) -> None:
        if not calibrate:
            raise ValueError(
                "Quest3FrankaRevo2 rejects calibrate=False; every connection needs fresh references"
            )
        with self._condition:
            if self._connected or self._stream.thread is not None:
                raise DeviceAlreadyConnectedError(f"{self} already connected")
            self._require_binding_locked()
            self._reset_session_locked()
            self._connect_cancelled_generation = None

        generation: int | None = None
        try:
            deadline_ns = self._monotonic_ns() + int(self.config.connect_calibration_timeout_s * 1e9)
            generation = self._stream.start()
            with self._condition:
                self._stream_generation = generation
                self._condition.notify_all()
            self._connect_reference_loop(generation, deadline_ns)
        except BaseException as operation_error:
            cleanup_generation = self._stream.generation if generation is None else generation
            try:
                self._stream.stop(cleanup_generation)
                self._stream.clear(cleanup_generation)
            except BaseException as cleanup_error:
                if cleanup_error is not operation_error:
                    _append_exception_cause(cleanup_error, operation_error)
                raise cleanup_error
            with self._condition:
                if cleanup_generation == self._stream.generation:
                    self._clear_owned_state_locked(clear_binding=True)
                    if self._connect_cancelled_generation == cleanup_generation:
                        self._connect_cancelled_generation = None
            raise

    def calibrate(self) -> None:
        with self._condition:
            if not self._connected:
                raise DeviceNotConnectedError(f"{self} is not connected")
            if self._calibration_zero is None:
                raise RuntimeError("Quest 3 startup open-hand calibration has not completed")

    def configure(self) -> None:
        """The composite teleoperator has no separate device configuration."""

    def get_action(self) -> dict[str, Any]:
        try:
            with self._condition:
                self._require_control_session_locked()
                now_ns = self._monotonic_ns()
                statuses = self._common_safety_locked(now_ns)
                if self._mode is not _Mode.ACTIVE:
                    raise RuntimeError(f"invalid composite control mode: {self._mode.name}")
                if statuses["right_wrist"] is Freshness.STALE:
                    error = RuntimeError("active right wrist is stale")
                    self._control_terminal_error = error
                    raise error
                if statuses["right_landmarks"] is Freshness.STALE:
                    error = RuntimeError("active right landmarks are stale")
                    self._control_terminal_error = error
                    raise error
                if self._first_measured_action_pending:
                    self._first_measured_action_pending = False
                    return self._require_active_action_locked().copy()
                if not self._pending_right_deltas:
                    return self._require_active_action_locked().copy()
                snapshot = self._snapshot_active_batch_locked()

            return self._process_active_batch(snapshot)
        except _PauseRequestedError as pause_request:
            return self._run_paused_reconnect(pause_request.transport_error)

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        with self._condition:
            if not self._connected:
                raise DeviceNotConnectedError(f"{self} is not connected")
        if feedback:
            raise ValueError("Quest3FrankaRevo2 feedback must be an empty mapping")

    def disconnect(self) -> None:
        with self._stream_lifecycle_lock:
            with self._condition:
                if self._stream.thread is None and not self._connected and self._stream_generation is None:
                    if self._robot is not None:
                        self._clear_owned_state_locked(clear_binding=True)
                    return
                generation = (
                    self._stream.generation if self._stream_generation is None else self._stream_generation
                )
                if self._stream.thread is not None and not self._connected:
                    self._connect_cancelled_generation = generation
                    self._stream.request_cancel(generation)
            self._stream.stop(generation)
            self._stream.clear(generation)
            with self._condition:
                if generation == self._stream.generation:
                    self._clear_owned_state_locked(clear_binding=True)

    @staticmethod
    def _validate_candidate_robot(robot: Any) -> None:
        if not isinstance(robot, FrankaRevo2Robot):
            raise TypeError("Quest3FrankaRevo2 requires an exact FrankaRevo2Robot")
        if not robot.arm.is_connected or not robot.hand.is_connected:
            raise DeviceNotConnectedError("Quest3FrankaRevo2 requires both borrowed Robot children connected")
        if tuple(robot.action_features) != _ACTION_FIELDS:
            raise ValueError("FrankaRevo2Robot action schema does not match the exact composite schema")

    def _require_binding_locked(self) -> None:
        robot = self._robot
        arm = self._arm
        hand = self._hand
        if robot is None or arm is None or hand is None:
            raise DeviceNotConnectedError("Quest3FrankaRevo2 has no bound FrankaRevo2Robot")
        if not isinstance(robot, FrankaRevo2Robot) or robot.arm is not arm or robot.hand is not hand:
            raise RuntimeError("borrowed FrankaRevo2Robot identities changed")
        if not arm.is_connected or not hand.is_connected:
            raise DeviceNotConnectedError("Quest3FrankaRevo2 requires both borrowed Robot children connected")
        if tuple(robot.action_features) != _ACTION_FIELDS:
            raise RuntimeError("borrowed FrankaRevo2Robot action schema changed")

    def _require_control_session_locked(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        self._require_binding_locked()
        if self._stream_generation != self._stream.generation:
            raise RuntimeError("Quest 3 stream generation changed during session")

    def _reset_session_locked(self) -> None:
        self._connected = False
        self._stream_generation = None
        self._first_measured_action_pending = False
        self._mode = _Mode.UNREADY
        self._last_seen_right_wrist_ts_ns = None
        self._last_seen_right_landmarks_ts_ns = None
        self._last_applied_right_wrist_ts_ns = None
        self._last_applied_right_landmarks_ts_ns = None
        self._last_applied_wrist = None
        self._latest_right_wrist_frame = None
        self._latest_right_landmarks_frame = None
        self._pending_right_deltas.clear()
        self._sensor_version = 0
        self._calibrator.reset()
        self._calibration_zero = None
        self._callback_terminal_error = None
        self._control_terminal_error = None
        self._wrist_mapper.reset()
        self._active_arm_target = None
        self._active_hand_target = None
        self._active_action = None

    def _clear_owned_state_locked(self, *, clear_binding: bool) -> None:
        self._reset_session_locked()
        if clear_binding:
            self._robot = None
            self._arm = None
            self._hand = None

    def _connect_reference_loop(self, generation: int, deadline_ns: int) -> None:
        while True:
            with self._condition:
                initial_snapshot = self._wait_for_connect_snapshot_locked(
                    generation,
                    deadline_ns,
                )

            measured = self._read_measured_state()
            candidate_ema = ExponentialMovingAverage(self.config.hand_ema_alpha)
            candidate_ema.seed(measured.hand)

            with self._condition:
                self._raise_connect_terminal_locked(generation)
                self._require_binding_locked()
                if (
                    self._robot is not initial_snapshot["robot"]
                    or self._arm is not initial_snapshot["arm"]
                    or self._hand is not initial_snapshot["hand"]
                ):
                    raise RuntimeError("borrowed FrankaRevo2Robot identities changed during connect")
                now_ns = self._monotonic_ns()
                if now_ns >= deadline_ns:
                    raise TimeoutError("Quest 3 composite reference deadline expired")
                if not self._connect_inputs_ready_locked(now_ns):
                    continue
                snapshot = self._connect_snapshot_locked()
                candidate_mapper = QuestRelativePoseMapper()
                candidate_mapper.set_reference(
                    snapshot["right_wrist_frame"].wrist,
                    measured.profile.O_T_H,
                )

                self._wrist_mapper = candidate_mapper
                self._hand_ema = candidate_ema
                self._active_arm_target = measured.arm
                self._active_hand_target = measured.hand.copy()
                self._active_action = measured.action.copy()
                self._last_applied_right_wrist_ts_ns = snapshot["right_wrist_ts_ns"]
                self._last_applied_right_landmarks_ts_ns = snapshot["right_landmarks_ts_ns"]
                self._last_applied_wrist = normalize_wrist_pose(snapshot["right_wrist_frame"].wrist)
                self._pending_right_deltas.clear()
                self._first_measured_action_pending = True
                self._mode = _Mode.ACTIVE
                self._connected = True
                return

    def _wait_for_connect_snapshot_locked(
        self,
        generation: int,
        deadline_ns: int,
    ) -> dict[str, Any]:
        while True:
            self._raise_connect_terminal_locked(generation)
            self._require_binding_locked()
            now_ns = self._monotonic_ns()
            if now_ns >= deadline_ns:
                raise TimeoutError("Quest 3 composite reference deadline expired")
            if self._connect_inputs_ready_locked(now_ns):
                return self._connect_snapshot_locked()
            remaining_s = (deadline_ns - now_ns) / 1e9
            self._condition.wait(remaining_s)

    def _connect_snapshot_locked(self) -> dict[str, Any]:
        return {
            "right_wrist_frame": self._latest_right_wrist_frame,
            "right_landmarks_frame": self._latest_right_landmarks_frame,
            "right_wrist_ts_ns": self._last_seen_right_wrist_ts_ns,
            "right_landmarks_ts_ns": self._last_seen_right_landmarks_ts_ns,
            "calibration_zero": self._calibration_zero,
            "robot": self._robot,
            "arm": self._arm,
            "hand": self._hand,
        }

    def _raise_connect_terminal_locked(self, generation: int) -> None:
        if self._callback_terminal_error is not None:
            raise RuntimeError(
                "Quest 3 composite callback failed during connect"
            ) from self._callback_terminal_error
        if self._stream.background_error is not None:
            raise RuntimeError(
                "Quest 3 composite input failed during connect"
            ) from self._stream.background_error
        if self._connect_cancelled_generation == generation:
            raise RuntimeError("Quest 3 composite connect was cancelled")
        if generation != self._stream.generation:
            raise RuntimeError("Quest 3 stream generation changed during connect")
        if self._stream.cancelled:
            raise RuntimeError("Quest 3 composite connect was cancelled")

    def _connect_inputs_ready_locked(self, now_ns: int) -> bool:
        if (
            self._calibration_zero is None
            or self._latest_right_wrist_frame is None
            or self._latest_right_landmarks_frame is None
            or self._last_seen_right_wrist_ts_ns is None
            or self._last_seen_right_landmarks_ts_ns is None
        ):
            return False
        return all(
            freshness(now_ns=now_ns, recv_ts_ns=timestamp) is Freshness.FRESH
            for timestamp in (
                self._last_seen_right_wrist_ts_ns,
                self._last_seen_right_landmarks_ts_ns,
            )
        )

    def _read_measured_state(self) -> _MeasuredState:
        with self._condition:
            self._require_binding_locked()
            robot = self._robot
        observation = robot.get_observation()
        measured = self._validate_measured_observation(observation)
        self._ik_adapter.validate_measured_fk(
            measured.arm,
            measured.profile.O_T_EE,
            measured.profile.F_T_EE,
        )
        return measured

    def _read_measured_arm_state(self) -> _MeasuredArmState:
        with self._condition:
            self._require_binding_locked()
            arm = self._arm
        observation = arm.get_observation()
        if not isinstance(observation, Mapping):
            raise TypeError("Franka Robot observation must be a mapping")
        composite_observation = {f"{ARM_PREFIX}{field}": value for field, value in observation.items()}
        measured = self._validate_measured_arm_observation(composite_observation)
        self._ik_adapter.validate_measured_fk(
            measured.arm,
            measured.profile.O_T_EE,
            measured.profile.F_T_EE,
        )
        return measured

    def _validate_measured_observation(
        self,
        observation: Mapping[str, Any],
    ) -> _MeasuredState:
        if not isinstance(observation, Mapping):
            raise TypeError("composite Robot observation must be a mapping")
        measured_arm = self._validate_measured_arm_observation(observation)
        action = {
            f"{ARM_PREFIX}{field}": value
            for field, value in zip(ARM_ACTION_FIELDS, measured_arm.arm, strict=True)
        }
        hand: dict[str, float] = {}
        for field in PUBLIC_ACTION_FIELDS:
            composite_field = f"{HAND_PREFIX}{field}"
            numeric = self._measured_number(observation, composite_field)
            lower, upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits
            if numeric < lower or numeric > upper:
                raise ValueError(f"{composite_field} exceeds a Revo 2 active-joint limit")
            hand[field] = numeric
            action[composite_field] = numeric
        return _MeasuredState(
            arm=measured_arm.arm,
            hand=hand,
            action=action,
            profile=measured_arm.profile,
        )

    def _validate_measured_arm_observation(
        self,
        observation: Mapping[str, Any],
    ) -> _MeasuredArmState:
        arm: list[float] = []
        for index, field in enumerate(ARM_ACTION_FIELDS):
            composite_field = f"{ARM_PREFIX}{field}"
            numeric = self._measured_number(observation, composite_field)
            if numeric < FR3_LOWER_LIMITS[index] or numeric > FR3_UPPER_LIMITS[index]:
                raise ValueError(f"{composite_field} exceeds an FR3 hard joint limit")
            arm.append(numeric)
        profile = validate_profile_observation(
            observation,
            self.config.desk_profile_path,
        )
        return _MeasuredArmState(
            arm=tuple(arm),
            profile=profile,
        )

    @staticmethod
    def _measured_number(
        observation: Mapping[str, Any],
        field: str,
    ) -> float:
        if field not in observation:
            raise ValueError(f"composite Robot observation is missing {field}")
        value = observation[field]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{field} must be a real number, not bool")
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"{field} must be finite")
        return numeric

    def _raise_stream_terminal_locked(self, message: str) -> None:
        error = self._callback_terminal_error
        if error is None:
            error = self._stream.background_error
        if error is not None:
            if isinstance(error, TransportDisconnectedError):
                if self._mode is _Mode.ACTIVE:
                    raise _PauseRequestedError(error)
                if self._mode is _Mode.PAUSED_RECONNECT:
                    raise _PauseRequestedError(error)
            raise RuntimeError(message) from error

    def _clear_reconnect_generation_locked(self) -> None:
        self._last_seen_right_wrist_ts_ns = None
        self._last_seen_right_landmarks_ts_ns = None
        self._latest_right_wrist_frame = None
        self._latest_right_landmarks_frame = None
        self._pending_right_deltas.clear()
        self._sensor_version = 0
        self._callback_terminal_error = None

    def _replace_paused_stream(self, ended_generation: int) -> int:
        with self._stream_lifecycle_lock:
            with self._condition:
                self._require_control_session_locked()
                if self._mode is not _Mode.PAUSED_RECONNECT:
                    raise RuntimeError("Quest stream replacement requires paused reconnect mode")
                if self._stream_generation != ended_generation:
                    raise RuntimeError("paused Quest stream generation changed before replacement")

            self._stream.stop(ended_generation)
            self._stream.clear(ended_generation)
            with self._condition:
                self._clear_reconnect_generation_locked()

            try:
                generation = self._stream.start()
            except BaseException as start_error:
                actual_generation = self._stream.generation
                with self._condition:
                    self._stream_generation = actual_generation
                try:
                    self._stream.stop(actual_generation)
                    self._stream.clear(actual_generation)
                except BaseException as cleanup_error:
                    if cleanup_error is not start_error:
                        _append_exception_cause(cleanup_error, start_error)
                    raise cleanup_error
                with self._condition:
                    if actual_generation == self._stream.generation:
                        self._clear_owned_state_locked(clear_binding=True)
                raise

            with self._condition:
                self._stream_generation = generation
            return generation

    def _run_paused_reconnect(
        self,
        initial_error: TransportDisconnectedError,
    ) -> dict[str, float]:
        with self._condition:
            self._require_control_session_locked()
            if self._last_applied_wrist is None:
                error = RuntimeError("paused Quest reconnect has no committed wrist pose")
                self._control_terminal_error = error
                raise error
            self._mode = _Mode.PAUSED_RECONNECT
            ended_generation = self._stream_generation
            if ended_generation is None:
                raise RuntimeError("paused Quest reconnect has no stream generation")

        pause_key_source = self._pause_key_source_factory()
        try:
            pause_key_source.open()
            generation = self._replace_paused_stream(ended_generation)
            while True:
                if pause_key_source.poll_quit():
                    raise TeleoperationExitRequested(
                        "operator requested exit while Quest stream was paused"
                    ) from initial_error

                repeated_disconnect = False
                candidate = None
                with self._condition:
                    self._require_control_session_locked()
                    try:
                        self._raise_stream_terminal_locked("Quest 3 composite input failed while paused")
                    except _PauseRequestedError:
                        repeated_disconnect = True
                    if not repeated_disconnect:
                        candidate = self._reconnect_candidate_locked(self._monotonic_ns())
                        if candidate is None:
                            self._condition.wait(PAUSE_POLL_INTERVAL_S)
                if repeated_disconnect:
                    generation = self._replace_paused_stream(generation)
                    continue
                if candidate is None:
                    continue

                try:
                    measured = self._read_measured_state()
                    candidate_mapper = QuestRelativePoseMapper()
                    candidate_mapper.set_reference(
                        candidate["right_wrist_frame"].wrist,
                        measured.profile.O_T_H,
                    )
                    candidate_wrist = normalize_wrist_pose(candidate["right_wrist_frame"].wrist)
                    candidate_ema = ExponentialMovingAverage(self.config.hand_ema_alpha)
                    candidate_ema.seed(measured.hand)
                except Exception as operation_error:
                    try:
                        self._raise_local_operation(operation_error)
                    except _PauseRequestedError:
                        generation = self._replace_paused_stream(generation)
                        continue
                if pause_key_source.poll_quit():
                    raise TeleoperationExitRequested(
                        "operator requested exit while Quest stream was paused"
                    ) from initial_error

                with self._condition:
                    self._require_control_session_locked()
                    try:
                        self._raise_stream_terminal_locked("Quest 3 composite input failed while paused")
                    except _PauseRequestedError:
                        repeated_disconnect = True
                    if not repeated_disconnect:
                        if self._mode is not _Mode.PAUSED_RECONNECT:
                            raise RuntimeError("composite mode changed during paused reconnect")
                        if self._stream_generation != generation:
                            raise RuntimeError("paused Quest stream generation changed during rebind")
                        if candidate["stream_generation"] != generation:
                            raise RuntimeError("paused Quest candidate came from another generation")
                        if (
                            self._robot is not candidate["robot"]
                            or self._arm is not candidate["arm"]
                            or self._hand is not candidate["hand"]
                        ):
                            raise RuntimeError(
                                "borrowed FrankaRevo2Robot identities changed during paused reconnect"
                            )
                        latest = self._reconnect_candidate_locked(self._monotonic_ns())
                        if latest is None or latest["sensor_version"] != candidate["sensor_version"]:
                            continue

                        self._wrist_mapper = candidate_mapper
                        self._hand_ema = candidate_ema
                        self._active_arm_target = measured.arm
                        self._active_hand_target = measured.hand.copy()
                        self._active_action = measured.action.copy()
                        self._last_applied_right_wrist_ts_ns = candidate["right_wrist_ts_ns"]
                        self._last_applied_right_landmarks_ts_ns = candidate["right_landmarks_ts_ns"]
                        self._last_applied_wrist = candidate_wrist
                        self._pending_right_deltas.clear()
                        self._first_measured_action_pending = False
                        self._mode = _Mode.ACTIVE
                        return measured.action.copy()
                if repeated_disconnect:
                    generation = self._replace_paused_stream(generation)
        finally:
            pause_key_source.close()

    def _reconnect_candidate_locked(self, now_ns: int) -> Mapping[str, Any] | None:
        if (
            self._last_applied_wrist is None
            or self._latest_right_wrist_frame is None
            or self._latest_right_landmarks_frame is None
            or self._last_seen_right_wrist_ts_ns is None
            or self._last_seen_right_landmarks_ts_ns is None
        ):
            return None
        if any(
            freshness(now_ns=now_ns, recv_ts_ns=timestamp) is not Freshness.FRESH
            for timestamp in (
                self._last_seen_right_wrist_ts_ns,
                self._last_seen_right_landmarks_ts_ns,
            )
        ):
            return None
        position_distance, rotation_distance = wrist_pose_distance(
            self._last_applied_wrist,
            self._latest_right_wrist_frame.wrist,
        )
        if (
            position_distance > self.config.resume_position_tolerance_m
            or rotation_distance > self.config.resume_rotation_tolerance_rad
        ):
            return None
        return {
            "right_wrist_frame": self._latest_right_wrist_frame,
            "right_landmarks_frame": self._latest_right_landmarks_frame,
            "right_wrist_ts_ns": self._last_seen_right_wrist_ts_ns,
            "right_landmarks_ts_ns": self._last_seen_right_landmarks_ts_ns,
            "sensor_version": self._sensor_version,
            "stream_generation": self._stream_generation,
            "robot": self._robot,
            "arm": self._arm,
            "hand": self._hand,
        }

    def _require_active_action_locked(self) -> dict[str, float]:
        if self._active_action is None:
            raise RuntimeError("composite session has no committed active action")
        return self._active_action

    def _common_safety_locked(self, now_ns: int) -> dict[str, Freshness]:
        if self._control_terminal_error is not None:
            raise self._control_terminal_error
        self._raise_stream_terminal_locked("Quest 3 composite input failed")
        timestamps = {
            "right_wrist": self._last_seen_right_wrist_ts_ns,
            "right_landmarks": self._last_seen_right_landmarks_ts_ns,
        }
        statuses: dict[str, Freshness] = {}
        try:
            for name, timestamp in timestamps.items():
                if timestamp is None:
                    raise RuntimeError(f"missing {name.replace('_', ' ')} receive timestamp")
                statuses[name] = freshness(
                    now_ns=now_ns,
                    recv_ts_ns=timestamp,
                )
        except Exception as exc:
            self._control_terminal_error = exc
            raise
        return statuses

    def _snapshot_active_batch_locked(self) -> dict[str, Any]:
        return {
            "prefix": tuple(self._pending_right_deltas),
            "mapper": self._wrist_mapper,
            "ema": self._hand_ema,
            "calibration_zero": self._calibration_zero,
            "arm_target": self._active_arm_target,
            "hand_target": (None if self._active_hand_target is None else self._active_hand_target.copy()),
            "applied_wrist_ts_ns": self._last_applied_right_wrist_ts_ns,
            "applied_landmarks_ts_ns": self._last_applied_right_landmarks_ts_ns,
            "applied_wrist": self._last_applied_wrist,
        }

    def _process_active_batch(
        self,
        snapshot: Mapping[str, Any],
    ) -> dict[str, float]:
        prefix = snapshot["prefix"]
        mapper = snapshot["mapper"]
        ema = snapshot["ema"]
        calibration_zero = snapshot["calibration_zero"]
        staged_arm = snapshot["arm_target"]
        staged_hand = snapshot["hand_target"]
        applied_wrist_ts_ns = snapshot["applied_wrist_ts_ns"]
        applied_landmarks_ts_ns = snapshot["applied_landmarks_ts_ns"]
        applied_wrist = snapshot["applied_wrist"]
        if not prefix or staged_arm is None or staged_hand is None or applied_wrist is None:
            error = RuntimeError("active batch snapshot is incomplete")
            self._raise_local_operation(error)
        if calibration_zero is None:
            error = RuntimeError("active batch has no calibration zero")
            self._raise_local_operation(error)

        final_wrist_target: np.ndarray | None = None
        try:
            for delta in prefix:
                if delta.new_wrist:
                    mapped = mapper.update(delta.frame.wrist)
                    if mapped.jump_detected:
                        raise RuntimeError("Quest wrist jump detected")
                    if mapped.target is None:
                        raise RuntimeError("Quest wrist mapper returned no target without a jump")
                    final_wrist_target = mapped.target
                    applied_wrist_ts_ns = delta.wrist_ts_ns
                    applied_wrist = normalize_wrist_pose(delta.frame.wrist)
                if delta.new_landmarks:
                    current_hand = retarget(
                        delta.frame,
                        calibration_zero,
                        thumb_flexion_input_span_rad=self.config.thumb_flexion_input_span_rad,
                        thumb_input_span_rad=self.config.thumb_input_span_rad,
                        finger_flexion_input_span_rad=self.config.finger_flexion_input_span_rad,
                        output_range_scale=self.config.output_range_scale,
                    )
                    staged_hand = ema.update(current_hand)
                    applied_landmarks_ts_ns = delta.landmarks_ts_ns

            if final_wrist_target is not None:
                measured = self._read_measured_arm_state()
                staged_arm = tuple(
                    float(value)
                    for value in self._ik_adapter.solve(
                        final_wrist_target,
                        measured.arm,
                        measured.profile.F_T_EE,
                    )
                )
            staged_action = self._compose_action(staged_arm, staged_hand)
        except _PauseRequestedError:
            raise
        except Exception as operation_error:
            self._raise_local_operation(operation_error)

        with self._condition:
            self._require_control_session_locked()
            now_ns = self._monotonic_ns()
            statuses = self._common_safety_locked(now_ns)
            if self._mode is not _Mode.ACTIVE:
                raise RuntimeError("composite mode changed during active batch")
            if statuses["right_wrist"] is Freshness.STALE:
                error = RuntimeError("active right wrist is stale")
                self._control_terminal_error = error
                raise error
            if statuses["right_landmarks"] is Freshness.STALE:
                error = RuntimeError("active right landmarks are stale")
                self._control_terminal_error = error
                raise error
            current = tuple(self._pending_right_deltas)
            if len(current) < len(prefix) or any(
                current[index] is not delta for index, delta in enumerate(prefix)
            ):
                error = RuntimeError("active right-delta prefix changed during transaction")
                self._control_terminal_error = error
                raise error
            self._active_arm_target = tuple(staged_arm)
            self._active_hand_target = dict(staged_hand)
            self._active_action = staged_action.copy()
            self._last_applied_right_wrist_ts_ns = applied_wrist_ts_ns
            self._last_applied_right_landmarks_ts_ns = applied_landmarks_ts_ns
            self._last_applied_wrist = applied_wrist
            for _ in prefix:
                self._pending_right_deltas.popleft()
            return staged_action.copy()

    def _raise_local_operation(self, operation_error: Exception) -> None:
        with self._condition:
            if self._control_terminal_error is not None:
                raise self._control_terminal_error
            self._raise_stream_terminal_locked("Quest 3 composite input failed")
            self._control_terminal_error = operation_error
            self._condition.notify_all()
        raise operation_error

    @staticmethod
    def _compose_action(
        arm: Sequence[float],
        hand: Mapping[str, float],
    ) -> dict[str, float]:
        return {
            **{
                f"{ARM_PREFIX}{field}": float(value)
                for field, value in zip(ARM_ACTION_FIELDS, arm, strict=True)
            },
            **{f"{HAND_PREFIX}{field}": float(hand[field]) for field in PUBLIC_ACTION_FIELDS},
        }
