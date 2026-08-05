import math
import threading
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from hand_tracking_sdk import HandFrame, HandSide, WristPose

from lerobot.robots.franka_fer.franka_fer import (
    ACTION_FIELDS as ARM_ACTION_FIELDS,
    TRANSFORM_NAMES,
)
from lerobot.robots.franka_fer.franka_fer_config import HOME_POSITION
from lerobot.robots.franka_revo2.franka_revo2 import (
    ARM_PREFIX,
    HAND_PREFIX,
    FrankaRevo2Robot,
)
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2 import (
    Quest3FrankaRevo2Config,
)


class FakeClock:
    def __init__(self, now_ns: int = 2_000_000_000) -> None:
        self.now_ns = now_ns
        self.calls: list[int] = []

    def __call__(self) -> int:
        self.calls.append(self.now_ns)
        return self.now_ns


class FakePauseKeySource:
    def __init__(self) -> None:
        self.keys: deque[bytes] = deque()
        self.open_calls = 0
        self.close_calls = 0
        self.is_open = False

    def open(self) -> None:
        self.open_calls += 1
        self.is_open = True

    def poll_quit(self) -> bool:
        return bool(self.keys and self.keys.popleft() == b"q")

    def close(self) -> None:
        if self.is_open:
            self.close_calls += 1
            self.is_open = False


class FakeStream:
    def __init__(self, on_frame: Callable[[HandFrame], None]) -> None:
        self.on_frame = on_frame
        self.condition = threading.Condition()
        self.generation = 0
        self.thread: object | None = None
        self.receiver: object | None = None
        self.client: object | None = None
        self.background_error: Exception | None = None
        self.cancelled = False
        self.start_calls = 0
        self.stop_calls: list[int] = []
        self.clear_calls: list[int] = []
        self.cancel_calls: list[int] = []
        self.stop_error: Exception | None = None
        self.start_error: Exception | None = None
        self.start_error_after_generation: Exception | None = None
        self.start_hook: Callable[[], None] | None = None

    def start(self) -> int:
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error
        if self.thread is not None:
            raise RuntimeError("fake stream already running")
        self.generation += 1
        if self.start_error_after_generation is not None:
            self.thread = None
            self.receiver = None
            self.client = None
            self.background_error = None
            self.cancelled = False
            raise self.start_error_after_generation
        self.thread = object()
        self.receiver = object()
        self.client = object()
        self.background_error = None
        self.cancelled = False
        if self.start_hook is not None:
            self.start_hook()
        return self.generation

    def request_cancel(self, expected_generation: int) -> None:
        self.cancel_calls.append(expected_generation)
        if expected_generation == self.generation:
            self.cancelled = True
            with self.condition:
                self.condition.notify_all()

    def stop(self, expected_generation: int) -> None:
        self.stop_calls.append(expected_generation)
        if self.stop_error is not None:
            raise self.stop_error
        if expected_generation == self.generation:
            self.thread = None
            self.receiver = None
            self.client = None

    def clear(self, expected_generation: int) -> None:
        self.clear_calls.append(expected_generation)
        if expected_generation == self.generation:
            self.background_error = None
            self.cancelled = False


class FakeIKAdapter:
    def __init__(self) -> None:
        self.measured_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.solve_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.solution = np.array([0.1, -1.0, 0.2, -2.0, 0.3, 3.0, 0.4])
        self.measured_error: Exception | None = None
        self.solve_error: Exception | None = None
        self.solve_hook: Callable[[int], None] | None = None

    def validate_measured_fk(self, q, o_t_ee, f_t_ee) -> None:
        self.measured_calls.append(
            (
                np.asarray(q, dtype=np.float64).copy(),
                np.asarray(o_t_ee, dtype=np.float64).copy(),
                np.asarray(f_t_ee, dtype=np.float64).copy(),
            )
        )
        if self.measured_error is not None:
            raise self.measured_error

    def solve(self, target, current_q, f_t_ee) -> np.ndarray:
        self.solve_calls.append(
            (
                np.asarray(target, dtype=np.float64).copy(),
                np.asarray(current_q, dtype=np.float64).copy(),
                np.asarray(f_t_ee, dtype=np.float64).copy(),
            )
        )
        if self.solve_hook is not None:
            self.solve_hook(len(self.solve_calls))
        if self.solve_error is not None:
            raise self.solve_error
        return self.solution.copy()


ACTION_FIELDS = tuple(
    [*(f"{ARM_PREFIX}{field}" for field in ARM_ACTION_FIELDS)]
    + [*(f"{HAND_PREFIX}{field}" for field in PUBLIC_ACTION_FIELDS)]
)
MEASURED_ARM = tuple(float(value) for value in HOME_POSITION)
MEASURED_HAND = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
TEST_DESK_PROFILE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "revo2_right_lsr.json"
)


def offset_wrist_pose(
    reference: WristPose,
    *,
    translation_m: float,
    rotation_rad: float,
) -> WristPose:
    """Return a fixture offset along +x and rotated about +x by exact magnitudes."""
    qx, qy, qz, qw = (reference.qx, reference.qy, reference.qz, reference.qw)
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    delta_x = math.sin(rotation_rad / 2.0)
    delta_w = math.cos(rotation_rad / 2.0)
    return WristPose(
        reference.x + translation_m,
        reference.y,
        reference.z,
        delta_w * qx + delta_x * qw,
        delta_w * qy - delta_x * qz,
        delta_w * qz + delta_x * qy,
        delta_w * qw - delta_x * qx,
    )


def profile_f_t_ee() -> np.ndarray:
    return np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.029],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def rigid_o_t_ee(translation=(0.4, -0.1, 0.5)) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, 3] = translation
    return result


def make_arm_observation(
    *,
    q: Sequence[float] = MEASURED_ARM,
    o_t_ee: np.ndarray | None = None,
    f_t_ee: np.ndarray | None = None,
) -> dict[str, Any]:
    observed_f_t_ee = profile_f_t_ee() if f_t_ee is None else np.asarray(f_t_ee)
    observed_o_t_ee = rigid_o_t_ee() if o_t_ee is None else np.asarray(o_t_ee)
    transforms = {
        "O_T_EE": observed_o_t_ee,
        "F_T_EE": observed_f_t_ee,
        "F_T_NE": np.eye(4, dtype=np.float64),
        "NE_T_EE": observed_f_t_ee,
    }
    observation: dict[str, Any] = {
        **{f"joint_{index}.pos": value for index, value in enumerate(q)},
        **{f"joint_{index}.vel": 0.0 for index in range(7)},
        "server.state_seq": 1,
        "server.monotonic_ns": 1,
        "server.mode": "IDLE",
    }
    for name in TRANSFORM_NAMES:
        transform = transforms[name]
        for row in range(4):
            for column in range(4):
                observation[f"{name}.r{row}c{column}"] = float(transform[row, column])
    return observation


def make_hand_observation(
    values: Sequence[float] = MEASURED_HAND,
) -> dict[str, float]:
    return {field: float(value) for field, value in zip(PUBLIC_ACTION_FIELDS, values, strict=True)}


class FakeRobotChild:
    def __init__(
        self,
        *,
        action_fields: Sequence[str],
        observations: Sequence[dict[str, Any]],
    ) -> None:
        self.is_connected = True
        self.action_features = dict.fromkeys(action_fields, float)
        self._observations = list(observations)
        self.observation_calls = 0
        self.observation_hook: Callable[[int], None] | None = None
        self.observation_error: Exception | None = None
        self.connect_calls = 0
        self.home_calls = 0
        self.configure_calls = 0
        self.disconnect_calls = 0

    def get_observation(self) -> dict[str, Any]:
        self.observation_calls += 1
        if self.observation_hook is not None:
            self.observation_hook(self.observation_calls)
        if self.observation_error is not None:
            raise self.observation_error
        index = min(self.observation_calls - 1, len(self._observations) - 1)
        return self._observations[index].copy()

    def connect(self) -> None:
        self.connect_calls += 1

    def home(self) -> None:
        self.home_calls += 1

    def configure(self) -> None:
        self.configure_calls += 1

    def disconnect(self) -> None:
        self.disconnect_calls += 1


def make_robot(
    *,
    arm_observations: Sequence[dict[str, Any]] | None = None,
    hand_observations: Sequence[dict[str, Any]] | None = None,
) -> FrankaRevo2Robot:
    robot = object.__new__(FrankaRevo2Robot)
    robot.id = "fake-composite"
    robot.arm = FakeRobotChild(
        action_fields=ARM_ACTION_FIELDS,
        observations=arm_observations or [make_arm_observation()],
    )
    robot.hand = FakeRobotChild(
        action_fields=PUBLIC_ACTION_FIELDS,
        observations=hand_observations or [make_hand_observation()],
    )
    return robot


def expected_action(
    *,
    arm: Sequence[float] = MEASURED_ARM,
    hand: Sequence[float] = MEASURED_HAND,
) -> dict[str, float]:
    return {
        **{f"{ARM_PREFIX}{field}": float(value) for field, value in zip(ARM_ACTION_FIELDS, arm, strict=True)},
        **{
            f"{HAND_PREFIX}{field}": float(value)
            for field, value in zip(PUBLIC_ACTION_FIELDS, hand, strict=True)
        },
    }


def feed_ready_frames(
    stream: FakeStream,
    *,
    final_right_ts_ns: int = 1_970_000_000,
    wrist: WristPose | None = None,
) -> None:
    from tests.teleoperators.quest3_revo2.conftest import make_open_frame

    first_right_ts_ns = final_right_ts_ns - 19 * 30_000_000
    for index in range(20):
        timestamp = first_right_ts_ns + index * 30_000_000
        stream.on_frame(
            make_open_frame(
                side=HandSide.RIGHT,
                wrist=wrist,
                wrist_recv_ts_ns=timestamp,
                landmarks_recv_ts_ns=timestamp,
            )
        )


def make_composite(
    *,
    clock: FakeClock | None = None,
    ik: FakeIKAdapter | None = None,
    pause_key_source: FakePauseKeySource | None = None,
) -> tuple[Any, FakeStream, FakeIKAdapter, FakeClock]:
    from lerobot.teleoperators.quest3_franka_revo2.quest3_franka_revo2 import (
        Quest3FrankaRevo2,
    )

    resolved_clock = clock or FakeClock()
    resolved_ik = ik or FakeIKAdapter()
    resolved_pause_key_source = pause_key_source or FakePauseKeySource()
    streams: list[FakeStream] = []

    def stream_factory(on_frame: Callable[[HandFrame], None]) -> FakeStream:
        stream = FakeStream(on_frame)
        streams.append(stream)
        return stream

    teleop = Quest3FrankaRevo2(
        Quest3FrankaRevo2Config(
            id="test-composite",
            desk_profile_path=TEST_DESK_PROFILE_PATH,
        ),
        _stream_factory=stream_factory,
        _ik_adapter_factory=lambda: resolved_ik,
        _pause_key_source_factory=lambda: resolved_pause_key_source,
        _monotonic_ns=resolved_clock,
    )
    assert len(streams) == 1
    return teleop, streams[0], resolved_ik, resolved_clock
