import importlib
import math
import queue
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import hand_tracking_sdk.frame as hand_tracking_frame
import numpy as np
from hand_tracking_sdk import (
    HandFilter,
    TransportClosedError,
    TransportDisconnectedError,
)

from lerobot.robots.franka_fer.franka_fer import (
    FR3_LOWER_LIMITS,
    FR3_UPPER_LIMITS,
    FrankaFER,
)
from lerobot.robots.franka_fer.franka_fer_config import HOME_POSITION
from lerobot.robots.franka_revo2 import FrankaRevo2Config, FrankaRevo2Robot
from lerobot.robots.franka_revo2.franka_revo2 import ARM_PREFIX, HAND_PREFIX
from lerobot.robots.revo2 import Revo2Robot
from lerobot.robots.revo2.revo2 import (
    radians_action_to_sdk_positions,
    sdk_positions_to_radians,
)
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.robots.utils import make_robot_from_config
from lerobot.teleoperate import TeleoperateConfig
from lerobot.teleoperators.quest3_franka_revo2 import Quest3FrankaRevo2Config
from lerobot.teleoperators.quest3_franka_revo2.ik import (
    IK_ROTATION_TOLERANCE_RAD,
    IK_TRANSLATION_TOLERANCE_M,
    WeightedIKAdapter,
)
from lerobot.teleoperators.quest3_franka_revo2.quest3_franka_revo2 import (
    Quest3FrankaRevo2,
)
from lerobot.teleoperators.quest3_revo2._stream import (
    _QuestFrameStream,
    _ReadTimeoutPolicy,
)
from lerobot.teleoperators.utils import make_teleoperator_from_config
from tests.integration.test_quest3_revo2_teleoperate import (
    _FakePhysicalRevo2SDK,
    _VirtualHTSClient,
)
from tests.robots.franka_fer.test_franka_fer import (
    _Exchange,
    _FakeFrankaServer,
    _state_line,
)
from tests.teleoperators.quest3_franka_revo2.conftest import (
    TEST_DESK_PROFILE_PATH,
    FakePauseKeySource,
    offset_wrist_pose,
    profile_f_t_ee,
)
from tests.teleoperators.quest3_revo2.conftest import (
    bend_finger,
    landmarks_line,
    make_metric_wrist_pose,
    make_open_frame,
    wrist_line,
)

_NORMAL = object()
_REAL_DEADLINE_S = 12.0


class _ManualMonotonicNs:
    def __init__(self, initial_ns: int) -> None:
        self._value = initial_ns
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return self._value

    def advance(self, delta_ns: int) -> int:
        with self._lock:
            self._value += delta_ns
            return self._value


class _ThreadOutcomes:
    def __init__(self) -> None:
        self.channels: dict[str, queue.Queue[object]] = {
            "runner": queue.Queue(maxsize=1),
            "sender": queue.Queue(maxsize=1),
            "canceller": queue.Queue(maxsize=1),
        }
        self.completed: queue.Queue[tuple[str, object]] = queue.Queue()

    def run(self, name: str, operation: Callable[[], None]) -> None:
        try:
            operation()
        except BaseException as exc:
            outcome: object = exc
        else:
            outcome = _NORMAL
        self.channels[name].put(outcome)
        self.completed.put((name, outcome))


class _Lifecycle:
    def __init__(self) -> None:
        self._events: list[str] = []
        self._lock = threading.Lock()

    def append(self, label: str) -> None:
        with self._lock:
            self._events.append(label)

    def snapshot(self) -> list[str]:
        with self._lock:
            return list(self._events)


def _instrument_method(
    monkeypatch,
    target: Any,
    name: str,
    label: str,
    lifecycle: _Lifecycle,
    *,
    before: Callable[[], None] | None = None,
    after: Callable[[], None] | None = None,
) -> Callable[..., Any]:
    original = getattr(target, name)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        lifecycle.append(label)
        if before is not None:
            before()
        result = original(*args, **kwargs)
        if after is not None:
            after()
        return result

    monkeypatch.setattr(target, name, wrapped)
    return original


def _wait_for_teleop_state(
    teleop: Quest3FrankaRevo2,
    predicate: Callable[[], bool],
    *,
    description: str,
    real_deadline: float,
    allow_disconnect: bool = False,
) -> None:
    with teleop._condition:
        while not predicate():
            terminal = teleop._callback_terminal_error
            if terminal is None:
                terminal = teleop._stream.background_error
            if terminal is not None and not (
                allow_disconnect and isinstance(terminal, TransportDisconnectedError)
            ):
                raise RuntimeError(f"Quest worker failed while waiting for {description}") from terminal
            remaining = real_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {description}")
            teleop._condition.wait(min(remaining, 0.05))


def _stream_is_bound(teleop: Quest3FrankaRevo2) -> bool:
    receiver = teleop._stream.receiver
    if receiver is None:
        return False
    try:
        return receiver.local_address == ("127.0.0.1", 8001)
    except TransportClosedError:
        return False


def _send_pair_and_wait(
    client: _VirtualHTSClient,
    teleop: Quest3FrankaRevo2,
    frame,
    *,
    receive_ts_ns: int,
    real_deadline: float,
) -> None:
    client.send(wrist_line(frame))
    client.send(landmarks_line(frame))
    if frame.side is not hand_tracking_frame.HandSide.RIGHT:
        raise AssertionError(f"unexpected non-right hand in pair sender: {frame.side}")
    _wait_for_teleop_state(
        teleop,
        lambda: (
            teleop._last_seen_right_wrist_ts_ns == receive_ts_ns
            and teleop._last_seen_right_landmarks_ts_ns == receive_ts_ns
        ),
        description=f"RIGHT pair receive timestamp {receive_ts_ns}",
        real_deadline=real_deadline,
    )


def _join_with_deadline(
    thread: threading.Thread,
    *,
    real_deadline: float,
) -> BaseException | None:
    thread.join(timeout=max(0.0, real_deadline - time.monotonic()))
    if thread.is_alive():
        return TimeoutError(f"{thread.name} did not terminate before the shared real deadline")
    return None


def _append_failure(primary: BaseException, secondary: BaseException) -> None:
    tail = primary
    seen: set[int] = set()
    while tail.__cause__ is not None:
        if id(tail) in seen:
            raise AssertionError("failure cause chain contains a cycle")
        seen.add(id(tail))
        tail = tail.__cause__
    tail.__cause__ = secondary
    tail.__suppress_context__ = True


def _assert_port_can_bind(port: int) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    finally:
        probe.close()


def _rotation_error(actual: np.ndarray, expected: np.ndarray) -> float:
    relative = actual.T @ expected
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return math.acos(cosine)


def test_full_localhost_composite_teleoperate_exits_and_releases_every_owner(
    monkeypatch,
    tmp_path,
) -> None:
    weighted_ik_bridge = importlib.import_module("weighted_ik_bridge")
    bridge_root = Path(weighted_ik_bridge.__file__).resolve().parent
    assert bridge_root.name == "franka_revo2_teleoperator"

    robot_base_module = importlib.import_module("lerobot.robots.robot")
    monkeypatch.setattr(
        robot_base_module,
        "HF_LEROBOT_CALIBRATION",
        tmp_path / "calibration",
    )
    robot_config = FrankaRevo2Config()
    teleop_config = Quest3FrankaRevo2Config(
        desk_profile_path=TEST_DESK_PROFILE_PATH,
    )
    robot = make_robot_from_config(robot_config)
    factory_probe = make_teleoperator_from_config(teleop_config)

    assert type(robot) is FrankaRevo2Robot
    assert type(robot.arm) is FrankaFER
    assert type(robot.hand) is Revo2Robot
    assert not robot.is_connected
    assert type(factory_probe) is Quest3FrankaRevo2
    assert not factory_probe.is_connected
    assert factory_probe._stream.thread is None
    assert factory_probe._stream.receiver is None
    assert factory_probe._stream.client is None

    clock = _ManualMonotonicNs(2_000_000_000)
    pause_key_source = FakePauseKeySource()
    teleop = Quest3FrankaRevo2(
        teleop_config,
        _monotonic_ns=clock,
        _pause_key_source_factory=lambda: pause_key_source,
    )
    assert type(teleop._ik_adapter) is WeightedIKAdapter
    assert type(teleop._stream) is _QuestFrameStream
    assert teleop._stream._hand_filter is HandFilter.RIGHT
    assert teleop._stream._read_timeout_policy is _ReadTimeoutPolicy.CONTINUE
    assert teleop._stream.thread is None
    assert teleop._stream.receiver is None
    assert teleop._stream.client is None

    q_home = tuple(float(value) for value in HOME_POSITION)
    f_t_ee = profile_f_t_ee()
    o_t_ee_home = (
        np.asarray(
            weighted_ik_bridge.flange_fk(np.asarray(q_home, dtype=np.float64)),
            dtype=np.float64,
        )
        @ f_t_ee
    )
    q_rebound = tuple(
        value + delta
        for value, delta in zip(
            q_home,
            (0.01, 0.0, 0.0, 0.0, 0.0, 0.0, -0.01),
            strict=True,
        )
    )
    o_t_ee_rebound = (
        np.asarray(
            weighted_ik_bridge.flange_fk(np.asarray(q_rebound, dtype=np.float64)),
            dtype=np.float64,
        )
        @ f_t_ee
    )
    identity = np.eye(4, dtype=np.float64)
    exchanges = [
        _Exchange(
            (
                _state_line(
                    sequence=1,
                    monotonic_ns=1_000,
                    mode="IDLE",
                    q=q_home,
                    o_t_ee=o_t_ee_home,
                    f_t_ee=f_t_ee,
                    f_t_ne=identity,
                    ne_t_ee=f_t_ee,
                ),
            )
        ),
        _Exchange((b"FRANKA/1 OK HOME\n",)),
        _Exchange(
            (
                _state_line(
                    sequence=2,
                    monotonic_ns=2_000,
                    mode="IDLE",
                    q=q_home,
                    o_t_ee=o_t_ee_home,
                    f_t_ee=f_t_ee,
                    f_t_ne=identity,
                    ne_t_ee=f_t_ee,
                ),
            )
        ),
        _Exchange((b"FRANKA/1 OK START_CONTROL\n",)),
        _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
        _Exchange(
            (
                _state_line(
                    sequence=3,
                    monotonic_ns=3_000,
                    mode="CONTROL",
                    q=q_home,
                    o_t_ee=o_t_ee_home,
                    f_t_ee=f_t_ee,
                    f_t_ne=identity,
                    ne_t_ee=f_t_ee,
                ),
            )
        ),
        _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
        _Exchange(
            (
                _state_line(
                    sequence=4,
                    monotonic_ns=4_000,
                    mode="CONTROL",
                    q=q_rebound,
                    o_t_ee=o_t_ee_rebound,
                    f_t_ee=f_t_ee,
                    f_t_ne=identity,
                    ne_t_ee=f_t_ee,
                ),
            )
        ),
        _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
        _Exchange(
            (
                _state_line(
                    sequence=5,
                    monotonic_ns=5_000,
                    mode="CONTROL",
                    q=q_rebound,
                    o_t_ee=o_t_ee_rebound,
                    f_t_ee=f_t_ee,
                    f_t_ne=identity,
                    ne_t_ee=f_t_ee,
                ),
            )
        ),
        _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
        _Exchange((b"FRANKA/1 OK STOP\n",)),
        _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
    ]

    sdk = _FakePhysicalRevo2SDK()
    sdk_imports: list[str] = []

    def strict_sdk_import(name: str) -> _FakePhysicalRevo2SDK:
        sdk_imports.append(name)
        assert name == "bc_stark_sdk.main_mod"
        return sdk

    revo2_module = importlib.import_module("lerobot.robots.revo2.revo2")
    monkeypatch.setattr(revo2_module, "import_module", strict_sdk_import)

    monkeypatch.setattr(hand_tracking_frame, "monotonic_ns", clock)
    teleoperate_module = importlib.import_module("lerobot.teleoperate")
    monkeypatch.setattr(teleoperate_module, "busy_wait", lambda _duration: None)

    robot_factory_calls: list[object] = []
    teleop_factory_calls: list[object] = []

    def selected_robot_factory(config):
        robot_factory_calls.append(config)
        assert config is robot_config
        return robot

    def selected_teleop_factory(config):
        teleop_factory_calls.append(config)
        assert config is teleop_config
        return teleop

    monkeypatch.setattr(
        teleoperate_module,
        "make_robot_from_config",
        selected_robot_factory,
    )
    monkeypatch.setattr(
        teleoperate_module,
        "make_teleoperator_from_config",
        selected_teleop_factory,
    )

    lifecycle = _Lifecycle()
    reference_calibrated: list[bool] = []
    robot_bound_event = threading.Event()

    def observe_calibration_state() -> None:
        with teleop._condition:
            reference_calibrated.append(teleop._calibration_zero is not None)

    _instrument_method(monkeypatch, robot.arm, "connect", "arm.connect", lifecycle)
    _instrument_method(monkeypatch, robot.arm, "home", "arm.home", lifecycle)
    _instrument_method(monkeypatch, robot.hand, "connect", "hand.connect", lifecycle)
    _instrument_method(
        monkeypatch,
        teleop,
        "bind_robot",
        "teleop.bind_robot",
        lifecycle,
        after=robot_bound_event.set,
    )
    _instrument_method(monkeypatch, teleop, "connect", "teleop.connect", lifecycle)
    _instrument_method(
        monkeypatch,
        robot.arm,
        "get_observation",
        "arm.get_observation",
        lifecycle,
        before=observe_calibration_state,
    )
    _instrument_method(
        monkeypatch,
        robot.hand,
        "get_observation",
        "hand.get_observation",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        teleop,
        "get_action",
        "teleop.get_action",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        robot.arm,
        "send_action",
        "arm.send_action",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        robot.hand,
        "send_action",
        "hand.send_action",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        robot.arm,
        "disconnect",
        "arm.disconnect",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        robot.hand,
        "disconnect",
        "hand.disconnect",
        lifecycle,
    )
    _instrument_method(
        monkeypatch,
        teleop,
        "disconnect",
        "teleop.disconnect",
        lifecycle,
    )

    client_1 = _VirtualHTSClient(8001)
    client_2 = _VirtualHTSClient(8001)
    actions: list[dict[str, float]] = []
    original_composite_send = robot.send_action
    real_deadline = time.monotonic() + _REAL_DEADLINE_S
    identity_wrist = make_metric_wrist_pose(
        position_m=(0.0, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
    )
    active_frame = bend_finger(
        make_open_frame(
            side=hand_tracking_frame.HandSide.RIGHT,
            wrist=make_metric_wrist_pose(
                position_m=(0.0, 0.0, 0.005),
                quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
            ),
        ),
        "index",
        0.5,
    )
    first_disconnect = threading.Event()
    second_disconnect = threading.Event()
    out_of_range_receive_ts_ns: list[int | None] = [None]
    out_of_range_evaluated = threading.Event()
    out_of_range_evaluations: list[tuple[int, int, int | None, int | None, object]] = []
    paused_send_counts: list[tuple[int, int, int]] = []
    generation_evidence: list[int] = []
    real_reconnect_candidate = teleop._reconnect_candidate_locked

    def observe_reconnect_candidate(now_ns: int):
        sensor_version = teleop._sensor_version
        wrist_ts_ns = teleop._last_seen_right_wrist_ts_ns
        landmarks_ts_ns = teleop._last_seen_right_landmarks_ts_ns
        candidate = real_reconnect_candidate(now_ns)
        target_ts_ns = out_of_range_receive_ts_ns[0]
        if target_ts_ns is not None and wrist_ts_ns == target_ts_ns and landmarks_ts_ns == target_ts_ns:
            out_of_range_evaluations.append((sensor_version, now_ns, wrist_ts_ns, landmarks_ts_ns, candidate))
            out_of_range_evaluated.set()
        return candidate

    monkeypatch.setattr(teleop, "_reconnect_candidate_locked", observe_reconnect_candidate)

    def phase_driving_send(action: dict[str, Any]) -> dict[str, Any]:
        requested = {field: float(value) for field, value in action.items()}
        result = original_composite_send(action)
        actions.append(requested)
        send_count = len(actions)

        if send_count == 1:
            _send_pair_and_wait(
                client_1,
                teleop,
                active_frame,
                receive_ts_ns=clock.advance(10_000_000),
                real_deadline=real_deadline,
            )
        elif send_count == 2:
            client_1.close()
            _wait_for_teleop_state(
                teleop,
                lambda: isinstance(teleop._stream.background_error, TransportDisconnectedError),
                description="client 1 stream disconnect",
                real_deadline=real_deadline,
                allow_disconnect=True,
            )
            first_disconnect.set()
        elif send_count == 3:
            later_frame = bend_finger(
                make_open_frame(
                    side=hand_tracking_frame.HandSide.RIGHT,
                    wrist=offset_wrist_pose(
                        active_frame.wrist,
                        translation_m=0.015,
                        rotation_rad=0.0,
                    ),
                ),
                "index",
                0.8,
            )
            _send_pair_and_wait(
                client_2,
                teleop,
                later_frame,
                receive_ts_ns=clock.advance(10_000_000),
                real_deadline=real_deadline,
            )
        elif send_count == 4:
            client_2.close()
            _wait_for_teleop_state(
                teleop,
                lambda: isinstance(teleop._stream.background_error, TransportDisconnectedError),
                description="client 2 stream disconnect",
                real_deadline=real_deadline,
                allow_disconnect=True,
            )
            second_disconnect.set()
        else:
            raise AssertionError("teleoperate sent more than four composite actions")
        return result

    monkeypatch.setattr(robot, "send_action", phase_driving_send)

    cfg = TeleoperateConfig(
        robot=robot_config,
        teleop=teleop_config,
        fps=60,
        teleop_time_s=None,
        display_data=False,
    )
    outcomes = _ThreadOutcomes()

    def run_teleoperate() -> None:
        teleoperate_module.teleoperate(cfg)

    def drive_two_clients() -> None:
        _wait_for_teleop_state(
            teleop,
            lambda: teleop._stream.generation == 1 and _stream_is_bound(teleop),
            description="generation 1 listener",
            real_deadline=real_deadline,
        )
        generation_evidence.append(teleop._stream.generation)
        client_1.connect()
        for sample_index in range(20):
            if sample_index:
                receive_ts_ns = clock.advance(30_000_000)
            else:
                receive_ts_ns = clock()
            _send_pair_and_wait(
                client_1,
                teleop,
                make_open_frame(
                    side=hand_tracking_frame.HandSide.RIGHT,
                    wrist=identity_wrist,
                ),
                receive_ts_ns=receive_ts_ns,
                real_deadline=real_deadline,
            )

        if not first_disconnect.wait(max(0.0, real_deadline - time.monotonic())):
            raise TimeoutError("timed out waiting for client 1 disconnect")
        _wait_for_teleop_state(
            teleop,
            lambda: (
                teleop._mode.name == "PAUSED_RECONNECT"
                and teleop._stream.generation == 2
                and _stream_is_bound(teleop)
            ),
            description="generation 2 listener",
            real_deadline=real_deadline,
            allow_disconnect=True,
        )
        generation_evidence.append(teleop._stream.generation)
        before_pause_counts = (
            len(actions),
            sum(request.startswith(b"FRANKA/1 SET_POSITION ") for request in server.requests),
            sum(event[0] == "write" for event in sdk.events),
        )
        paused_send_counts.append(before_pause_counts)
        assert before_pause_counts == (2, 2, 2)

        client_2.connect()
        out_of_range = make_open_frame(
            side=hand_tracking_frame.HandSide.RIGHT,
            wrist=offset_wrist_pose(
                active_frame.wrist,
                translation_m=0.051,
                rotation_rad=0.0,
            ),
        )
        target_ts_ns = clock.advance(10_000_000)
        out_of_range_receive_ts_ns[0] = target_ts_ns
        _send_pair_and_wait(
            client_2,
            teleop,
            out_of_range,
            receive_ts_ns=target_ts_ns,
            real_deadline=real_deadline,
        )
        if not out_of_range_evaluated.wait(max(0.0, real_deadline - time.monotonic())):
            raise TimeoutError("timed out waiting for out-of-range reconnect admission evaluation")
        evaluated = out_of_range_evaluations[0]
        assert evaluated[:4] == (
            teleop._sensor_version,
            target_ts_ns,
            target_ts_ns,
            target_ts_ns,
        )
        assert evaluated[4] is None
        after_out_of_range_counts = (
            len(actions),
            sum(request.startswith(b"FRANKA/1 SET_POSITION ") for request in server.requests),
            sum(event[0] == "write" for event in sdk.events),
        )
        paused_send_counts.append(after_out_of_range_counts)
        assert after_out_of_range_counts == before_pause_counts
        assert teleop._mode.name == "PAUSED_RECONNECT"

        in_range = make_open_frame(
            side=hand_tracking_frame.HandSide.RIGHT,
            wrist=offset_wrist_pose(
                active_frame.wrist,
                translation_m=0.01,
                rotation_rad=0.0,
            ),
        )
        _send_pair_and_wait(
            client_2,
            teleop,
            in_range,
            receive_ts_ns=clock.advance(10_000_000),
            real_deadline=real_deadline,
        )

        if not second_disconnect.wait(max(0.0, real_deadline - time.monotonic())):
            raise TimeoutError("timed out waiting for client 2 disconnect")
        _wait_for_teleop_state(
            teleop,
            lambda: (
                teleop._mode.name == "PAUSED_RECONNECT"
                and teleop._stream.generation == 3
                and _stream_is_bound(teleop)
            ),
            description="generation 3 listener",
            real_deadline=real_deadline,
            allow_disconnect=True,
        )
        generation_evidence.append(teleop._stream.generation)
        with teleop._condition:
            pause_key_source.keys.append(b"q")
            teleop._condition.notify_all()

    runner = threading.Thread(
        target=outcomes.run,
        args=("runner", run_teleoperate),
        name="task6-teleoperate-runner",
        daemon=True,
    )
    sender = threading.Thread(
        target=outcomes.run,
        args=("sender", drive_two_clients),
        name="task6-two-client-sender",
        daemon=True,
    )
    assert runner.daemon
    assert sender.daemon
    assert set(outcomes.channels) == {"runner", "sender", "canceller"}

    primary_failure: BaseException | None = None
    cleanup_failures: list[BaseException] = []
    observed_outcomes: dict[str, object] = {}
    canceller: threading.Thread | None = None
    server = _FakeFrankaServer(exchanges)
    runner_started = False
    sender_started = False

    try:
        with server:

            def cancel_and_join_failed_session() -> None:
                nonlocal canceller

                def cancel_connect_or_session() -> None:
                    while True:
                        if not runner_started or not runner.is_alive():
                            return
                        if not outcomes.channels["runner"].empty():
                            return
                        if robot_bound_event.is_set():
                            if runner.is_alive():
                                teleop.disconnect()
                            return
                        remaining = real_deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError(
                                "public-disconnect canceller timed out waiting "
                                "for Robot binding or runner completion"
                            )
                        robot_bound_event.wait(min(remaining, 0.01))

                canceller = threading.Thread(
                    target=outcomes.run,
                    args=("canceller", cancel_connect_or_session),
                    name="task6-public-disconnect-canceller",
                    daemon=True,
                )
                assert canceller.daemon
                canceller.start()
                started_threads = [
                    canceller,
                    *([runner] if runner_started else []),
                    *([sender] if sender_started else []),
                ]
                for thread in started_threads:
                    join_failure = _join_with_deadline(
                        thread,
                        real_deadline=real_deadline,
                    )
                    if join_failure is not None:
                        cleanup_failures.append(join_failure)

                published_threads = [
                    ("canceller", canceller),
                ]
                if runner_started:
                    published_threads.append(("runner", runner))
                if sender_started:
                    published_threads.append(("sender", sender))
                for name, thread in published_threads:
                    if not outcomes.channels[name].empty():
                        outcome = outcomes.channels[name].get_nowait()
                        if isinstance(outcome, BaseException) and outcome is not primary_failure:
                            cleanup_failures.append(outcome)
                    elif not thread.is_alive():
                        cleanup_failures.append(
                            AssertionError(f"{name} terminated without publishing an outcome")
                        )

            try:
                runner.start()
                runner_started = True
                sender.start()
                sender_started = True

                while len(observed_outcomes) < 2 and primary_failure is None:
                    remaining = real_deadline - time.monotonic()
                    if remaining <= 0:
                        missing = sorted({"runner", "sender"} - set(observed_outcomes))
                        primary_failure = TimeoutError(f"shared real deadline expired waiting for {missing}")
                        break
                    try:
                        name, outcome = outcomes.completed.get(timeout=remaining)
                    except queue.Empty:
                        missing = sorted({"runner", "sender"} - set(observed_outcomes))
                        primary_failure = TimeoutError(f"shared real deadline expired waiting for {missing}")
                        break
                    if name not in {"runner", "sender"} or name in observed_outcomes:
                        primary_failure = AssertionError(f"unexpected thread outcome publication: {name}")
                        break
                    observed_outcomes[name] = outcome
                    if isinstance(outcome, BaseException):
                        primary_failure = outcome

                if primary_failure is None:
                    client_1.close()
                    client_2.close()
                    for thread in (runner, sender):
                        join_failure = _join_with_deadline(
                            thread,
                            real_deadline=real_deadline,
                        )
                        if join_failure is not None and primary_failure is None:
                            primary_failure = join_failure
                        elif join_failure is not None:
                            cleanup_failures.append(join_failure)
            except BaseException as exc:
                runner_started = runner_started or runner.ident is not None
                sender_started = sender_started or sender.ident is not None
                if primary_failure is None:
                    primary_failure = exc
                elif exc is not primary_failure:
                    cleanup_failures.append(exc)
            finally:
                if primary_failure is not None:
                    client_1.close()
                    client_2.close()
                    if runner_started or sender_started or teleop._stream.thread is not None:
                        try:
                            cancel_and_join_failed_session()
                        except BaseException as exc:
                            if exc is not primary_failure:
                                cleanup_failures.append(exc)

            if primary_failure is not None and canceller is None:
                if runner_started or sender_started or teleop._stream.thread is not None:
                    cleanup_failures.append(
                        AssertionError("failed session did not start the public-disconnect canceller")
                    )
            elif primary_failure is not None and canceller is not None:
                if not canceller.daemon:
                    cleanup_failures.append(AssertionError("public-disconnect canceller is not daemon"))

            if primary_failure is not None:
                client_1.close()
                client_2.close()
            else:
                if runner.is_alive() or sender.is_alive():
                    primary_failure = AssertionError(
                        "normal outcome workers remained alive after bounded joins"
                    )
                    cancel_and_join_failed_session()

            try:
                _assert_port_can_bind(8001)
            except BaseException as exc:
                if primary_failure is None:
                    primary_failure = exc
                else:
                    cleanup_failures.append(exc)
    except BaseException as exc:
        if primary_failure is None:
            primary_failure = exc
        elif exc is not primary_failure:
            cleanup_failures.append(exc)
    finally:
        client_1.close()
        client_2.close()

    try:
        _assert_port_can_bind(5000)
    except BaseException as exc:
        if primary_failure is None:
            primary_failure = exc
        else:
            cleanup_failures.append(exc)

    if primary_failure is not None:
        for cleanup_failure in cleanup_failures:
            if cleanup_failure is not primary_failure:
                _append_failure(primary_failure, cleanup_failure)
        raise primary_failure

    assert observed_outcomes == {"runner": _NORMAL, "sender": _NORMAL}
    assert outcomes.channels["canceller"].empty()
    assert not runner.is_alive()
    assert not sender.is_alive()
    assert canceller is None
    assert client_1.socket is None
    assert client_2.socket is None

    assert robot_factory_calls == [robot_config]
    assert teleop_factory_calls == [teleop_config]
    assert sdk_imports == ["bc_stark_sdk.main_mod"]

    events = lifecycle.snapshot()
    assert events.index("arm.connect") < events.index("arm.home")
    assert events.index("arm.home") < events.index("hand.connect")
    assert events.index("hand.connect") < events.index("teleop.bind_robot")
    assert events.index("teleop.bind_robot") < events.index("teleop.connect")
    assert events.index("teleop.connect") < events.index("arm.get_observation")
    assert events.index("arm.get_observation") < events.index("hand.get_observation")
    assert events.index("hand.get_observation") < events.index("teleop.get_action")
    assert reference_calibrated == [True, True, True, True]
    assert events.count("arm.get_observation") == 4
    assert events.count("hand.get_observation") == 2
    assert events.count("teleop.get_action") == 5

    assert len(actions) == 4
    action_fields = tuple(
        [*(f"{ARM_PREFIX}joint_{index}.pos" for index in range(7))]
        + [*(f"{HAND_PREFIX}{field}" for field in PUBLIC_ACTION_FIELDS)]
    )
    assert all(tuple(action) == action_fields for action in actions)
    expected_hand = sdk_positions_to_radians([0] * 6)
    expected_measured = {
        **{f"{ARM_PREFIX}joint_{index}.pos": value for index, value in enumerate(q_home)},
        **{f"{HAND_PREFIX}{field}": value for field, value in expected_hand.items()},
    }
    expected_rebound = {
        **{f"{ARM_PREFIX}joint_{index}.pos": value for index, value in enumerate(q_rebound)},
        **{f"{HAND_PREFIX}{field}": value for field, value in expected_hand.items()},
    }
    assert actions[0] == expected_measured
    assert tuple(actions[1][f"{ARM_PREFIX}joint_{index}.pos"] for index in range(7)) != q_home
    assert actions[1][f"{HAND_PREFIX}right_index_proximal_joint.pos"] > 0.0
    assert actions[2] == expected_rebound
    assert tuple(actions[3][f"{ARM_PREFIX}joint_{index}.pos"] for index in range(7)) != q_rebound
    assert actions[3][f"{HAND_PREFIX}right_index_proximal_joint.pos"] > 0.0
    assert paused_send_counts == [(2, 2, 2), (2, 2, 2)]
    assert generation_evidence == [1, 2, 3]
    assert pause_key_source.open_calls == 2
    assert pause_key_source.close_calls == 2

    send_events = [event for event in events if event in {"arm.send_action", "hand.send_action"}]
    assert send_events == ["arm.send_action", "hand.send_action"] * 4
    assert events.count("arm.disconnect") == 1
    assert events.count("hand.disconnect") == 1
    assert events.count("teleop.disconnect") == 1
    assert events.index("arm.disconnect") < events.index("hand.disconnect")
    assert events.index("hand.disconnect") < events.index("teleop.disconnect")

    request_lines = [request.decode("ascii").rstrip("\n") for request in server.requests]
    assert len(request_lines) == 13
    assert [line.split()[1] for line in request_lines] == [
        "GET_STATE",
        "HOME",
        "GET_STATE",
        "START_CONTROL",
        "SET_POSITION",
        "GET_STATE",
        "SET_POSITION",
        "GET_STATE",
        "SET_POSITION",
        "GET_STATE",
        "SET_POSITION",
        "STOP",
        "DISCONNECT",
    ]
    assert request_lines[0] == "FRANKA/1 GET_STATE"
    assert request_lines[1] == "FRANKA/1 HOME"
    assert request_lines[2] == "FRANKA/1 GET_STATE"
    assert request_lines[3] == "FRANKA/1 START_CONTROL"
    assert request_lines[5] == "FRANKA/1 GET_STATE"
    assert request_lines[11] == "FRANKA/1 STOP"
    assert request_lines[12] == "FRANKA/1 DISCONNECT"
    assert server.connection_count == 1
    assert all("172.16.0.2" not in line for line in request_lines)

    set_positions = [
        np.array([float(value) for value in line.split()[2:]], dtype=np.float64)
        for line in request_lines
        if line.startswith("FRANKA/1 SET_POSITION ")
    ]
    assert len(set_positions) == 4
    np.testing.assert_array_equal(set_positions[0], np.asarray(q_home))
    q_motion = set_positions[1]
    assert np.all(np.isfinite(q_motion))
    assert np.all(q_motion >= FR3_LOWER_LIMITS)
    assert np.all(q_motion <= FR3_UPPER_LIMITS)
    np.testing.assert_array_equal(set_positions[2], np.asarray(q_rebound))
    q_rebound_motion = set_positions[3]
    assert np.all(np.isfinite(q_rebound_motion))
    assert np.all(q_rebound_motion >= FR3_LOWER_LIMITS)
    assert np.all(q_rebound_motion <= FR3_UPPER_LIMITS)
    assert not np.array_equal(q_rebound_motion, np.asarray(q_rebound))

    filtered_local_motion = np.eye(4, dtype=np.float64)
    filtered_local_motion[2, 3] = 0.3 * 0.005
    expected_motion_pose = o_t_ee_home @ filtered_local_motion
    actual_motion_pose = np.asarray(weighted_ik_bridge.flange_fk(q_motion), dtype=np.float64) @ f_t_ee
    assert (
        np.linalg.norm(actual_motion_pose[:3, 3] - expected_motion_pose[:3, 3]) <= IK_TRANSLATION_TOLERANCE_M
    )
    assert (
        _rotation_error(
            actual_motion_pose[:3, :3],
            expected_motion_pose[:3, :3],
        )
        <= IK_ROTATION_TOLERANCE_RAD
    )

    writes = [event for event in sdk.events if event[0] == "write"]
    assert [event[0] for event in sdk.events] == [
        "open",
        "read",
        "read",
        "write",
        "write",
        "read",
        "write",
        "write",
        "close",
    ]
    assert sdk.events[0] == (
        "open",
        "/dev/ttyACM0",
        sdk.Baudrate.Baud460800,
    )
    assert all(event[1] == 127 for event in sdk.events if event[0] in {"read", "write"})
    assert len(writes) == 4
    assert writes[0][2] == [0] * 6
    assert writes[1][2][2] > 0
    assert writes[2][2] == [0] * 6
    assert writes[3][2][2] > 0
    assert all(event[3] == [500] * 6 for event in writes)
    assert writes[1][2] == radians_action_to_sdk_positions(
        {field: actions[1][f"{HAND_PREFIX}{field}"] for field in PUBLIC_ACTION_FIELDS}
    )
    assert writes[2][2] == radians_action_to_sdk_positions(
        {field: actions[2][f"{HAND_PREFIX}{field}"] for field in PUBLIC_ACTION_FIELDS}
    )
    assert writes[3][2] == radians_action_to_sdk_positions(
        {field: actions[3][f"{HAND_PREFIX}{field}"] for field in PUBLIC_ACTION_FIELDS}
    )

    assert not robot.is_connected
    assert not robot.arm.is_connected
    assert not robot.hand.is_connected
    assert not teleop.is_connected
    assert teleop._stream.thread is None
    assert teleop._stream.receiver is None
    assert teleop._stream.client is None
