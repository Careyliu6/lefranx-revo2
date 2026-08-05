import queue
import socket
import threading
import time
from collections.abc import Callable

import hand_tracking_sdk.frame as hand_tracking_frame
from hand_tracking_sdk import HandSide, TransportClosedError, TransportDisconnectedError

from lerobot.teleoperators.teleoperator import TeleoperationExitRequested
from tests.teleoperators.quest3_franka_revo2.conftest import (
    TEST_DESK_PROFILE_PATH,
    FakeIKAdapter,
    FakePauseKeySource,
    expected_action,
    make_robot,
    offset_wrist_pose,
)
from tests.teleoperators.quest3_revo2.conftest import (
    bend_finger,
    landmarks_line,
    make_open_frame,
    wrist_line,
)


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


def _wait_for_state(
    teleop,
    predicate: Callable[[], bool],
    *,
    description: str,
    timeout_s: float = 1.5,
    allow_disconnect: bool = False,
) -> None:
    deadline = time.monotonic() + timeout_s
    with teleop._condition:
        while not predicate():
            terminal = teleop._callback_terminal_error
            if terminal is None:
                terminal = teleop._stream.background_error
            if terminal is not None and not (
                allow_disconnect and isinstance(terminal, TransportDisconnectedError)
            ):
                raise RuntimeError(f"Quest worker failed while waiting for {description}") from terminal
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"timed out waiting for {description}")
            teleop._condition.wait(min(remaining, 0.05))


def _stream_is_bound(teleop) -> bool:
    receiver = teleop._stream.receiver
    if receiver is None:
        return False
    try:
        return receiver.local_address == ("127.0.0.1", 8001)
    except TransportClosedError:
        return False


def _send_pair_and_wait(peer: socket.socket, teleop, frame, receive_ts_ns: int) -> None:
    peer.sendall(f"{wrist_line(frame)}\n{landmarks_line(frame)}\n".encode())
    _wait_for_state(
        teleop,
        lambda: (
            teleop._last_seen_right_wrist_ts_ns == receive_ts_ns
            and teleop._last_seen_right_landmarks_ts_ns == receive_ts_ns
        ),
        description=f"RIGHT pair receive timestamp {receive_ts_ns}",
    )


def _get_action_outcome(teleop, outcomes: queue.Queue[object]) -> None:
    try:
        outcomes.put(teleop.get_action())
    except BaseException as exc:  # pragma: no cover - asserted by the caller
        outcomes.put(exc)


def test_real_localhost_owner_rebinds_two_clients_and_exits_from_third_generation(
    monkeypatch,
) -> None:
    from lerobot.teleoperators.quest3_franka_revo2 import Quest3FrankaRevo2Config
    from lerobot.teleoperators.quest3_franka_revo2.quest3_franka_revo2 import (
        Quest3FrankaRevo2,
    )

    clock = _ManualMonotonicNs(2_000_000_000)
    monkeypatch.setattr(hand_tracking_frame, "monotonic_ns", clock)
    ik = FakeIKAdapter()
    pause_key_source = FakePauseKeySource()
    teleop = Quest3FrankaRevo2(
        Quest3FrankaRevo2Config(
            id="localhost-composite",
            desk_profile_path=TEST_DESK_PROFILE_PATH,
        ),
        _ik_adapter_factory=lambda: ik,
        _pause_key_source_factory=lambda: pause_key_source,
        _monotonic_ns=clock,
    )
    robot = make_robot()
    teleop.bind_robot(robot)
    out_of_range_receive_ts_ns: int | None = None
    out_of_range_evaluated = threading.Event()
    out_of_range_evaluations: list[tuple[int, int, int | None, int | None, object]] = []
    real_reconnect_candidate = teleop._reconnect_candidate_locked

    def observe_reconnect_candidate(now_ns: int):
        sensor_version = teleop._sensor_version
        wrist_ts_ns = teleop._last_seen_right_wrist_ts_ns
        landmarks_ts_ns = teleop._last_seen_right_landmarks_ts_ns
        candidate = real_reconnect_candidate(now_ns)
        if (
            out_of_range_receive_ts_ns is not None
            and wrist_ts_ns == out_of_range_receive_ts_ns
            and landmarks_ts_ns == out_of_range_receive_ts_ns
        ):
            out_of_range_evaluations.append((sensor_version, now_ns, wrist_ts_ns, landmarks_ts_ns, candidate))
            out_of_range_evaluated.set()
        return candidate

    monkeypatch.setattr(teleop, "_reconnect_candidate_locked", observe_reconnect_candidate)
    connect_outcome: queue.Queue[object] = queue.Queue(maxsize=1)

    def run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:  # pragma: no cover - asserted below
            connect_outcome.put(exc)
        else:
            connect_outcome.put(None)

    connect_thread = threading.Thread(target=run_connect, name="localhost-connect")
    client_1: socket.socket | None = None
    client_2: socket.socket | None = None
    reconnect_thread: threading.Thread | None = None
    exit_thread: threading.Thread | None = None
    try:
        connect_thread.start()
        _wait_for_state(
            teleop,
            lambda: teleop._stream.generation == 1 and _stream_is_bound(teleop),
            description="generation 1 listener",
        )
        client_1 = socket.create_connection(("127.0.0.1", 8001), timeout=1.0)
        reference_frame = make_open_frame(side=HandSide.RIGHT)
        for sample_index in range(20):
            receive_ts_ns = clock() if sample_index == 0 else clock.advance(30_000_000)
            _send_pair_and_wait(client_1, teleop, reference_frame, receive_ts_ns)

        connect_thread.join(1.0)
        assert not connect_thread.is_alive()
        assert connect_outcome.get_nowait() is None
        assert teleop.is_connected
        assert teleop._stream.generation == 1
        assert teleop.get_action() == expected_action()

        active_frame = bend_finger(
            make_open_frame(
                side=HandSide.RIGHT,
                wrist=offset_wrist_pose(
                    reference_frame.wrist,
                    translation_m=0.005,
                    rotation_rad=0.0,
                ),
            ),
            "index",
            0.5,
        )
        _send_pair_and_wait(client_1, teleop, active_frame, clock.advance(10_000_000))
        active_action = teleop.get_action()
        assert active_action != expected_action()
        assert teleop._mode.name == "ACTIVE"

        client_1.close()
        client_1 = None
        _wait_for_state(
            teleop,
            lambda: isinstance(teleop._stream.background_error, TransportDisconnectedError),
            description="generation 1 peer disconnect",
            allow_disconnect=True,
        )
        reconnect_outcomes: queue.Queue[object] = queue.Queue(maxsize=1)
        reconnect_thread = threading.Thread(
            target=_get_action_outcome,
            args=(teleop, reconnect_outcomes),
            name="localhost-generation-2-action",
        )
        reconnect_thread.start()
        _wait_for_state(
            teleop,
            lambda: (
                teleop._mode.name == "PAUSED_RECONNECT"
                and teleop._stream.generation == 2
                and _stream_is_bound(teleop)
            ),
            description="generation 2 listener",
            allow_disconnect=True,
        )
        client_2 = socket.create_connection(("127.0.0.1", 8001), timeout=1.0)

        out_of_range = make_open_frame(
            side=HandSide.RIGHT,
            wrist=offset_wrist_pose(
                active_frame.wrist,
                translation_m=0.051,
                rotation_rad=0.0,
            ),
        )
        out_of_range_receive_ts_ns = clock.advance(10_000_000)
        _send_pair_and_wait(client_2, teleop, out_of_range, out_of_range_receive_ts_ns)
        assert out_of_range_evaluated.wait(1.0)
        evaluated = out_of_range_evaluations[0]
        assert evaluated[:4] == (
            teleop._sensor_version,
            out_of_range_receive_ts_ns,
            out_of_range_receive_ts_ns,
            out_of_range_receive_ts_ns,
        )
        assert evaluated[4] is None
        assert reconnect_thread.is_alive()
        assert reconnect_outcomes.empty()
        assert robot.arm.observation_calls == 2
        assert robot.hand.observation_calls == 1

        in_range = make_open_frame(
            side=HandSide.RIGHT,
            wrist=offset_wrist_pose(
                active_frame.wrist,
                translation_m=0.01,
                rotation_rad=0.0,
            ),
        )
        _send_pair_and_wait(client_2, teleop, in_range, clock.advance(10_000_000))
        reconnect_thread.join(1.0)
        assert not reconnect_thread.is_alive()
        assert reconnect_outcomes.get_nowait() == expected_action()
        assert teleop._mode.name == "ACTIVE"
        assert teleop._stream.generation == 2
        assert robot.arm.observation_calls == 3
        assert robot.hand.observation_calls == 2

        client_2.close()
        client_2 = None
        _wait_for_state(
            teleop,
            lambda: isinstance(teleop._stream.background_error, TransportDisconnectedError),
            description="generation 2 peer disconnect",
            allow_disconnect=True,
        )
        exit_outcomes: queue.Queue[object] = queue.Queue(maxsize=1)
        exit_thread = threading.Thread(
            target=_get_action_outcome,
            args=(teleop, exit_outcomes),
            name="localhost-generation-3-exit",
        )
        exit_thread.start()
        _wait_for_state(
            teleop,
            lambda: (
                teleop._mode.name == "PAUSED_RECONNECT"
                and teleop._stream.generation == 3
                and _stream_is_bound(teleop)
            ),
            description="generation 3 listener",
            allow_disconnect=True,
        )
        with teleop._condition:
            pause_key_source.keys.append(b"q")
            teleop._condition.notify_all()
        exit_thread.join(1.0)
        assert not exit_thread.is_alive()
        exit_error = exit_outcomes.get_nowait()
        assert isinstance(exit_error, TeleoperationExitRequested)
        assert isinstance(exit_error.__cause__, TransportDisconnectedError)
        assert pause_key_source.open_calls == 2
        assert pause_key_source.close_calls == 2
    finally:
        if client_1 is not None:
            client_1.close()
        if client_2 is not None:
            client_2.close()
        if teleop._stream.thread is not None or teleop.is_connected:
            teleop.disconnect()
        for thread in (connect_thread, reconnect_thread, exit_thread):
            if thread is not None:
                thread.join(1.0)

    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", 8001))
