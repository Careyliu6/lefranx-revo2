import math
import select
import socket
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest
from hand_tracking_sdk import (
    ParseError,
    TCPServerConfig,
    TransportClosedError,
    TransportDisconnectedError,
    TransportTimeoutError,
)

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.teleoperators.quest3_revo2.config_quest3_revo2 import Quest3Revo2Config
from lerobot.teleoperators.quest3_revo2.quest3_revo2 import (
    Quest3Revo2,
    _StrictTCPServerLineReceiver,
)
from lerobot.teleoperators.quest3_revo2.retargeting import RetargetingGeometryError

from .conftest import (
    bend_finger,
    landmarks_line,
    make_open_frame,
    with_points,
    wrist_line,
)


class VirtualHTSClient:
    def __init__(self, port: int) -> None:
        self.port = port
        self.socket: socket.socket | None = None

    def connect(self, timeout_s: float = 1.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            candidate = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                candidate.connect(("127.0.0.1", self.port))
            except ConnectionRefusedError:
                candidate.close()
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)
                continue
            self.socket = candidate
            return

    def send(self, line: str) -> None:
        assert self.socket is not None
        self.socket.sendall((line + "\n").encode())

    def send_partial(self, payload: bytes) -> None:
        assert self.socket is not None
        self.socket.sendall(payload)

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None


@dataclass
class ConnectCall:
    teleop: Quest3Revo2
    error: BaseException | None = None
    thread: threading.Thread = field(init=False)

    def __post_init__(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.teleop.connect()
        except BaseException as exc:
            self.error = exc

    def join_success(self, timeout_s: float = 1.0) -> None:
        self.thread.join(timeout_s)
        assert not self.thread.is_alive()
        if self.error is not None:
            raise self.error


def unused_local_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def make_test_config(port: int, **overrides) -> Quest3Revo2Config:
    values = {
        "host": "127.0.0.1",
        "port": port,
        "landmark_stale_threshold_s": 0.5,
        "connect_calibration_timeout_s": 1.0,
        "min_stable_calibration_duration_s": 0.01,
        "min_new_landmark_frames": 2,
    }
    values.update(overrides)
    return Quest3Revo2Config(**values)


def wait_until(check: Callable[[], bool], timeout_s: float = 0.5) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition did not become true before timeout")
        time.sleep(0.002)


def server_socket_for_client(
    receiver: _StrictTCPServerLineReceiver, client: VirtualHTSClient
) -> socket.socket:
    assert client.socket is not None
    client_address = client.socket.getsockname()
    return next(socket_ for socket_ in receiver._client_sockets if socket_.getpeername() == client_address)


def wait_until_sockets_ready(sockets: list[socket.socket], timeout_s: float = 0.5) -> None:
    readable, _, _ = select.select(sockets, [], [], timeout_s)
    assert set(readable) == set(sockets)


def connect_with_frames(
    teleop: Quest3Revo2,
    frames: Sequence,
    *,
    interval_s: float,
) -> VirtualHTSClient:
    client = VirtualHTSClient(teleop.config.port)
    sender_error: list[BaseException] = []

    def send_frames() -> None:
        try:
            client.connect()
            client.send(wrist_line())
            for index, frame in enumerate(frames):
                if index:
                    time.sleep(interval_s)
                client.send(landmarks_line(frame))
        except BaseException as exc:
            sender_error.append(exc)

    sender = threading.Thread(target=send_frames, daemon=True)
    sender.start()
    teleop.connect()
    sender.join(1.0)
    assert not sender.is_alive()
    if sender_error:
        raise sender_error[0]
    return client


def test_features_connection_guards_and_calibration_cannot_be_bypassed() -> None:
    teleop = Quest3Revo2(make_test_config(unused_local_port()))

    assert teleop.action_features == dict.fromkeys(PUBLIC_ACTION_FIELDS, float)
    assert teleop.feedback_features == {}
    assert not teleop.is_connected
    assert not teleop.is_calibrated
    with pytest.raises(DeviceNotConnectedError):
        teleop.get_action()
    with pytest.raises(ValueError, match="calibrate=False"):
        teleop.connect(calibrate=False)
    teleop.disconnect()


def test_disconnect_promptly_cancels_connect_waiting_for_client_and_releases_port() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(
        make_test_config(
            port,
            connect_calibration_timeout_s=2.0,
            landmark_stale_threshold_s=0.5,
        )
    )
    call = ConnectCall(teleop)

    def receiver_is_bound() -> bool:
        receiver = teleop._receiver
        if receiver is None:
            return False
        try:
            return receiver.local_address == ("127.0.0.1", port)
        except TransportClosedError:
            return False

    wait_until(receiver_is_bound)
    disconnect_thread = threading.Thread(target=teleop.disconnect, daemon=True)
    disconnect_thread.start()
    disconnect_thread.join(0.25)
    call.thread.join(0.25)
    disconnect_finished_promptly = not disconnect_thread.is_alive()
    connect_finished_promptly = not call.thread.is_alive()

    disconnect_thread.join(3.0)
    call.thread.join(3.0)

    assert disconnect_finished_promptly
    assert connect_finished_promptly
    assert isinstance(call.error, RuntimeError)
    assert "cancelled" in str(call.error)
    assert teleop._thread is None
    assert not any(thread.name == "quest3-revo2-input" for thread in threading.enumerate())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", port))

    client = connect_with_frames(
        teleop,
        [make_open_frame(), make_open_frame()],
        interval_s=0.015,
    )
    try:
        assert teleop.is_connected
        assert teleop.is_calibrated
    finally:
        teleop.disconnect()
        client.close()


def test_old_cancelled_generation_cannot_clear_replacement_connection(monkeypatch) -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(
        make_test_config(
            port,
            connect_calibration_timeout_s=2.0,
            landmark_stale_threshold_s=0.5,
        )
    )
    original_clear = teleop._clear_disconnected_state
    both_old_clears_started = threading.Event()
    release_old_clears = threading.Event()
    clear_count_lock = threading.Lock()
    clear_count = 0

    def delayed_clear(expected_generation: int) -> None:
        nonlocal clear_count
        with clear_count_lock:
            clear_count += 1
            if clear_count == 2:
                both_old_clears_started.set()
        teleop._condition.release()
        try:
            release_old_clears.wait()
        finally:
            teleop._condition.acquire()
        original_clear(expected_generation)

    monkeypatch.setattr(teleop, "_clear_disconnected_state", delayed_clear)
    old_connect = ConnectCall(teleop)

    def receiver_is_bound() -> bool:
        receiver = teleop._receiver
        if receiver is None:
            return False
        try:
            return receiver.local_address == ("127.0.0.1", port)
        except TransportClosedError:
            return False

    wait_until(receiver_is_bound)
    disconnect_errors: list[BaseException] = []

    def disconnect_old_generation() -> None:
        try:
            teleop.disconnect()
        except BaseException as exc:
            disconnect_errors.append(exc)

    old_disconnect = threading.Thread(target=disconnect_old_generation, daemon=True)
    old_disconnect.start()
    replacement_client: VirtualHTSClient | None = None
    try:
        assert both_old_clears_started.wait(1.0)
        assert teleop._thread is None

        replacement_client = connect_with_frames(
            teleop,
            [make_open_frame(), make_open_frame()],
            interval_s=0.015,
        )
        posed = bend_finger(make_open_frame(), "index", 0.5)
        replacement_client.send(landmarks_line(posed))
        wait_until(lambda: teleop.get_action()["right_index_proximal_joint.pos"] > 0.1)

        release_old_clears.set()
        old_connect.thread.join(1.0)
        old_disconnect.join(1.0)

        assert not old_connect.thread.is_alive()
        assert not old_disconnect.is_alive()
        assert disconnect_errors == []
        assert isinstance(old_connect.error, RuntimeError)
        assert "cancelled" in str(old_connect.error)
        assert teleop.is_connected
        assert teleop.is_calibrated
        assert teleop.get_action()["right_index_proximal_joint.pos"] == pytest.approx(0.15)
    finally:
        release_old_clears.set()
        old_connect.thread.join(3.0)
        old_disconnect.join(3.0)
        teleop.disconnect()
        if replacement_client is not None:
            replacement_client.close()

    assert teleop._thread is None
    assert not any(thread.name == "quest3-revo2-input" for thread in threading.enumerate())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))


def test_startup_zero_requires_twenty_frames_and_half_second_receive_span() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(
        make_test_config(
            port,
            connect_calibration_timeout_s=2.0,
            min_stable_calibration_duration_s=0.5,
            min_new_landmark_frames=20,
        )
    )
    client = connect_with_frames(
        teleop,
        [make_open_frame() for _ in range(20)],
        interval_s=0.028,
    )
    try:
        assert teleop.is_connected
        assert teleop.is_calibrated
        assert teleop.get_action() == pytest.approx(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0))
        with pytest.raises(DeviceAlreadyConnectedError):
            teleop.connect()
        teleop.send_feedback({})
        with pytest.raises(ValueError):
            teleop.send_feedback({"unsupported": 1.0})
    finally:
        teleop.disconnect()
        teleop.disconnect()
        client.close()


def test_wrist_only_updates_do_not_advance_calibration_or_ema_and_actions_are_cached_copies() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port, min_stable_calibration_duration_s=0.02))
    call = ConnectCall(teleop)
    client = VirtualHTSClient(port)
    client.connect()
    client.send(wrist_line())
    client.send(landmarks_line(make_open_frame()))
    for _ in range(4):
        time.sleep(0.008)
        client.send(wrist_line())
    assert call.thread.is_alive()

    client.send(landmarks_line(make_open_frame()))
    call.join_success()
    try:
        posed = bend_finger(make_open_frame(), "index", 0.5)
        client.send(landmarks_line(posed))
        wait_until(
            lambda: teleop.get_action()["right_index_proximal_joint.pos"] > 0.1
        )
        first = teleop.get_action()
        second = teleop.get_action()
        assert first == pytest.approx(second)
        assert first is not second
        assert first["right_index_proximal_joint.pos"] == pytest.approx(0.15)

        first["right_index_proximal_joint.pos"] = 99.0
        client.send(wrist_line())
        time.sleep(0.02)
        assert teleop.get_action()["right_index_proximal_joint.pos"] == pytest.approx(0.15)

        client.send(landmarks_line(posed))
        wait_until(
            lambda: teleop.get_action()["right_index_proximal_joint.pos"] > 0.2
        )
        assert teleop.get_action()["right_index_proximal_joint.pos"] == pytest.approx(0.255)
    finally:
        teleop.disconnect()
        client.close()


def test_closed_hand_frame_resets_open_calibration_candidate_window() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port, min_stable_calibration_duration_s=0.02))
    call = ConnectCall(teleop)
    client = VirtualHTSClient(port)
    client.connect()
    client.send(wrist_line())
    client.send(landmarks_line(make_open_frame()))
    time.sleep(0.025)
    client.send(landmarks_line(bend_finger(make_open_frame(), "index", 0.4)))
    client.send(landmarks_line(make_open_frame()))
    time.sleep(0.025)
    assert call.thread.is_alive()

    client.send(landmarks_line(make_open_frame()))
    call.join_success()
    teleop.disconnect()
    client.close()


def test_calibration_standard_deviation_rejects_unstable_open_window() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port, min_stable_calibration_duration_s=0.02))
    call = ConnectCall(teleop)
    client = VirtualHTSClient(port)
    client.connect()
    client.send(wrist_line())
    client.send(landmarks_line(make_open_frame()))
    time.sleep(0.025)
    slightly_flexed = bend_finger(make_open_frame(), "index", 0.1)
    client.send(landmarks_line(slightly_flexed))
    time.sleep(0.01)
    assert call.thread.is_alive()

    time.sleep(0.015)
    client.send(landmarks_line(slightly_flexed))
    call.join_success()
    teleop.disconnect()
    client.close()


def test_left_hand_packets_are_ignored_until_right_hand_calibrates() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port))
    call = ConnectCall(teleop)
    client = VirtualHTSClient(port)
    client.connect()
    client.send(wrist_line().replace("Right", "Left"))
    client.send(landmarks_line(make_open_frame()).replace("Right", "Left"))
    time.sleep(0.02)
    assert call.thread.is_alive()

    client.send(wrist_line())
    client.send(landmarks_line(make_open_frame()))
    time.sleep(0.015)
    client.send(landmarks_line(make_open_frame()))
    call.join_success()
    teleop.disconnect()
    client.close()


def test_empty_vr_preflight_disconnect_is_ignored_before_telemetry() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port))
    call = ConnectCall(teleop)
    wait_until(lambda: teleop._receiver is not None)

    preflight = VirtualHTSClient(port)
    preflight.connect()
    preflight.close()
    time.sleep(0.02)
    assert call.thread.is_alive()

    client = VirtualHTSClient(port)
    try:
        client.connect()
        client.send(wrist_line())
        client.send(landmarks_line(make_open_frame()))
        time.sleep(0.015)
        client.send(landmarks_line(make_open_frame()))
        call.join_success()
        assert teleop.is_connected
        assert teleop.is_calibrated
    finally:
        teleop.disconnect()
        client.close()


def test_partial_vr_preflight_disconnect_is_terminal() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port))
    call = ConnectCall(teleop)
    wait_until(lambda: teleop._receiver is not None)

    client = VirtualHTSClient(port)
    try:
        client.connect()
        client.send_partial(b"Right wrist:, 0")
        client.close()
        call.thread.join(0.25)
        assert not call.thread.is_alive()
        assert isinstance(call.error, RuntimeError)
        assert isinstance(call.error.__cause__, TransportDisconnectedError)
    finally:
        teleop.disconnect()
        client.close()


def test_partial_client_disconnect_is_terminal_before_another_client_line() -> None:
    port = unused_local_port()
    receiver = _StrictTCPServerLineReceiver(
        TCPServerConfig(host="127.0.0.1", port=port, accept_timeout_s=0.5, read_timeout_s=0.5)
    )
    receiver.open()
    partial_client = VirtualHTSClient(port)
    complete_client = VirtualHTSClient(port)
    try:
        partial_client.connect()
        complete_client.connect()
        receiver._accept_ready_clients()
        assert len(receiver._client_sockets) == 2
        partial_client.send_partial(b"Right wrist:, 0")
        partial_socket = server_socket_for_client(receiver, partial_client)
        complete_socket = server_socket_for_client(receiver, complete_client)
        wait_until_sockets_ready([partial_socket])
        assert not receiver._drain_ready_client(partial_socket)
        assert receiver._client_buffers[partial_socket] == b"Right wrist:, 0"

        complete_client.send("complete")
        partial_client.close()
        wait_until_sockets_ready([partial_socket, complete_socket])

        with pytest.raises(TransportDisconnectedError):
            next(receiver.iter_lines())
    finally:
        receiver.close()
        partial_client.close()
        complete_client.close()


def test_post_telemetry_disconnect_is_terminal_before_another_client_line() -> None:
    port = unused_local_port()
    receiver = _StrictTCPServerLineReceiver(
        TCPServerConfig(host="127.0.0.1", port=port, accept_timeout_s=0.5, read_timeout_s=0.5)
    )
    receiver.open()
    telemetry_client = VirtualHTSClient(port)
    preflight_client = VirtualHTSClient(port)
    try:
        telemetry_client.connect()
        receiver._accept_ready_clients()
        telemetry_socket = server_socket_for_client(receiver, telemetry_client)
        telemetry_client.send("first")
        wait_until_sockets_ready([telemetry_socket])
        lines = receiver.iter_lines()
        assert next(lines) == "first"

        preflight_client.connect()
        receiver._accept_ready_clients()
        preflight_socket = server_socket_for_client(receiver, preflight_client)
        preflight_client.close()
        telemetry_client.send("second")
        wait_until_sockets_ready([preflight_socket, telemetry_socket])

        with pytest.raises(TransportDisconnectedError):
            next(lines)
    finally:
        receiver.close()
        telemetry_client.close()
        preflight_client.close()


def test_stale_landmark_failure_is_chained_from_strict_read_timeout() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(
        make_test_config(
            port,
            landmark_stale_threshold_s=0.05,
            min_stable_calibration_duration_s=0.005,
        )
    )
    client = connect_with_frames(
        teleop,
        [make_open_frame(), make_open_frame()],
        interval_s=0.01,
    )
    time.sleep(0.08)
    try:
        with pytest.raises(RuntimeError, match="stale") as exc_info:
            teleop.get_action()
        assert isinstance(exc_info.value.__cause__, TransportTimeoutError)
    finally:
        teleop.disconnect()
        client.close()


def test_disconnect_is_a_terminal_background_failure_without_reconnect() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port))
    client = connect_with_frames(
        teleop,
        [make_open_frame(), make_open_frame()],
        interval_s=0.015,
    )
    client.close()

    def disconnected() -> bool:
        try:
            teleop.get_action()
        except RuntimeError as exc:
            return isinstance(exc.__cause__, TransportDisconnectedError)
        return False

    wait_until(disconnected)
    with pytest.raises(RuntimeError) as exc_info:
        teleop.get_action()
    assert isinstance(exc_info.value.__cause__, TransportDisconnectedError)
    teleop.disconnect()


@pytest.mark.parametrize(
    ("lines", "cause_type"),
    (
        (["malformed"], ParseError),
        (
            [
                wrist_line(),
                landmarks_line(
                    with_points(
                        make_open_frame(),
                        {next(iter(make_open_frame().get_finger("index"))): (math.nan, 0.0, 0.0)},
                    )
                ),
            ],
            RetargetingGeometryError,
        ),
        (
            [
                wrist_line(),
                landmarks_line(
                    with_points(
                        make_open_frame(),
                        {next(iter(make_open_frame().get_finger("index"))): (math.inf, 0.0, 0.0)},
                    )
                ),
            ],
            RetargetingGeometryError,
        ),
    ),
    ids=("malformed", "nan", "infinity"),
)
def test_malformed_and_nonfinite_input_fail_connect_strictly(lines, cause_type) -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(make_test_config(port))
    client = VirtualHTSClient(port)

    def send_lines() -> None:
        client.connect()
        for line in lines:
            client.send(line)

    sender = threading.Thread(target=send_lines, daemon=True)
    sender.start()
    with pytest.raises(RuntimeError, match="input failed") as exc_info:
        teleop.connect()
    sender.join(1.0)
    assert isinstance(exc_info.value.__cause__, cause_type)
    assert not teleop.is_connected
    assert not teleop.is_calibrated
    client.close()


def test_shortened_connection_timeout_fails_without_waiting_production_default() -> None:
    teleop = Quest3Revo2(
        make_test_config(
            unused_local_port(),
            connect_calibration_timeout_s=0.05,
            landmark_stale_threshold_s=0.02,
        )
    )

    started = time.monotonic()
    with pytest.raises(RuntimeError) as exc_info:
        teleop.connect()

    assert time.monotonic() - started < 0.5
    assert isinstance(exc_info.value.__cause__, (TimeoutError, TransportTimeoutError))
    assert not teleop.is_connected


def test_shortened_calibration_deadline_fails_with_connected_client() -> None:
    port = unused_local_port()
    teleop = Quest3Revo2(
        make_test_config(
            port,
            connect_calibration_timeout_s=0.08,
            landmark_stale_threshold_s=1.0,
            min_new_landmark_frames=20,
            min_stable_calibration_duration_s=0.5,
        )
    )
    client = VirtualHTSClient(port)

    def send_one_frame() -> None:
        client.connect()
        client.send(wrist_line())
        client.send(landmarks_line(make_open_frame()))

    sender = threading.Thread(target=send_one_frame, daemon=True)
    sender.start()
    with pytest.raises(RuntimeError, match="calibration timed out") as exc_info:
        teleop.connect()
    sender.join(1.0)
    assert isinstance(exc_info.value.__cause__, TimeoutError)
    assert not teleop.is_connected
    assert not teleop.is_calibrated
    client.close()
