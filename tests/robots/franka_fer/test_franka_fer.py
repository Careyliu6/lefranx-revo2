import socket
import threading
import time
from dataclasses import dataclass, is_dataclass

import numpy as np
import pytest

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.franka_fer import FrankaFER, FrankaFERConfig


def _state_line(
    *,
    sequence: int = 1,
    monotonic_ns: int = 1_000,
    mode: str = "IDLE",
    q: tuple[float, ...] = (0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0),
    dq: tuple[float, ...] = (0.0,) * 7,
    o_t_ee: np.ndarray | None = None,
    f_t_ee: np.ndarray | None = None,
    f_t_ne: np.ndarray | None = None,
    ne_t_ee: np.ndarray | None = None,
) -> bytes:
    identity = np.eye(4, dtype=np.float64)
    transforms = (
        identity if o_t_ee is None else o_t_ee,
        identity if f_t_ee is None else f_t_ee,
        identity if f_t_ne is None else f_t_ne,
        identity if ne_t_ee is None else ne_t_ee,
    )
    tokens = [
        "FRANKA/1",
        "STATE",
        str(sequence),
        str(monotonic_ns),
        mode,
        *(repr(value) for value in q),
        *(repr(value) for value in dq),
    ]
    for transform in transforms:
        tokens.extend(repr(float(value)) for value in transform.flatten(order="F"))
    return (" ".join(tokens) + "\n").encode()


def _mutate_state_token(index: int, value: str) -> bytes:
    tokens = _state_line(sequence=2, monotonic_ns=2_000).decode().split()
    tokens[index] = value
    return (" ".join(tokens) + "\n").encode()


@dataclass(frozen=True)
class _Exchange:
    reply_chunks: tuple[bytes, ...] = ()
    delay_s: float = 0.0
    close_after_request: bool = False


class _FakeFrankaServer:
    def __init__(self, exchanges: list[_Exchange]) -> None:
        self._exchanges = exchanges
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 5000))
        self._listener.listen()
        self._listener.settimeout(0.05)
        self.requests: list[bytes] = []
        self.connection_count = 0
        self.eof_count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "_FakeFrankaServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        self._listener.close()
        self._thread.join(timeout=1.0)
        assert not self._thread.is_alive()

    def _run(self) -> None:
        exchange_index = 0
        while not self._stop.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            self.connection_count += 1
            with connection:
                connection.settimeout(0.05)
                buffer = bytearray()
                while not self._stop.is_set():
                    try:
                        chunk = connection.recv(4096)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        self.eof_count += 1
                        break
                    buffer.extend(chunk)
                    while b"\n" in buffer:
                        raw_line, _, remainder = buffer.partition(b"\n")
                        buffer = bytearray(remainder)
                        self.requests.append(bytes(raw_line) + b"\n")
                        if exchange_index >= len(self._exchanges):
                            continue
                        exchange = self._exchanges[exchange_index]
                        exchange_index += 1
                        if exchange.delay_s:
                            time.sleep(exchange.delay_s)
                        for reply_chunk in exchange.reply_chunks:
                            try:
                                connection.sendall(reply_chunk)
                            except OSError:
                                break
                        if exchange.close_after_request:
                            break
                    else:
                        continue
                    break


def test_connect_uses_one_socket_and_requires_idle_state() -> None:
    exchanges = [
        _Exchange((_state_line(),)),
        _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
    ]
    with _FakeFrankaServer(exchanges) as server:
        robot = FrankaFER(FrankaFERConfig(server_ip="127.0.0.1"))

        robot.connect()
        try:
            time.sleep(0.05)
            assert server.connection_count == 1
            assert server.requests == [b"FRANKA/1 GET_STATE\n"]
        finally:
            if robot.is_connected:
                robot.disconnect()


def test_config_has_only_strict_loopback_protocol_defaults() -> None:
    config = FrankaFERConfig()

    assert config.type == "franka_fer"
    assert config.server_ip == "127.0.0.1"
    assert config.server_port == 5000
    assert config.socket_timeout_s == 1.0
    assert config.home_position == [
        0,
        -1.3089969389957472,
        0,
        -2.8797932657906435,
        0,
        3.141592653589793,
        0,
    ]
    assert not hasattr(config, "cameras")
    assert not hasattr(config, "max_relative_target")


@pytest.mark.parametrize(
    ("override", "message"),
    (
        ({"server_ip": "172.16.0.2"}, "loopback"),
        ({"server_ip": "not-an-ip"}, "loopback"),
        ({"server_ip": "::1"}, "IPv4"),
        ({"server_port": 5001}, "5000"),
        ({"socket_timeout_s": 0.0}, "socket_timeout_s"),
        ({"socket_timeout_s": float("nan")}, "socket_timeout_s"),
    ),
)
def test_config_rejects_nonlocal_or_invalid_transport(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FrankaFERConfig(**override)


def test_disconnected_robot_exposes_exact_features_and_never_fabricates_data() -> None:
    robot = FrankaFER(FrankaFERConfig())
    action_fields = {f"joint_{index}.pos": float for index in range(7)}
    observation_fields = {
        **action_fields,
        **{f"joint_{index}.vel": float for index in range(7)},
        "server.state_seq": int,
        "server.monotonic_ns": int,
        "server.mode": str,
        **{
            f"{name}.r{row}c{column}": float
            for name in ("O_T_EE", "F_T_EE", "F_T_NE", "NE_T_EE")
            for row in range(4)
            for column in range(4)
        },
    }

    assert robot.action_features == action_fields
    assert robot.observation_features == observation_fields
    assert not robot.is_connected
    assert robot.is_calibrated

    with pytest.raises(DeviceNotConnectedError):
        robot.get_state()
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    with pytest.raises(DeviceNotConnectedError):
        robot.home()
    with pytest.raises(DeviceNotConnectedError):
        robot.send_action(dict.fromkeys(action_fields, 0.0))
    with pytest.raises(DeviceNotConnectedError):
        robot.disconnect()


def test_connect_rejects_non_idle_state_and_closes_the_socket() -> None:
    with _FakeFrankaServer([_Exchange((_state_line(mode="CONTROL"),))]) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))

        with pytest.raises(RuntimeError, match="IDLE"):
            robot.connect()

        assert not robot.is_connected
        assert server.connection_count == 1
        assert server.requests == [b"FRANKA/1 GET_STATE\n"]


def test_connect_rejects_a_second_connection_attempt() -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        with pytest.raises(DeviceAlreadyConnectedError):
            robot.connect()

        robot.disconnect()


def test_buffered_client_handles_fragmented_and_coalesced_state_lines() -> None:
    state_1 = _state_line(sequence=1, monotonic_ns=1_000)
    state_2 = _state_line(sequence=2, monotonic_ns=2_000)
    state_3 = _state_line(sequence=3, monotonic_ns=3_000)
    with _FakeFrankaServer(
        [
            _Exchange((state_1[:17], state_1[17:113], state_1[113:])),
            _Exchange((state_2 + state_3,)),
            _Exchange(),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        second = robot.get_state()
        third = robot.get_state()
        robot.disconnect()

        assert (second.state_seq, third.state_seq) == (2, 3)
        assert server.connection_count == 1
        assert server.requests == [
            b"FRANKA/1 GET_STATE\n",
            b"FRANKA/1 GET_STATE\n",
            b"FRANKA/1 GET_STATE\n",
            b"FRANKA/1 DISCONNECT\n",
        ]


def test_state_is_typed_and_observation_uses_normal_matrix_coordinates() -> None:
    o_t_ee = np.eye(4, dtype=np.float64)
    o_t_ee[:3, 3] = [0.1, 0.2, 0.3]
    f_t_ne = np.eye(4, dtype=np.float64)
    f_t_ne[:3, 3] = [1.0, 0.0, 0.0]
    ne_t_ee = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    f_t_ee = f_t_ne @ ne_t_ee
    q = (0.1, -1.1, 0.2, -2.1, 0.3, 3.1, 0.4)
    dq = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07)
    state_2 = _state_line(
        sequence=2,
        monotonic_ns=2_345,
        q=q,
        dq=dq,
        o_t_ee=o_t_ee,
        f_t_ee=f_t_ee,
        f_t_ne=f_t_ne,
        ne_t_ee=ne_t_ee,
    )
    state_3 = _state_line(
        sequence=3,
        monotonic_ns=3_456,
        q=q,
        dq=dq,
        o_t_ee=o_t_ee,
        f_t_ee=f_t_ee,
        f_t_ne=f_t_ne,
        ne_t_ee=ne_t_ee,
    )
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((state_2,)),
            _Exchange((state_3,)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        state = robot.get_state()
        observation = robot.get_observation()
        robot.disconnect()

    assert is_dataclass(state)
    assert state.__class__.__name__ == "FrankaState"
    assert state.q.dtype == np.float64
    assert state.dq.dtype == np.float64
    assert state.q.shape == (7,)
    assert state.O_T_EE.shape == (4, 4)
    np.testing.assert_array_equal(state.q, q)
    np.testing.assert_array_equal(state.dq, dq)
    np.testing.assert_array_equal(state.O_T_EE, o_t_ee)
    np.testing.assert_array_equal(state.F_T_EE, f_t_ee)
    np.testing.assert_array_equal(state.F_T_NE, f_t_ne)
    np.testing.assert_array_equal(state.NE_T_EE, ne_t_ee)
    assert observation["server.state_seq"] == 3
    assert observation["server.monotonic_ns"] == 3_456
    assert observation["server.mode"] == "IDLE"
    assert observation["O_T_EE.r0c3"] == pytest.approx(0.1)
    assert observation["O_T_EE.r2c3"] == pytest.approx(0.3)
    assert observation["NE_T_EE.r0c1"] == pytest.approx(-1.0)
    assert observation["NE_T_EE.r1c3"] == pytest.approx(2.0)
    assert set(observation) == set(robot.observation_features)


@pytest.mark.parametrize(
    ("bad_reply", "message"),
    (
        (_state_line(sequence=2, monotonic_ns=2_000).rsplit(b" ", 1)[0] + b"\n", "83"),
        (_mutate_state_token(2, "not-an-integer"), "sequence"),
        (_mutate_state_token(4, "UNKNOWN"), "mode"),
        (_mutate_state_token(5, "nan"), "finite"),
        (_mutate_state_token(5, "2.7502"), "joint"),
        (_mutate_state_token(22, "0.25"), "homogeneous"),
        (_mutate_state_token(19, "-1.0"), "right-handed"),
        (_mutate_state_token(47, "1.0"), "F_T_EE"),
    ),
)
def test_state_parser_rejects_malformed_or_physically_invalid_state(bad_reply: bytes, message: str) -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((bad_reply,)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        with pytest.raises(RuntimeError, match=message):
            robot.get_state()

        robot.disconnect()


@pytest.mark.parametrize(
    ("reply", "exception", "message"),
    (
        (b"FRANKA/1 ERROR LIBFRANKA_FAILURE\n", RuntimeError, "LIBFRANKA_FAILURE"),
        (b"NOT-FRANKA\n", RuntimeError, "reply"),
        (b"\xff\n", RuntimeError, "UTF-8"),
        (b"x" * 4097 + b"\n", RuntimeError, "4096"),
    ),
)
def test_connect_propagates_server_and_protocol_errors(
    reply: bytes, exception: type[BaseException], message: str
) -> None:
    with _FakeFrankaServer([_Exchange((reply,))]):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.1))

        with pytest.raises(exception, match=message):
            robot.connect()

        assert not robot.is_connected


def test_state_line_must_physically_start_with_protocol_prefix() -> None:
    with _FakeFrankaServer(
        [
            _Exchange((b" " + _state_line(),)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.1))
        try:
            with pytest.raises(RuntimeError, match="reply"):
                robot.connect()
        finally:
            if robot.is_connected:
                robot.disconnect()


def test_connect_raises_on_socket_eof() -> None:
    with _FakeFrankaServer([_Exchange(close_after_request=True)]):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.1))

        with pytest.raises(ConnectionError, match="EOF"):
            robot.connect()

        assert not robot.is_connected


def test_connect_raises_on_reply_timeout() -> None:
    with _FakeFrankaServer([_Exchange()]):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.05))

        with pytest.raises(TimeoutError, match="timed out"):
            robot.connect()

        assert not robot.is_connected


def test_identical_idle_state_may_repeat_but_new_state_must_advance_time() -> None:
    state_1 = _state_line(sequence=1, monotonic_ns=1_000)
    with _FakeFrankaServer(
        [
            _Exchange((state_1,)),
            _Exchange((state_1,)),
            _Exchange((_state_line(sequence=2, monotonic_ns=2_000),)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        repeated = robot.get_state()
        advanced = robot.get_state()
        robot.disconnect()

    assert repeated.state_seq == 1
    assert advanced.state_seq == 2


@pytest.mark.parametrize(
    ("reply", "message"),
    (
        (
            _state_line(
                sequence=1,
                monotonic_ns=1_000,
                q=(0.1, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0),
            ),
            "changed",
        ),
        (_state_line(sequence=0, monotonic_ns=2_000), "regression"),
        (_state_line(sequence=2, monotonic_ns=999), "monotonic"),
        (_state_line(sequence=2, monotonic_ns=1_000), "monotonic"),
    ),
)
def test_state_rejects_repeated_changed_or_nonmonotonic_samples(reply: bytes, message: str) -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(sequence=1, monotonic_ns=1_000),)),
            _Exchange((reply,)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        with pytest.raises(RuntimeError, match=message):
            robot.get_state()

        robot.disconnect()


def test_repeated_control_state_is_rejected_as_stale() -> None:
    control_state = _state_line(sequence=2, monotonic_ns=2_000, mode="CONTROL")
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((control_state,)),
            _Exchange((control_state,)),
            _Exchange((b"FRANKA/1 OK STOP\n",)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()
        robot.get_state()

        with pytest.raises(RuntimeError, match="stale"):
            robot.get_state()

        robot.disconnect()


def test_home_sends_no_target_waits_without_short_timeout_then_restores_it() -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",), delay_s=0.06),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",), delay_s=0.06),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.03))
        robot.connect()

        robot.home()
        with pytest.raises(TimeoutError, match="timed out"):
            robot.disconnect()

        assert not robot.is_connected
        assert server.requests == [
            b"FRANKA/1 GET_STATE\n",
            b"FRANKA/1 HOME\n",
            b"FRANKA/1 DISCONNECT\n",
        ]


def test_first_action_starts_control_lazily_and_later_actions_only_set_position() -> None:
    first_values = (0.25, -1.0, 0.5, -2.0, 0.0, 3.0, -0.25)
    second_values = (0.5, -1.1, 0.25, -2.1, 0.1, 3.1, -0.5)
    first_action = {f"joint_{index}.pos": value for index, value in enumerate(first_values)}
    second_action = {f"joint_{index}.pos": value for index, value in enumerate(second_values)}
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",)),
            _Exchange((b"FRANKA/1 ", b"OK START_CONTROL\n")),
            _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
            _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
            _Exchange((b"FRANKA/1 OK STOP\n",)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()
        robot.home()

        returned_first = robot.send_action(first_action)
        returned_second = robot.send_action(second_action)
        robot.disconnect()

    assert returned_first == first_action
    assert returned_second == second_action
    assert server.requests == [
        b"FRANKA/1 GET_STATE\n",
        b"FRANKA/1 HOME\n",
        b"FRANKA/1 START_CONTROL\n",
        b"FRANKA/1 SET_POSITION 0.25 -1.0 0.5 -2.0 0.0 3.0 -0.25\n",
        b"FRANKA/1 SET_POSITION 0.5 -1.1 0.25 -2.1 0.1 3.1 -0.5\n",
        b"FRANKA/1 STOP\n",
        b"FRANKA/1 DISCONNECT\n",
    ]


def test_action_is_validated_completely_before_start_control() -> None:
    valid = {f"joint_{index}.pos": value for index, value in enumerate((0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0))}
    invalid_actions = [
        {key: value for key, value in valid.items() if key != "joint_6.pos"},
        {**valid, "unexpected": 0.0},
        {**valid, "joint_0.pos": float("nan")},
        {**valid, "joint_3.pos": 0.0},
        {**valid, "joint_5.pos": "not-a-number"},
    ]
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()
        robot.home()

        for invalid_action in invalid_actions:
            with pytest.raises((TypeError, ValueError)):
                robot.send_action(invalid_action)

        robot.disconnect()

    assert server.requests == [
        b"FRANKA/1 GET_STATE\n",
        b"FRANKA/1 HOME\n",
        b"FRANKA/1 DISCONNECT\n",
    ]


def test_start_control_reply_timeout_aborts_the_uncertain_session() -> None:
    action = {
        f"joint_{index}.pos": value for index, value in enumerate((0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0))
    }
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",)),
            _Exchange(),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.03))
        robot.connect()
        robot.home()
        try:
            with pytest.raises(TimeoutError, match="timed out"):
                robot.send_action(action)

            assert not robot.is_connected
            deadline = time.monotonic() + 0.2
            while server.eof_count == 0 and time.monotonic() < deadline:
                time.sleep(0.001)
            assert server.eof_count == 1
        finally:
            if robot.is_connected:
                robot.disconnect()

    assert server.requests == [
        b"FRANKA/1 GET_STATE\n",
        b"FRANKA/1 HOME\n",
        b"FRANKA/1 START_CONTROL\n",
    ]


def test_set_position_server_error_propagates_and_disconnect_stops_control() -> None:
    action = {
        f"joint_{index}.pos": value for index, value in enumerate((0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0))
    }
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",)),
            _Exchange((b"FRANKA/1 OK START_CONTROL\n",)),
            _Exchange((b"FRANKA/1 ERROR COMMAND_TIMEOUT\n",)),
            _Exchange((b"FRANKA/1 OK STOP\n",)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()
        robot.home()

        with pytest.raises(RuntimeError, match="COMMAND_TIMEOUT"):
            robot.send_action(action)

        robot.disconnect()

    assert server.requests[-2:] == [
        b"FRANKA/1 STOP\n",
        b"FRANKA/1 DISCONNECT\n",
    ]


def test_idle_disconnect_sends_only_disconnect_and_closes_locally() -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        robot.disconnect()

        assert not robot.is_connected
        assert server.requests == [
            b"FRANKA/1 GET_STATE\n",
            b"FRANKA/1 DISCONNECT\n",
        ]


def test_disconnect_attempts_disconnect_after_stop_error_and_raises_first_error() -> None:
    action = {
        f"joint_{index}.pos": value for index, value in enumerate((0.0, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0))
    }
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange((b"FRANKA/1 OK HOME\n",)),
            _Exchange((b"FRANKA/1 OK START_CONTROL\n",)),
            _Exchange((b"FRANKA/1 OK SET_POSITION\n",)),
            _Exchange((b"FRANKA/1 ERROR RUCKIG_FAILURE\n",)),
            _Exchange((b"FRANKA/1 OK DISCONNECT\n",)),
        ]
    ) as server:
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()
        robot.home()
        robot.send_action(action)

        with pytest.raises(RuntimeError, match="RUCKIG_FAILURE"):
            robot.disconnect()

        assert not robot.is_connected
        assert server.requests[-2:] == [
            b"FRANKA/1 STOP\n",
            b"FRANKA/1 DISCONNECT\n",
        ]


def test_disconnect_closes_locally_when_server_drops_the_reply() -> None:
    with _FakeFrankaServer(
        [
            _Exchange((_state_line(),)),
            _Exchange(close_after_request=True),
        ]
    ):
        robot = FrankaFER(FrankaFERConfig(socket_timeout_s=0.2))
        robot.connect()

        with pytest.raises(ConnectionError, match="EOF"):
            robot.disconnect()

        assert not robot.is_connected
