import socket
from dataclasses import dataclass
from functools import cached_property
from numbers import Real
from typing import Any, Literal

import numpy as np

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .franka_fer_config import FrankaFERConfig

MAX_LINE_BYTES = 4096
STATE_TOKEN_COUNT = 83
TRANSFORM_TOLERANCE = 1e-6
FR3_LOWER_LIMITS = np.array(
    [-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, 0.54092, -3.0196],
    dtype=np.float64,
)
FR3_UPPER_LIMITS = np.array(
    [2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196],
    dtype=np.float64,
)
ACTION_FIELDS = tuple(f"joint_{index}.pos" for index in range(7))
TRANSFORM_NAMES = ("O_T_EE", "F_T_EE", "F_T_NE", "NE_T_EE")
FrankaMode = Literal["IDLE", "HOMING", "CONTROL"]


class FrankaProtocolError(RuntimeError):
    pass


class FrankaServerError(FrankaProtocolError):
    pass


class FrankaStateError(FrankaProtocolError):
    pass


@dataclass(frozen=True)
class FrankaState:
    """Validated server sample.

    The four libfranka arrays are reconstructed from protocol column-major
    storage into normal NumPy ``matrix[row, column]`` coordinates.
    """

    state_seq: int
    monotonic_ns: int
    mode: FrankaMode
    q: np.ndarray
    dq: np.ndarray
    O_T_EE: np.ndarray
    F_T_EE: np.ndarray
    F_T_NE: np.ndarray
    NE_T_EE: np.ndarray


class _BufferedLineClient:
    def __init__(self, host: str, port: int, timeout_s: float) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout_s)
            sock.connect((host, port))
        except BaseException:
            sock.close()
            raise
        self._socket = sock
        self._buffer = bytearray()

    def set_timeout(self, timeout_s: float | None) -> None:
        self._socket.settimeout(timeout_s)

    def request(self, command: str) -> str:
        encoded = (command + "\n").encode("ascii")
        if len(encoded) - 1 > MAX_LINE_BYTES:
            raise FrankaProtocolError(f"request exceeds the {MAX_LINE_BYTES}-byte physical-line limit")
        try:
            self._socket.sendall(encoded)
        except TimeoutError as exc:
            raise TimeoutError("Franka request timed out") from exc
        except OSError as exc:
            raise ConnectionError("failed to send Franka request") from exc
        return self._read_line()

    def _read_line(self) -> str:
        while True:
            newline_index = self._buffer.find(b"\n")
            if newline_index >= 0:
                if newline_index > MAX_LINE_BYTES:
                    raise FrankaProtocolError(f"reply exceeds the {MAX_LINE_BYTES}-byte physical-line limit")
                raw_line = bytes(self._buffer[:newline_index])
                del self._buffer[: newline_index + 1]
                try:
                    return raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise FrankaProtocolError("reply is not valid UTF-8") from exc
            if len(self._buffer) > MAX_LINE_BYTES:
                raise FrankaProtocolError(f"reply exceeds the {MAX_LINE_BYTES}-byte physical-line limit")
            try:
                chunk = self._socket.recv(MAX_LINE_BYTES)
            except TimeoutError as exc:
                raise TimeoutError("Franka reply timed out") from exc
            except OSError as exc:
                raise ConnectionError("failed to receive Franka reply") from exc
            if not chunk:
                raise ConnectionError("Franka socket reached EOF before a complete reply")
            self._buffer.extend(chunk)

    def close(self) -> None:
        self._socket.close()


def _raise_if_server_error(line: str) -> None:
    if not line.startswith("FRANKA/1 "):
        raise FrankaProtocolError(f"reply does not start with FRANKA/1: {line!r}")
    tokens = line.split()
    if len(tokens) >= 2 and tokens[:2] == ["FRANKA/1", "ERROR"]:
        if len(tokens) != 3:
            raise FrankaProtocolError(f"malformed Franka error reply: {line!r}")
        raise FrankaServerError(f"Franka server error: {tokens[2]}")


def _parse_nonnegative_integer(token: str, field: str) -> int:
    try:
        value = int(token)
    except ValueError as exc:
        raise FrankaStateError(f"state {field} must be an integer") from exc
    if value < 0:
        raise FrankaStateError(f"state {field} must be nonnegative")
    return value


def _validate_transform(name: str, transform: np.ndarray) -> None:
    if not np.allclose(
        transform[3],
        np.array([0.0, 0.0, 0.0, 1.0]),
        rtol=0.0,
        atol=TRANSFORM_TOLERANCE,
    ):
        raise FrankaStateError(f"{name} is not a homogeneous transform")
    rotation = transform[:3, :3]
    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        rtol=0.0,
        atol=TRANSFORM_TOLERANCE,
    ):
        raise FrankaStateError(f"{name} rotation is not orthonormal")
    if not np.isclose(
        np.linalg.det(rotation),
        1.0,
        rtol=0.0,
        atol=TRANSFORM_TOLERANCE,
    ):
        raise FrankaStateError(f"{name} rotation is not right-handed")


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _parse_state(line: str) -> FrankaState:
    _raise_if_server_error(line)
    tokens = line.split()
    if len(tokens) != STATE_TOKEN_COUNT:
        raise FrankaStateError(
            f"state reply must contain exactly {STATE_TOKEN_COUNT} tokens, got {len(tokens)}"
        )
    if tokens[:2] != ["FRANKA/1", "STATE"]:
        raise FrankaProtocolError(f"unexpected Franka state reply: {line!r}")

    state_seq = _parse_nonnegative_integer(tokens[2], "sequence")
    monotonic_ns = _parse_nonnegative_integer(tokens[3], "monotonic timestamp")
    mode = tokens[4]
    if mode not in ("IDLE", "HOMING", "CONTROL"):
        raise FrankaStateError(f"invalid Franka state mode: {mode!r}")

    try:
        numeric = np.array([float(token) for token in tokens[5:]], dtype=np.float64)
    except ValueError as exc:
        raise FrankaStateError("state contains a non-numeric value") from exc
    if not np.all(np.isfinite(numeric)):
        raise FrankaStateError("every state number must be finite")

    q = _readonly(numeric[:7].copy())
    dq = _readonly(numeric[7:14].copy())
    if np.any(q < FR3_LOWER_LIMITS) or np.any(q > FR3_UPPER_LIMITS):
        raise FrankaStateError("state joint position exceeds an FR3 hard limit")

    transforms: dict[str, np.ndarray] = {}
    offset = 14
    for name in TRANSFORM_NAMES:
        transform = numeric[offset : offset + 16].reshape((4, 4), order="F").copy()
        _validate_transform(name, transform)
        transforms[name] = _readonly(transform)
        offset += 16

    if not np.allclose(
        transforms["F_T_EE"],
        transforms["F_T_NE"] @ transforms["NE_T_EE"],
        rtol=0.0,
        atol=TRANSFORM_TOLERANCE,
    ):
        raise FrankaStateError("F_T_EE does not equal F_T_NE @ NE_T_EE")

    return FrankaState(
        state_seq=state_seq,
        monotonic_ns=monotonic_ns,
        mode=mode,
        q=q,
        dq=dq,
        O_T_EE=transforms["O_T_EE"],
        F_T_EE=transforms["F_T_EE"],
        F_T_NE=transforms["F_T_NE"],
        NE_T_EE=transforms["NE_T_EE"],
    )


def _same_state_payload(first: FrankaState, second: FrankaState) -> bool:
    return (
        first.monotonic_ns == second.monotonic_ns
        and first.mode == second.mode
        and np.array_equal(first.q, second.q)
        and np.array_equal(first.dq, second.dq)
        and all(np.array_equal(getattr(first, name), getattr(second, name)) for name in TRANSFORM_NAMES)
    )


class FrankaFER(Robot):
    """Strict Python client for the localhost ``FRANKA/1`` server protocol."""

    config_class = FrankaFERConfig
    name = "franka_fer"

    def __init__(self, config: FrankaFERConfig):
        super().__init__(config)
        self.config = config
        self._client: _BufferedLineClient | None = None
        self._mode: FrankaMode | None = None
        self._last_state: FrankaState | None = None

    @cached_property
    def observation_features(self) -> dict[str, type]:
        return {
            **{f"joint_{index}.pos": float for index in range(7)},
            **{f"joint_{index}.vel": float for index in range(7)},
            "server.state_seq": int,
            "server.monotonic_ns": int,
            "server.mode": str,
            **{
                f"{name}.r{row}c{column}": float
                for name in TRANSFORM_NAMES
                for row in range(4)
                for column in range(4)
            },
        }

    @cached_property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(ACTION_FIELDS, float)

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        client = _BufferedLineClient(
            self.config.server_ip,
            self.config.server_port,
            self.config.socket_timeout_s,
        )
        self._client = client
        self._last_state = None
        self._mode = None
        try:
            state = self.get_state()
            if state.mode != "IDLE":
                raise FrankaStateError(f"connect requires server mode IDLE, got {state.mode}")
        except BaseException:
            client.close()
            self._client = None
            self._last_state = None
            self._mode = None
            raise

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        self._require_client()

    def home(self) -> None:
        client = self._require_client()
        client.set_timeout(None)
        try:
            self._request_ok("HOME")
        finally:
            client.set_timeout(self.config.socket_timeout_s)
        self._mode = "IDLE"

    def get_state(self) -> FrankaState:
        client = self._require_client()
        state = _parse_state(client.request("FRANKA/1 GET_STATE"))
        self._validate_state_order(state)
        self._last_state = state
        self._mode = state.mode
        return state

    def get_observation(self) -> dict[str, Any]:
        state = self.get_state()
        observation: dict[str, Any] = {
            **{f"joint_{index}.pos": float(value) for index, value in enumerate(state.q)},
            **{f"joint_{index}.vel": float(value) for index, value in enumerate(state.dq)},
            "server.state_seq": state.state_seq,
            "server.monotonic_ns": state.monotonic_ns,
            "server.mode": state.mode,
        }
        for name in TRANSFORM_NAMES:
            transform = getattr(state, name)
            for row in range(4):
                for column in range(4):
                    observation[f"{name}.r{row}c{column}"] = float(transform[row, column])
        return observation

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        self._require_client()
        validated = self._validate_action(action)
        if self._mode != "CONTROL":
            try:
                self._request_ok("START_CONTROL")
            except BaseException:
                # START_CONTROL may already have taken effect when its reply is
                # unavailable. The reply stream is no longer safe to reuse, so
                # close TCP and let the server's disconnect path stop control.
                self._close_local()
                raise
            self._mode = "CONTROL"
        values = [validated[field] for field in ACTION_FIELDS]
        encoded_values = " ".join(repr(value) for value in values)
        self._request_ok(f"SET_POSITION {encoded_values}")
        return validated

    def disconnect(self) -> None:
        client = self._require_client()
        cleanup_error: BaseException | None = None
        try:
            if self._mode == "CONTROL":
                try:
                    self._request_ok("STOP")
                    self._mode = "IDLE"
                except BaseException as exc:
                    cleanup_error = exc
            try:
                self._request_ok("DISCONNECT")
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        finally:
            try:
                client.close()
            except BaseException as exc:
                if cleanup_error is None:
                    cleanup_error = exc
            self._client = None
            self._mode = None
            self._last_state = None
        if cleanup_error is not None:
            raise cleanup_error

    def _require_client(self) -> _BufferedLineClient:
        if self._client is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        return self._client

    def _close_local(self) -> None:
        client = self._client
        try:
            if client is not None:
                client.close()
        finally:
            self._client = None
            self._mode = None
            self._last_state = None

    def _request_ok(self, command: str) -> None:
        line = self._require_client().request(f"FRANKA/1 {command}")
        _raise_if_server_error(line)
        expected = f"FRANKA/1 OK {command.split(maxsplit=1)[0]}"
        if line != expected:
            raise FrankaProtocolError(f"unexpected Franka reply: expected {expected!r}, got {line!r}")

    def _validate_state_order(self, state: FrankaState) -> None:
        previous = self._last_state
        if previous is None:
            return
        if state.state_seq < previous.state_seq:
            raise FrankaStateError("state sequence regression")
        if state.monotonic_ns < previous.monotonic_ns:
            raise FrankaStateError("state monotonic timestamp regression")
        if state.state_seq == previous.state_seq:
            if not _same_state_payload(previous, state):
                raise FrankaStateError("repeated state sequence has changed payload")
            if state.mode != "IDLE":
                raise FrankaStateError(f"repeated {state.mode} state sequence is stale")
            return
        if state.monotonic_ns <= previous.monotonic_ns:
            raise FrankaStateError("state monotonic timestamp did not advance")

    @staticmethod
    def _validate_action(action: dict[str, Any]) -> dict[str, float]:
        if set(action) != set(ACTION_FIELDS):
            missing = sorted(set(ACTION_FIELDS) - set(action))
            extra = sorted(set(action) - set(ACTION_FIELDS))
            raise ValueError(
                f"action must contain exactly {list(ACTION_FIELDS)}; missing={missing}, extra={extra}"
            )
        values: list[float] = []
        for field in ACTION_FIELDS:
            value = action[field]
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{field} must be a real number")
            values.append(float(value))
        joints = np.array(values, dtype=np.float64)
        if not np.all(np.isfinite(joints)):
            raise ValueError("every Franka action value must be finite")
        if np.any(joints < FR3_LOWER_LIMITS) or np.any(joints > FR3_UPPER_LIMITS):
            raise ValueError("Franka action exceeds an FR3 hard joint limit")
        return {field: values[index] for index, field in enumerate(ACTION_FIELDS)}
