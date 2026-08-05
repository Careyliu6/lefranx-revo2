from collections import deque
from types import SimpleNamespace

import pytest

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.revo2 import Revo2Config, Revo2Robot
from lerobot.robots.revo2.revo2 import PUBLIC_ACTION_FIELDS


class _NativeStatus:
    def __init__(self, positions: list[int], states: list[object] | None = None) -> None:
        self.positions = positions
        self.speeds = [0] * 6
        self.currents = [0] * 6
        self.states = states or [SimpleNamespace(int_value=0) for _ in range(6)]


class _FakeClient:
    def __init__(self, sdk: "_FakeSDK") -> None:
        self.sdk = sdk

    async def get_motor_status(self, slave_id: int) -> _NativeStatus:
        self.sdk.events.append(("read", slave_id))
        if self.sdk.read_error is not None:
            raise self.sdk.read_error
        if len(self.sdk.statuses) > 1:
            self.sdk.last_status = self.sdk.statuses.popleft()
        elif self.sdk.statuses:
            self.sdk.last_status = self.sdk.statuses[0]
        assert self.sdk.last_status is not None
        positions, states = self.sdk.last_status
        return _NativeStatus(list(positions), list(states))

    async def set_finger_positions_and_speeds(
        self, slave_id: int, positions: list[int], speeds: list[int]
    ) -> None:
        self.sdk.events.append(("write", slave_id, list(positions), list(speeds)))
        if self.sdk.write_error is not None:
            raise self.sdk.write_error


class _FakeSDK:
    Baudrate = SimpleNamespace(Baud460800=object())
    MotorState = SimpleNamespace(Stall=SimpleNamespace(int_value=2))

    def __init__(
        self,
        statuses: list[tuple[list[int], list[object]]] | None = None,
        *,
        open_error: BaseException | None = None,
        read_error: BaseException | None = None,
        write_error: BaseException | None = None,
    ) -> None:
        self.statuses = deque(statuses or [])
        self.last_status: tuple[list[int], list[object]] | None = None
        self.open_error = open_error
        self.read_error = read_error
        self.write_error = write_error
        self.events: list[tuple] = []

    async def modbus_open(self, port: str, baudrate: object) -> _FakeClient:
        self.events.append(("open", port, baudrate))
        if self.open_error is not None:
            raise self.open_error
        return _FakeClient(self)

    async def modbus_close(self, client: _FakeClient) -> None:
        self.events.append(("close",))


def _states(*values: int) -> list[object]:
    padded = (*values, *(0 for _ in range(6 - len(values))))
    return [SimpleNamespace(int_value=value) for value in padded]


def _status(positions: list[int], states: list[object] | None = None) -> tuple[list[int], list[object]]:
    return positions, states or _states()


class _FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


class _AdvancingTime:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        self.now += 0.03
        return self.now

    def sleep(self, duration: float) -> None:
        if duration < 0:
            raise ValueError("negative sleep")


def test_robot_exposes_exact_six_radian_fields_while_disconnected() -> None:
    robot = Revo2Robot(Revo2Config(), sdk_module=_FakeSDK())

    assert robot.observation_features == dict.fromkeys(PUBLIC_ACTION_FIELDS, float)
    assert robot.action_features == dict.fromkeys(PUBLIC_ACTION_FIELDS, float)
    assert not robot.is_connected
    assert not robot.is_calibrated

    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()
    with pytest.raises(DeviceNotConnectedError):
        robot.send_action(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0))


def test_connect_reads_home_status_without_writing_when_already_within_threshold() -> None:
    sdk = _FakeSDK([_status([50, 49, 0, 1, 2, 3])])
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)

    robot.connect()

    assert robot.is_connected
    assert robot.is_calibrated
    assert sdk.events == [
        ("open", "/dev/ttyACM0", sdk.Baudrate.Baud460800),
        ("read", 127),
    ]
    robot.disconnect()


def test_connect_accepts_residual_stall_inside_home_threshold() -> None:
    sdk = _FakeSDK([_status([0, 0, 0, 0, 0, 50], _states(0, 0, 0, 0, 0, 2))])
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)

    robot.connect()

    assert robot.is_calibrated
    assert not any(event[0] == "write" for event in sdk.events)
    robot.disconnect()


def test_connect_commands_all_zero_then_waits_until_every_axis_is_home() -> None:
    sdk = _FakeSDK(
        [
            _status([51, 0, 0, 0, 0, 0]),
            _status([51, 0, 0, 0, 0, 0]),
            _status([50, 50, 50, 50, 50, 50]),
        ]
    )
    fake_time = _FakeTime()
    robot = Revo2Robot(
        Revo2Config(),
        sdk_module=sdk,
        monotonic=fake_time.monotonic,
        sleep=fake_time.sleep,
    )

    robot.connect()

    assert sdk.events[:3] == [
        ("open", "/dev/ttyACM0", sdk.Baudrate.Baud460800),
        ("read", 127),
        ("write", 127, [0] * 6, [500] * 6),
    ]
    assert sdk.events.count(("read", 127)) == 3
    assert robot.is_calibrated
    robot.disconnect()


def test_connect_aborts_before_homing_write_on_stall_outside_threshold() -> None:
    sdk = _FakeSDK([_status([0, 0, 0, 0, 0, 51], _states(0, 0, 0, 0, 0, 2))])
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)

    with pytest.raises(RuntimeError, match=r"Stall during homing on SDK axes \[5\]"):
        robot.connect()

    assert sdk.events == [
        ("open", "/dev/ttyACM0", sdk.Baudrate.Baud460800),
        ("read", 127),
        ("close",),
    ]
    assert not robot.is_connected


def test_connect_aborts_and_closes_modbus_on_stall_during_homing() -> None:
    sdk = _FakeSDK(
        [
            _status([100] * 6),
            _status([80] * 6, _states(0, 0, 2)),
        ]
    )
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk, sleep=lambda _: None)

    with pytest.raises(RuntimeError, match=r"Stall during homing on SDK axes \[2\]"):
        robot.connect()

    assert sdk.events[-1] == ("close",)
    assert not robot.is_connected
    assert not robot.is_calibrated


def test_connect_aborts_and_closes_modbus_when_homing_times_out() -> None:
    sdk = _FakeSDK([_status([100] * 6)])
    fake_time = _FakeTime()
    robot = Revo2Robot(
        Revo2Config(home_timeout_s=0.05),
        sdk_module=sdk,
        monotonic=fake_time.monotonic,
        sleep=fake_time.sleep,
    )

    with pytest.raises(TimeoutError, match="6 axes"):
        robot.connect()

    assert sdk.events[-1] == ("close",)
    assert not robot.is_connected


def test_homing_deadline_crossing_never_requests_a_negative_sleep() -> None:
    sdk = _FakeSDK([_status([100] * 6)])
    fake_time = _AdvancingTime()
    robot = Revo2Robot(
        Revo2Config(home_timeout_s=0.05),
        sdk_module=sdk,
        monotonic=fake_time.monotonic,
        sleep=fake_time.sleep,
    )

    with pytest.raises(TimeoutError, match="timed out"):
        robot.connect()

    assert sdk.events[-1] == ("close",)


@pytest.mark.parametrize(
    ("sdk", "message"),
    (
        (_FakeSDK(open_error=RuntimeError("open failed")), "open failed"),
        (_FakeSDK(read_error=RuntimeError("read failed")), "read failed"),
    ),
)
def test_connect_propagates_communication_failure_and_cleans_up(sdk: _FakeSDK, message: str) -> None:
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)

    with pytest.raises(RuntimeError, match=message):
        robot.connect()

    assert not robot.is_connected
    if message == "read failed":
        assert sdk.events[-1] == ("close",)


def test_send_action_writes_quantized_positions_and_returns_actual_radians() -> None:
    sdk = _FakeSDK([_status([0] * 6)])
    robot = Revo2Robot(Revo2Config(command_speed=500), sdk_module=sdk)
    robot.connect()
    action = dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0)
    action["right_thumb_proximal_joint.pos"] = 1.03 / 2000
    action["right_index_proximal_joint.pos"] = 2.0

    sent = robot.send_action(action)

    assert sdk.events[-1] == ("write", 127, [1, 0, 1000, 0, 0, 0], [500] * 6)
    assert sent["right_thumb_proximal_joint.pos"] == pytest.approx(1.03 / 1000)
    assert sent["right_index_proximal_joint.pos"] == pytest.approx(1.41)
    robot.disconnect()


def test_get_observation_converts_real_motor_positions_to_radians() -> None:
    sdk = _FakeSDK(
        [
            _status([0] * 6),
            _status([1000, 500, 250, 750, 1, 0]),
        ]
    )
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)
    robot.connect()

    observation = robot.get_observation()

    assert observation == pytest.approx(
        {
            "right_thumb_proximal_joint.pos": 1.03,
            "right_thumb_metacarpal_joint.pos": 1.57 / 2,
            "right_index_proximal_joint.pos": 1.41 / 4,
            "right_middle_proximal_joint.pos": 1.41 * 3 / 4,
            "right_ring_proximal_joint.pos": 1.41 / 1000,
            "right_pinky_proximal_joint.pos": 0.0,
        }
    )
    robot.disconnect()


def test_get_observation_returns_positions_when_motor_reports_stall() -> None:
    sdk = _FakeSDK(
        [
            _status([0] * 6),
            _status([0, 0, 0, 0, 0, 100], _states(0, 0, 0, 0, 0, 2)),
        ]
    )
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)
    robot.connect()

    observation = robot.get_observation()

    assert observation["right_pinky_proximal_joint.pos"] == pytest.approx(0.141)
    robot.disconnect()


def test_action_can_be_sent_after_stall_observation() -> None:
    sdk = _FakeSDK(
        [
            _status([0] * 6),
            _status([0, 0, 0, 0, 0, 100], _states(0, 0, 0, 0, 0, 2)),
        ]
    )
    robot = Revo2Robot(Revo2Config(command_speed=500), sdk_module=sdk)
    robot.connect()
    robot.get_observation()

    robot.send_action(dict.fromkeys(PUBLIC_ACTION_FIELDS, 0.0))

    assert sdk.events[-1] == ("write", 127, [0] * 6, [500] * 6)
    robot.disconnect()


def test_get_observation_rejects_malformed_motor_state_vector() -> None:
    sdk = _FakeSDK(
        [
            _status([0] * 6),
            _status([0] * 6, _states()[:5]),
        ]
    )
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)
    robot.connect()

    with pytest.raises(ValueError, match="states must contain six values"):
        robot.get_observation()

    robot.disconnect()


def test_duplicate_connect_is_rejected_and_duplicate_disconnect_is_safe() -> None:
    sdk = _FakeSDK([_status([0] * 6)])
    robot = Revo2Robot(Revo2Config(), sdk_module=sdk)
    robot.connect()

    with pytest.raises(DeviceAlreadyConnectedError):
        robot.connect()

    robot.disconnect()
    robot.disconnect()
    assert sdk.events.count(("close",)) == 1
