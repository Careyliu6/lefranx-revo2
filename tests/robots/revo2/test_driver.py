import asyncio
import gc
import weakref
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from lerobot.robots.revo2.driver import Revo2SDKDriver


@dataclass
class _Recorder:
    open_calls: list[tuple[str, object]] = field(default_factory=list)
    read_calls: list[int] = field(default_factory=list)
    write_calls: list[tuple[int, list[int], list[int]]] = field(default_factory=list)
    close_calls: int = 0
    native_status_refs: list[weakref.ReferenceType] = field(default_factory=list)
    client_ref: weakref.ReferenceType | None = None


class _NativeStatus:
    def __init__(self, positions: list[int], states: list[object]) -> None:
        self.positions = positions
        self.speeds = [0] * 6
        self.currents = [0] * 6
        self.states = states


class _FakeClient:
    def __init__(
        self,
        recorder: _Recorder,
        statuses: deque[tuple[list[int], list[object]]],
        *,
        read_error: BaseException | None = None,
    ) -> None:
        self.recorder = recorder
        self.statuses = statuses
        self.read_error = read_error

    async def get_motor_status(self, slave_id: int) -> _NativeStatus:
        self.recorder.read_calls.append(slave_id)
        if self.read_error is not None:
            raise self.read_error
        positions, states = self.statuses.popleft()
        status = _NativeStatus(positions, states)
        self.recorder.native_status_refs.append(weakref.ref(status))
        return status

    async def set_finger_positions_and_speeds(
        self, slave_id: int, positions: list[int], speeds: list[int]
    ) -> None:
        self.recorder.write_calls.append((slave_id, list(positions), list(speeds)))


class _FakeSDK:
    Baudrate = SimpleNamespace(Baud460800=object())
    MotorState = SimpleNamespace(Idle=SimpleNamespace(int_value=0), Stall=SimpleNamespace(int_value=2))

    def __init__(
        self,
        statuses: list[tuple[list[int], list[object]]],
        *,
        open_error: BaseException | None = None,
        read_error: BaseException | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.recorder = _Recorder()
        self.statuses = deque(statuses)
        self.open_error = open_error
        self.read_error = read_error
        self.close_error = close_error

    async def modbus_open(self, port: str, baudrate: object) -> _FakeClient:
        self.recorder.open_calls.append((port, baudrate))
        if self.open_error is not None:
            raise self.open_error
        client = _FakeClient(self.recorder, self.statuses, read_error=self.read_error)
        self.recorder.client_ref = weakref.ref(client)
        return client

    async def modbus_close(self, client: _FakeClient) -> None:
        assert self.recorder.client_ref is not None
        assert self.recorder.client_ref() is client
        self.recorder.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _RunningLoopClient(_FakeClient):
    def get_motor_status(self, slave_id: int):
        asyncio.get_running_loop()
        return super().get_motor_status(slave_id)

    def set_finger_positions_and_speeds(
        self, slave_id: int, positions: list[int], speeds: list[int]
    ):
        asyncio.get_running_loop()
        return super().set_finger_positions_and_speeds(slave_id, positions, speeds)


class _RunningLoopSDK(_FakeSDK):
    def modbus_open(self, port: str, baudrate: object):
        asyncio.get_running_loop()
        return self._open(port, baudrate)

    async def _open(self, port: str, baudrate: object) -> _RunningLoopClient:
        self.recorder.open_calls.append((port, baudrate))
        client = _RunningLoopClient(self.recorder, self.statuses, read_error=self.read_error)
        self.recorder.client_ref = weakref.ref(client)
        return client

    def modbus_close(self, client: _FakeClient):
        asyncio.get_running_loop()
        return super().modbus_close(client)


def _status(
    positions: list[int] | None = None, states: list[object] | None = None
) -> tuple[list[int], list[object]]:
    return positions or [0] * 6, states or [SimpleNamespace(int_value=0) for _ in range(6)]


def test_driver_uses_exact_modbus_transport_and_serializes_sdk_calls() -> None:
    sdk = _FakeSDK([_status()])
    driver = Revo2SDKDriver(sdk)

    driver.connect("/dev/ttyACM0", 460800)
    status = driver.read_motor_status(127)
    driver.write_positions(127, [0, 250, 500, 750, 1000, 1], 500)
    driver.close()

    assert sdk.recorder.open_calls == [("/dev/ttyACM0", sdk.Baudrate.Baud460800)]
    assert sdk.recorder.read_calls == [127]
    assert status.positions == (0, 0, 0, 0, 0, 0)
    assert status.states == (0, 0, 0, 0, 0, 0)
    assert sdk.recorder.write_calls == [(127, [0, 250, 500, 750, 1000, 1], [500] * 6)]
    assert sdk.recorder.close_calls == 1
    assert driver.is_closed


def test_driver_invokes_native_sdk_functions_inside_running_event_loop() -> None:
    sdk = _RunningLoopSDK([_status()])
    driver = Revo2SDKDriver(sdk)

    driver.connect("/dev/ttyACM0", 460800)
    driver.read_motor_status(127)
    driver.write_positions(127, [0] * 6, 500)
    driver.close()

    assert sdk.recorder.read_calls == [127]
    assert sdk.recorder.write_calls == [(127, [0] * 6, [500] * 6)]
    assert sdk.recorder.close_calls == 1


def test_driver_releases_native_status_immediately_after_copying() -> None:
    sdk = _FakeSDK([_status()])
    driver = Revo2SDKDriver(sdk)
    driver.connect("/dev/ttyACM0", 460800)

    driver.read_motor_status(127)
    gc.collect()

    assert len(sdk.recorder.native_status_refs) == 1
    assert sdk.recorder.native_status_refs[0]() is None
    driver.close()


def test_driver_closes_modbus_releases_client_then_closes_loop() -> None:
    sdk = _FakeSDK([])
    driver = Revo2SDKDriver(sdk)
    driver.connect("/dev/ttyACM0", 460800)

    driver.close()
    gc.collect()

    assert sdk.recorder.close_calls == 1
    assert sdk.recorder.client_ref is not None
    assert sdk.recorder.client_ref() is None
    assert driver.is_closed

    driver.close()
    assert sdk.recorder.close_calls == 1


def test_driver_closes_loop_and_releases_client_when_modbus_close_fails() -> None:
    sdk = _FakeSDK([], close_error=RuntimeError("close failed"))
    driver = Revo2SDKDriver(sdk)
    driver.connect("/dev/ttyACM0", 460800)

    with pytest.raises(RuntimeError, match="close failed"):
        driver.close()
    gc.collect()

    assert sdk.recorder.client_ref is not None
    assert sdk.recorder.client_ref() is None
    assert driver.is_closed


def test_driver_propagates_communication_failure_without_retaining_native_objects() -> None:
    sdk = _FakeSDK([], read_error=RuntimeError("read failed"))
    driver = Revo2SDKDriver(sdk)
    driver.connect("/dev/ttyACM0", 460800)

    with pytest.raises(RuntimeError, match="read failed"):
        driver.read_motor_status(127)

    driver.close()
