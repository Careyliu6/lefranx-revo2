"""Synchronous lifecycle wrapper around the BrainCo asynchronous Modbus SDK."""

import asyncio
import gc
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_BAUDRATE_ENUM_NAMES = {
    19200: "Baud19200",
    57600: "Baud57600",
    115200: "Baud115200",
    460800: "Baud460800",
    1_000_000: "Baud1Mbps",
    2_000_000: "Baud2Mbps",
    3_000_000: "Baud3Mbps",
    5_000_000: "Baud5Mbps",
}


@dataclass(frozen=True)
class Revo2MotorStatus:
    """Pure-Python motor data copied out of one SDK-native status object."""

    positions: tuple[int, ...]
    states: tuple[int, ...]


class Revo2SDKDriver:
    """Serialize all SDK calls on one persistent event loop."""

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self._loop: asyncio.AbstractEventLoop | None = None
        self._client: Any | None = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    @property
    def is_closed(self) -> bool:
        return self._loop is None or self._loop.is_closed()

    def _run(self, awaitable: Any) -> Any:
        if self._loop is None or self._loop.is_closed():
            raise RuntimeError("BrainCo SDK event loop is closed")
        return self._loop.run_until_complete(awaitable)

    async def _invoke_sdk(self, function: Any, *args: Any) -> Any:
        return await function(*args)

    def _run_sdk(self, function: Any, *args: Any) -> Any:
        return self._run(self._invoke_sdk(function, *args))

    def connect(self, port: str, baudrate: int) -> None:
        if self._client is not None or self._loop is not None:
            raise RuntimeError("BrainCo SDK driver already used")
        self._loop = asyncio.new_event_loop()
        baudrate_enum = getattr(self._sdk.Baudrate, _BAUDRATE_ENUM_NAMES[baudrate])
        try:
            self._client = self._run_sdk(self._sdk.modbus_open, port, baudrate_enum)
        except BaseException:
            self._loop.close()
            self._loop = None
            raise

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError("BrainCo Modbus client is not connected")
        return self._client

    def read_motor_status(self, slave_id: int) -> Revo2MotorStatus:
        native_status = self._run_sdk(self._require_client().get_motor_status, slave_id)
        try:
            positions = tuple(native_status.positions)
            states = tuple(int(state.int_value) for state in native_status.states)
            return Revo2MotorStatus(positions=positions, states=states)
        finally:
            del native_status
            gc.collect()

    def write_positions(self, slave_id: int, positions: Sequence[int], speed: int) -> None:
        copied_positions = list(positions)
        self._run_sdk(
            self._require_client().set_finger_positions_and_speeds,
            slave_id,
            copied_positions,
            [speed] * len(copied_positions),
        )

    def close(self) -> None:
        if self._loop is None:
            return

        client = self._client
        self._client = None
        close_error: BaseException | None = None
        try:
            if client is not None:
                self._run_sdk(self._sdk.modbus_close, client)
        except BaseException as exc:
            close_error = exc
        finally:
            del client
            if close_error is not None:
                traceback.clear_frames(close_error.__traceback__)
            gc.collect()
            self._loop.close()
            self._loop = None
        if close_error is not None:
            raise close_error.with_traceback(None)
