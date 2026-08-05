"""Physical BrainCo Revo 2 right-hand Robot."""

import math
import time
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..revo2_urdf.model import ACTIVE_JOINTS, PUBLIC_ACTION_FIELDS, PUBLIC_TO_URDF_JOINT
from ..robot import Robot
from .config_revo2 import Revo2Config
from .driver import Revo2MotorStatus, Revo2SDKDriver


def radians_action_to_sdk_positions(action: dict[str, Any]) -> list[int]:
    """Validate and quantize the public radian action into BrainCo motor order."""
    if set(action) != set(PUBLIC_ACTION_FIELDS):
        raise ValueError("Action fields must exactly match the Revo 2 public schema")

    positions: list[int] = []
    for field in PUBLIC_ACTION_FIELDS:
        try:
            value = float(action[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Action value for {field} must be finite") from exc
        if not math.isfinite(value):
            raise ValueError(f"Action value for {field} must be finite")
        lower, upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits
        clipped = min(max(value, lower), upper)
        normalized = (clipped - lower) * 1000 / (upper - lower)
        positions.append(math.floor(normalized + 0.5))
    return positions


def sdk_positions_to_radians(positions: Sequence[int]) -> dict[str, float]:
    """Convert a copied SDK position vector into the public radian schema."""
    if len(positions) != len(PUBLIC_ACTION_FIELDS) or any(
        not isinstance(position, int) or isinstance(position, bool) or not 0 <= position <= 1000
        for position in positions
    ):
        raise ValueError("SDK positions must contain six integers in [0, 1000]")

    return {
        field: lower + position * (upper - lower) / 1000
        for field, position in zip(PUBLIC_ACTION_FIELDS, positions, strict=True)
        for lower, upper in (ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits,)
    }


class Revo2Robot(Robot):
    """Physical Revo 2 implementation."""

    config_class = Revo2Config
    name = "revo2"

    def __init__(
        self,
        config: Revo2Config,
        *,
        sdk_module: Any | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        super().__init__(config)
        self.config = config
        self._sdk = sdk_module
        self._monotonic = monotonic
        self._sleep = sleep
        self._driver: Revo2SDKDriver | None = None
        self._is_homed = False
        self._stall_state: int | None = None

    @property
    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(PUBLIC_ACTION_FIELDS, float)

    @property
    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(PUBLIC_ACTION_FIELDS, float)

    @property
    def is_connected(self) -> bool:
        return self._driver is not None and self._driver.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self._is_homed

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        sdk = self._sdk if self._sdk is not None else import_module("bc_stark_sdk.main_mod")
        driver = Revo2SDKDriver(sdk)
        self._driver = driver
        self._stall_state = int(sdk.MotorState.Stall.int_value)
        try:
            driver.connect(self.config.port, self.config.baudrate)
            self._home()
        except BaseException:
            try:
                driver.close()
            finally:
                self._driver = None
                self._is_homed = False
            raise

    def calibrate(self) -> None:
        self._require_driver()
        self._home()

    def configure(self) -> None:
        """Do not modify persistent or runtime device configuration."""

    def get_observation(self) -> dict[str, float]:
        status = self._read_status()
        return sdk_positions_to_radians(status.positions)

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        driver = self._require_driver()
        positions = radians_action_to_sdk_positions(action)
        driver.write_positions(self.config.slave_id, positions, self.config.command_speed)
        return sdk_positions_to_radians(positions)

    def disconnect(self) -> None:
        if self._driver is None:
            return
        driver = self._driver
        try:
            driver.close()
        finally:
            self._driver = None
            self._is_homed = False

    def _require_driver(self) -> Revo2SDKDriver:
        if not self.is_connected or self._driver is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        return self._driver

    def _read_status(self) -> Revo2MotorStatus:
        status = self._require_driver().read_motor_status(self.config.slave_id)
        sdk_positions_to_radians(status.positions)
        if len(status.states) != len(PUBLIC_ACTION_FIELDS):
            raise ValueError("SDK motor states must contain six values")
        return status

    def _raise_homing_stall(self, status: Revo2MotorStatus) -> None:
        stalled_axes = [
            index
            for index, (position, state) in enumerate(zip(status.positions, status.states, strict=True))
            if self._stall_state is not None
            and state == self._stall_state
            and position > self.config.home_position_threshold
        ]
        if stalled_axes:
            raise RuntimeError(f"Revo 2 motor Stall during homing on SDK axes {stalled_axes}")

    def _home(self) -> None:
        status = self._read_status()
        if all(position <= self.config.home_position_threshold for position in status.positions):
            self._is_homed = True
            return
        self._raise_homing_stall(status)

        driver = self._require_driver()
        driver.write_positions(
            self.config.slave_id, [0] * len(PUBLIC_ACTION_FIELDS), self.config.command_speed
        )
        deadline = self._monotonic() + self.config.home_timeout_s
        while True:
            status = self._read_status()
            if all(position <= self.config.home_position_threshold for position in status.positions):
                self._is_homed = True
                return
            self._raise_homing_stall(status)
            remaining_s = deadline - self._monotonic()
            if remaining_s <= 0:
                outside_threshold = sum(
                    position > self.config.home_position_threshold for position in status.positions
                )
                raise TimeoutError(f"Revo 2 homing timed out with {outside_threshold} axes outside threshold")
            self._sleep(min(0.02, remaining_s))
