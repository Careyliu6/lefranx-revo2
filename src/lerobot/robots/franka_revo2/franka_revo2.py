import math
from functools import cached_property
from numbers import Real
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..franka_fer import FrankaFER
from ..franka_fer.franka_fer import ACTION_FIELDS as ARM_ACTION_FIELDS, FR3_LOWER_LIMITS, FR3_UPPER_LIMITS
from ..franka_fer.franka_fer_config import FrankaFERConfig
from ..revo2 import Revo2Robot
from ..revo2.config_revo2 import Revo2Config
from ..revo2_urdf.model import ACTIVE_JOINTS, PUBLIC_ACTION_FIELDS, PUBLIC_TO_URDF_JOINT
from ..robot import Robot
from .config_franka_revo2 import FrankaRevo2Config

ARM_PREFIX = "arm_"
HAND_PREFIX = "hand_"


def _chain_failures(failures: list[BaseException]) -> BaseException:
    tail = failures[0]
    for failure in failures[1:]:
        while tail.__cause__ is not None:
            tail = tail.__cause__
        tail.__cause__ = failure
        tail.__suppress_context__ = True
        tail = failure
    return failures[0]


class FrankaRevo2Robot(Robot):
    config_class = FrankaRevo2Config
    name = "franka_revo2"

    def __init__(self, config: FrankaRevo2Config):
        super().__init__(config)
        self.config = config
        self.arm = FrankaFER(
            FrankaFERConfig(
                server_ip=config.arm.server_ip,
                server_port=config.arm.server_port,
                socket_timeout_s=config.arm.socket_timeout_s,
                home_position=list(config.arm.home_position),
            )
        )
        self.hand = Revo2Robot(
            Revo2Config(
                port=config.hand.port,
                baudrate=config.hand.baudrate,
                slave_id=config.hand.slave_id,
                command_speed=config.hand.command_speed,
                home_position_threshold=config.hand.home_position_threshold,
                home_timeout_s=config.hand.home_timeout_s,
            )
        )

    @cached_property
    def observation_features(self) -> dict[str, type]:
        return {
            **{f"{ARM_PREFIX}{field}": feature for field, feature in self.arm.observation_features.items()},
            **{f"{HAND_PREFIX}{field}": feature for field, feature in self.hand.observation_features.items()},
        }

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {
            **{f"{ARM_PREFIX}{field}": feature for field, feature in self.arm.action_features.items()},
            **{f"{HAND_PREFIX}{field}": feature for field, feature in self.hand.action_features.items()},
        }

    @property
    def is_connected(self) -> bool:
        return self.arm.is_connected or self.hand.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.arm.is_calibrated and self.hand.is_calibrated

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        try:
            self.arm.connect()
            self.arm.home()
            self.hand.connect()
        except BaseException as operation_failure:
            cleanup_failures = self._disconnect_connected_children()
            if cleanup_failures:
                _chain_failures([operation_failure, *cleanup_failures])
            raise

    def configure(self) -> None:
        self._require_both_connected()
        self.arm.configure()
        self.hand.configure()

    def calibrate(self) -> None:
        self._require_both_connected()
        self.arm.home()
        self.hand.calibrate()

    def get_observation(self) -> dict[str, Any]:
        self._require_both_connected()
        arm_observation = self.arm.get_observation()
        hand_observation = self.hand.get_observation()
        return {
            **{f"{ARM_PREFIX}{field}": value for field, value in arm_observation.items()},
            **{f"{HAND_PREFIX}{field}": value for field, value in hand_observation.items()},
        }

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        self._require_both_connected()
        validated = self._validate_action(action)
        arm_action = {field: validated[f"{ARM_PREFIX}{field}"] for field in ARM_ACTION_FIELDS}
        hand_action = {field: validated[f"{HAND_PREFIX}{field}"] for field in PUBLIC_ACTION_FIELDS}

        actual_arm_action = self.arm.send_action(arm_action)
        actual_hand_action = self.hand.send_action(hand_action)
        return {
            **{f"{ARM_PREFIX}{field}": value for field, value in actual_arm_action.items()},
            **{f"{HAND_PREFIX}{field}": value for field, value in actual_hand_action.items()},
        }

    def disconnect(self) -> None:
        cleanup_failures = self._disconnect_connected_children()
        if cleanup_failures:
            _chain_failures(cleanup_failures)
            raise cleanup_failures[0]

    def _require_both_connected(self) -> None:
        if not self.arm.is_connected or not self.hand.is_connected:
            raise DeviceNotConnectedError(f"{self} requires both arm and hand connections")

    def _disconnect_connected_children(self) -> list[BaseException]:
        cleanup_failures: list[BaseException] = []
        if self.arm.is_connected:
            try:
                self.arm.disconnect()
            except BaseException as exc:
                cleanup_failures.append(exc)
        if self.hand.is_connected:
            try:
                self.hand.disconnect()
            except BaseException as exc:
                cleanup_failures.append(exc)
        return cleanup_failures

    def _validate_action(self, action: dict[str, Any]) -> dict[str, float]:
        expected_fields = tuple(self.action_features)
        if set(action) != set(expected_fields):
            missing = sorted(set(expected_fields) - set(action))
            extra = sorted(set(action) - set(expected_fields))
            raise ValueError(
                f"action must contain exactly {list(expected_fields)}; missing={missing}, extra={extra}"
            )

        validated: dict[str, float] = {}
        for field in expected_fields:
            value = action[field]
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{field} must be a real number")
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"{field} must be finite")
            validated[field] = numeric_value

        for index, field in enumerate(ARM_ACTION_FIELDS):
            value = validated[f"{ARM_PREFIX}{field}"]
            if value < FR3_LOWER_LIMITS[index] or value > FR3_UPPER_LIMITS[index]:
                raise ValueError(f"{ARM_PREFIX}{field} exceeds an FR3 hard joint limit")
        for field in PUBLIC_ACTION_FIELDS:
            value = validated[f"{HAND_PREFIX}{field}"]
            lower, upper = ACTIVE_JOINTS[PUBLIC_TO_URDF_JOINT[field]].limits
            if value < lower or value > upper:
                raise ValueError(f"{HAND_PREFIX}{field} exceeds a Revo 2 active-joint limit")
        return validated
