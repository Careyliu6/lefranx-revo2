import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.config import RobotConfig
from lerobot.robots.franka_fer import FrankaFER, FrankaFERConfig
from lerobot.robots.franka_fer.franka_fer_config import FrankaFERComponentConfig
from lerobot.robots.revo2 import Revo2Config, Revo2Robot
from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig
from lerobot.robots.utils import make_robot_from_config

ARM_ACTION_FIELDS = tuple(f"joint_{index}.pos" for index in range(7))
HAND_ACTION_FIELDS = (
    "right_thumb_proximal_joint.pos",
    "right_thumb_metacarpal_joint.pos",
    "right_index_proximal_joint.pos",
    "right_middle_proximal_joint.pos",
    "right_ring_proximal_joint.pos",
    "right_pinky_proximal_joint.pos",
)
COMPOSITE_ACTION_FIELDS = tuple(f"arm_{field}" for field in ARM_ACTION_FIELDS) + tuple(
    f"hand_{field}" for field in HAND_ACTION_FIELDS
)

TRANSFORM_NAMES = ("O_T_EE", "F_T_EE", "F_T_NE", "NE_T_EE")
ARM_OBSERVATION_FEATURES = {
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
HAND_OBSERVATION_FEATURES = dict.fromkeys(HAND_ACTION_FIELDS, float)
COMPOSITE_OBSERVATION_FIELDS = tuple(f"arm_{field}" for field in ARM_OBSERVATION_FEATURES) + tuple(
    f"hand_{field}" for field in HAND_OBSERVATION_FEATURES
)

LOWER_BOUNDS = {
    "arm_joint_0.pos": -2.7501,
    "arm_joint_1.pos": -1.7918,
    "arm_joint_2.pos": -2.9065,
    "arm_joint_3.pos": -3.0481,
    "arm_joint_4.pos": -2.8101,
    "arm_joint_5.pos": 0.54092,
    "arm_joint_6.pos": -3.0196,
    "hand_right_thumb_proximal_joint.pos": 0.0,
    "hand_right_thumb_metacarpal_joint.pos": 0.0,
    "hand_right_index_proximal_joint.pos": 0.0,
    "hand_right_middle_proximal_joint.pos": 0.0,
    "hand_right_ring_proximal_joint.pos": 0.0,
    "hand_right_pinky_proximal_joint.pos": 0.0,
}
UPPER_BOUNDS = {
    "arm_joint_0.pos": 2.7501,
    "arm_joint_1.pos": 1.7918,
    "arm_joint_2.pos": 2.9065,
    "arm_joint_3.pos": -0.1458,
    "arm_joint_4.pos": 2.8101,
    "arm_joint_5.pos": 4.5205,
    "arm_joint_6.pos": 3.0196,
    "hand_right_thumb_proximal_joint.pos": 1.03,
    "hand_right_thumb_metacarpal_joint.pos": 1.57,
    "hand_right_index_proximal_joint.pos": 1.41,
    "hand_right_middle_proximal_joint.pos": 1.41,
    "hand_right_ring_proximal_joint.pos": 1.41,
    "hand_right_pinky_proximal_joint.pos": 1.41,
}


def valid_action() -> dict[str, float]:
    return {
        "arm_joint_0.pos": 0.0,
        "arm_joint_1.pos": -1.0,
        "arm_joint_2.pos": 0.0,
        "arm_joint_3.pos": -1.0,
        "arm_joint_4.pos": 0.0,
        "arm_joint_5.pos": 1.0,
        "arm_joint_6.pos": 0.0,
        "hand_right_thumb_proximal_joint.pos": 0.2,
        "hand_right_thumb_metacarpal_joint.pos": 0.3,
        "hand_right_index_proximal_joint.pos": 0.4,
        "hand_right_middle_proximal_joint.pos": 0.5,
        "hand_right_ring_proximal_joint.pos": 0.6,
        "hand_right_pinky_proximal_joint.pos": 0.7,
    }


def observation_values(features: dict[str, type], start: float) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for index, (field, feature_type) in enumerate(features.items()):
        if feature_type is str:
            values[field] = "CONTROL"
        elif feature_type is int:
            values[field] = index + 10
        else:
            values[field] = start + index / 100
    return values


class FakeChild:
    def __init__(
        self,
        name: str,
        events: list[str],
        action_features: dict[str, type],
        observation_features: dict[str, type],
    ) -> None:
        self.name = name
        self.events = events
        self.action_features = action_features
        self.observation_features = observation_features
        self.observation = observation_values(observation_features, 1.0 if name == "arm" else 2.0)
        self.actual_action: dict[str, float] | None = None
        self.connected = False
        self.calibrated = False
        self.partial_connect_failure = False
        self.failures: dict[str, BaseException] = {}
        self.sent_actions: list[dict[str, float]] = []

    @property
    def is_connected(self) -> bool:
        return self.connected

    @property
    def is_calibrated(self) -> bool:
        return self.calibrated

    def _record_and_raise(self, operation: str) -> None:
        self.events.append(f"{self.name}.{operation}")
        failure = self.failures.get(operation)
        if failure is not None:
            raise failure

    def connect(self, calibrate: bool = True) -> None:
        del calibrate
        self.events.append(f"{self.name}.connect")
        if self.partial_connect_failure:
            self.connected = True
        failure = self.failures.get("connect")
        if failure is not None:
            raise failure
        self.connected = True
        if self.name == "hand":
            self.calibrated = True

    def home(self) -> None:
        self._record_and_raise("home")
        self.calibrated = True

    def calibrate(self) -> None:
        self._record_and_raise("calibrate")
        self.calibrated = True

    def configure(self) -> None:
        self._record_and_raise("configure")

    def get_observation(self) -> dict[str, Any]:
        self._record_and_raise("get_observation")
        return dict(self.observation)

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        self.events.append(f"{self.name}.send_action")
        self.sent_actions.append(dict(action))
        failure = self.failures.get("send_action")
        if failure is not None:
            raise failure
        return dict(action if self.actual_action is None else self.actual_action)

    def disconnect(self) -> None:
        self.events.append(f"{self.name}.disconnect")
        failure = self.failures.get("disconnect")
        if failure is not None:
            raise failure
        self.connected = False
        self.calibrated = False


def load_composite_module():
    return importlib.import_module("lerobot.robots.franka_revo2.franka_revo2")


def make_fake_children(events: list[str]) -> tuple[FakeChild, FakeChild]:
    arm = FakeChild("arm", events, dict.fromkeys(ARM_ACTION_FIELDS, float), ARM_OBSERVATION_FEATURES)
    hand = FakeChild("hand", events, dict.fromkeys(HAND_ACTION_FIELDS, float), HAND_OBSERVATION_FEATURES)
    return arm, hand


def make_composite(monkeypatch, tmp_path, arm: FakeChild, hand: FakeChild):
    module = load_composite_module()
    monkeypatch.setattr(module, "FrankaFER", lambda config: arm)
    monkeypatch.setattr(module, "Revo2Robot", lambda config: hand)
    config = module.FrankaRevo2Config(calibration_dir=tmp_path)
    return module.FrankaRevo2Robot(config)


def connect_both(robot, arm: FakeChild, hand: FakeChild, events: list[str]) -> None:
    arm.connected = True
    hand.connected = True
    events.clear()
    assert robot.is_connected


def runtime_error_from(message: str, cause: BaseException) -> RuntimeError:
    try:
        raise RuntimeError(message) from cause
    except RuntimeError as failure:
        return failure


def explicit_cause_chain(failure: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = failure
    while current is not None:
        assert all(current is not existing for existing in chain)
        chain.append(current)
        current = current.__cause__
    return chain


def test_config_registration_defaults_and_factory_do_not_connect_hardware(tmp_path) -> None:
    package = importlib.import_module("lerobot.robots.franka_revo2")
    config = package.FrankaRevo2Config(
        calibration_dir=tmp_path,
        arm=FrankaFERComponentConfig(),
        hand=Revo2ComponentConfig(),
    )

    robot = make_robot_from_config(config)

    assert config.type == "franka_revo2"
    assert RobotConfig.get_choice_class("franka_revo2") is package.FrankaRevo2Config
    assert type(config.arm) is FrankaFERComponentConfig
    assert type(config.hand) is Revo2ComponentConfig
    assert type(robot) is package.FrankaRevo2Robot
    assert type(robot.arm) is FrankaFER
    assert type(robot.hand) is Revo2Robot
    assert type(robot.arm.config) is FrankaFERConfig
    assert type(robot.hand.config) is Revo2Config
    assert not robot.is_connected


def test_public_schemas_are_exact_prefixed_child_schemas_in_arm_then_hand_order(
    monkeypatch, tmp_path
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)

    assert robot.arm is arm
    assert robot.hand is hand
    assert tuple(robot.action_features) == COMPOSITE_ACTION_FIELDS
    assert tuple(robot.observation_features) == COMPOSITE_OBSERVATION_FIELDS
    assert robot.action_features == dict.fromkeys(COMPOSITE_ACTION_FIELDS, float)
    assert robot.observation_features == {
        **{f"arm_{field}": feature for field, feature in ARM_OBSERVATION_FEATURES.items()},
        **{f"hand_{field}": feature for field, feature in HAND_OBSERVATION_FEATURES.items()},
    }


@pytest.mark.parametrize(
    ("arm_connected", "hand_connected", "expected"),
    [
        pytest.param(False, False, False, id="neither"),
        pytest.param(True, False, True, id="arm-only"),
        pytest.param(False, True, True, id="hand-only"),
        pytest.param(True, True, True, id="both"),
    ],
)
def test_is_connected_reports_partial_connection_for_session_cleanup(
    monkeypatch, tmp_path, arm_connected: bool, hand_connected: bool, expected: bool
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    arm.connected = arm_connected
    hand.connected = hand_connected

    assert robot.is_connected is expected


def test_connect_orders_arm_connect_home_then_hand_connect(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)

    robot.connect()

    assert events == ["arm.connect", "arm.home", "hand.connect"]
    assert arm.connected
    assert hand.connected


def test_connect_rejects_any_preexisting_partial_connection(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    arm.connected = True

    with pytest.raises(DeviceAlreadyConnectedError):
        robot.connect()

    assert events == []


@pytest.mark.parametrize(
    ("failing_child", "operation", "partial", "expected_events"),
    [
        pytest.param("arm", "connect", False, ["arm.connect"], id="arm-connect"),
        pytest.param(
            "arm",
            "home",
            False,
            ["arm.connect", "arm.home", "arm.disconnect"],
            id="arm-home",
        ),
        pytest.param(
            "hand",
            "connect",
            False,
            ["arm.connect", "arm.home", "hand.connect", "arm.disconnect"],
            id="hand-connect",
        ),
        pytest.param(
            "hand",
            "connect",
            True,
            ["arm.connect", "arm.home", "hand.connect", "arm.disconnect", "hand.disconnect"],
            id="partially-connected-hand",
        ),
    ],
)
def test_connect_failure_rolls_back_every_connected_child_in_safety_order(
    monkeypatch,
    tmp_path,
    failing_child: str,
    operation: str,
    partial: bool,
    expected_events: list[str],
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    failure = RuntimeError(f"{failing_child} {operation} failed")
    child = arm if failing_child == "arm" else hand
    child.failures[operation] = failure
    child.partial_connect_failure = partial

    with pytest.raises(RuntimeError) as raised:
        robot.connect()

    assert raised.value is failure
    assert raised.value.__cause__ is None
    assert events == expected_events


def test_connect_retains_original_and_all_rollback_failures_in_exception_chain(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    operation_root = OSError("hand transport root")
    arm_cleanup_root = OSError("arm cleanup root")
    hand_cleanup_root = OSError("hand cleanup root")
    operation_failure = runtime_error_from("hand connect failed", operation_root)
    arm_cleanup_failure = runtime_error_from("arm cleanup failed", arm_cleanup_root)
    hand_cleanup_failure = runtime_error_from("hand cleanup failed", hand_cleanup_root)
    hand.partial_connect_failure = True
    hand.failures["connect"] = operation_failure
    arm.failures["disconnect"] = arm_cleanup_failure
    hand.failures["disconnect"] = hand_cleanup_failure

    with pytest.raises(RuntimeError) as raised:
        robot.connect()

    assert raised.value is operation_failure
    assert explicit_cause_chain(raised.value) == [
        operation_failure,
        operation_root,
        arm_cleanup_failure,
        arm_cleanup_root,
        hand_cleanup_failure,
        hand_cleanup_root,
    ]
    assert events == [
        "arm.connect",
        "arm.home",
        "hand.connect",
        "arm.disconnect",
        "hand.disconnect",
    ]


@pytest.mark.parametrize(
    ("operation", "expected_events"),
    [
        pytest.param("configure", ["arm.configure", "hand.configure"], id="configure"),
        pytest.param("calibrate", ["arm.home", "hand.calibrate"], id="calibrate"),
    ],
)
def test_connected_delegated_operations_use_arm_then_hand_order(
    monkeypatch, tmp_path, operation: str, expected_events: list[str]
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)

    getattr(robot, operation)()

    assert events == expected_events


@pytest.mark.parametrize(
    ("arm_calibrated", "hand_calibrated", "expected"),
    [
        pytest.param(False, False, False, id="neither"),
        pytest.param(True, False, False, id="arm-only"),
        pytest.param(False, True, False, id="hand-only"),
        pytest.param(True, True, True, id="both"),
    ],
)
def test_is_calibrated_requires_both_children(
    monkeypatch, tmp_path, arm_calibrated: bool, hand_calibrated: bool, expected: bool
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    arm.calibrated = arm_calibrated
    hand.calibrated = hand_calibrated

    assert robot.is_calibrated is expected


@pytest.mark.parametrize("connected_child", ["arm", "hand"])
@pytest.mark.parametrize("operation", ["configure", "calibrate", "get_observation", "send_action"])
def test_active_operations_require_both_children_connected(
    monkeypatch, tmp_path, connected_child: str, operation: str
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    (arm if connected_child == "arm" else hand).connected = True

    with pytest.raises(DeviceNotConnectedError):
        if operation == "send_action":
            robot.send_action(valid_action())
        else:
            getattr(robot, operation)()

    assert events == []


def test_observation_merges_exact_prefixed_child_dictionaries(monkeypatch, tmp_path) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)

    observation = robot.get_observation()

    assert events == ["arm.get_observation", "hand.get_observation"]
    assert tuple(observation) == COMPOSITE_OBSERVATION_FIELDS
    assert tuple(observation) == tuple(robot.observation_features)
    assert observation == {
        **{f"arm_{field}": value for field, value in arm.observation.items()},
        **{f"hand_{field}": value for field, value in hand.observation.items()},
    }


@pytest.mark.parametrize(
    ("failing_child", "expected_events"),
    [
        pytest.param("arm", ["arm.get_observation"], id="arm"),
        pytest.param("hand", ["arm.get_observation", "hand.get_observation"], id="hand"),
    ],
)
def test_observation_failure_propagates_without_masking(
    monkeypatch, tmp_path, failing_child: str, expected_events: list[str]
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    failure = RuntimeError(f"{failing_child} observation failed")
    (arm if failing_child == "arm" else hand).failures["get_observation"] = failure

    with pytest.raises(RuntimeError) as raised:
        robot.get_observation()

    assert raised.value is failure
    assert events == expected_events


def test_valid_action_is_split_sent_arm_then_hand_and_actual_results_are_merged(
    monkeypatch, tmp_path
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    arm.actual_action = {
        "joint_0.pos": 0.01,
        "joint_1.pos": -1.01,
        "joint_2.pos": 0.01,
        "joint_3.pos": -1.01,
        "joint_4.pos": 0.01,
        "joint_5.pos": 1.01,
        "joint_6.pos": 0.01,
    }
    hand.actual_action = {
        "right_thumb_proximal_joint.pos": 0.20085,
        "right_thumb_metacarpal_joint.pos": 0.29987,
        "right_index_proximal_joint.pos": 0.40044,
        "right_middle_proximal_joint.pos": 0.50055,
        "right_ring_proximal_joint.pos": 0.60066,
        "right_pinky_proximal_joint.pos": 0.70077,
    }

    sent = robot.send_action(valid_action())

    assert events == ["arm.send_action", "hand.send_action"]
    assert arm.sent_actions == [
        {
            "joint_0.pos": 0.0,
            "joint_1.pos": -1.0,
            "joint_2.pos": 0.0,
            "joint_3.pos": -1.0,
            "joint_4.pos": 0.0,
            "joint_5.pos": 1.0,
            "joint_6.pos": 0.0,
        }
    ]
    assert hand.sent_actions == [
        {
            "right_thumb_proximal_joint.pos": 0.2,
            "right_thumb_metacarpal_joint.pos": 0.3,
            "right_index_proximal_joint.pos": 0.4,
            "right_middle_proximal_joint.pos": 0.5,
            "right_ring_proximal_joint.pos": 0.6,
            "right_pinky_proximal_joint.pos": 0.7,
        }
    ]
    assert sent == {
        **{f"arm_{field}": value for field, value in arm.actual_action.items()},
        **{f"hand_{field}": value for field, value in hand.actual_action.items()},
    }
    assert tuple(sent) == COMPOSITE_ACTION_FIELDS


def invalid_missing(action: dict[str, Any]) -> dict[str, Any]:
    action.pop("arm_joint_0.pos")
    return action


def invalid_extra(action: dict[str, Any]) -> dict[str, Any]:
    action["unexpected.pos"] = 0.0
    return action


def invalid_value(field: str, value: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def mutate(action: dict[str, Any]) -> dict[str, Any]:
        action[field] = value
        return action

    return mutate


@pytest.mark.parametrize(
    ("mutate", "error_type"),
    [
        pytest.param(invalid_missing, ValueError, id="missing"),
        pytest.param(invalid_extra, ValueError, id="extra"),
        pytest.param(invalid_value("arm_joint_0.pos", True), TypeError, id="python-bool"),
        pytest.param(
            invalid_value("hand_right_index_proximal_joint.pos", np.bool_(False)), TypeError, id="numpy-bool"
        ),
        pytest.param(invalid_value("arm_joint_0.pos", "0.0"), TypeError, id="string"),
        pytest.param(invalid_value("hand_right_index_proximal_joint.pos", 1 + 0j), TypeError, id="complex"),
        pytest.param(invalid_value("arm_joint_0.pos", float("nan")), ValueError, id="nan"),
        pytest.param(
            invalid_value("hand_right_index_proximal_joint.pos", float("inf")),
            ValueError,
            id="positive-infinity",
        ),
        pytest.param(
            invalid_value("arm_joint_0.pos", float("-inf")),
            ValueError,
            id="negative-infinity",
        ),
    ],
)
def test_malformed_composite_action_is_rejected_before_either_child_call(
    monkeypatch,
    tmp_path,
    mutate: Callable[[dict[str, Any]], dict[str, Any]],
    error_type: type[Exception],
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)

    with pytest.raises(error_type):
        robot.send_action(mutate(valid_action()))

    assert events == []
    assert arm.sent_actions == []
    assert hand.sent_actions == []


@pytest.mark.parametrize("field", COMPOSITE_ACTION_FIELDS)
@pytest.mark.parametrize("direction", ["below", "above"])
def test_every_joint_hard_limit_is_checked_before_either_child_call(
    monkeypatch, tmp_path, field: str, direction: str
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    action = valid_action()
    action[field] = LOWER_BOUNDS[field] - 1e-6 if direction == "below" else UPPER_BOUNDS[field] + 1e-6

    with pytest.raises(ValueError):
        robot.send_action(action)

    assert events == []
    assert arm.sent_actions == []
    assert hand.sent_actions == []


@pytest.mark.parametrize("action", [LOWER_BOUNDS, UPPER_BOUNDS], ids=["lower", "upper"])
def test_exact_joint_limit_boundaries_are_accepted(monkeypatch, tmp_path, action: dict[str, float]) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)

    sent = robot.send_action(action)

    assert events == ["arm.send_action", "hand.send_action"]
    assert sent == action


@pytest.mark.parametrize(
    ("failing_child", "expected_events"),
    [
        pytest.param("arm", ["arm.send_action"], id="arm"),
        pytest.param("hand", ["arm.send_action", "hand.send_action"], id="hand"),
    ],
)
def test_action_failure_propagates_without_retry_or_masking(
    monkeypatch, tmp_path, failing_child: str, expected_events: list[str]
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    failure = RuntimeError(f"{failing_child} action failed")
    (arm if failing_child == "arm" else hand).failures["send_action"] = failure

    with pytest.raises(RuntimeError) as raised:
        robot.send_action(valid_action())

    assert raised.value is failure
    assert events == expected_events
    assert len(arm.sent_actions) == 1
    assert len(hand.sent_actions) == (1 if failing_child == "hand" else 0)


@pytest.mark.parametrize(
    ("arm_connected", "hand_connected", "expected_events"),
    [
        pytest.param(True, True, ["arm.disconnect", "hand.disconnect"], id="both"),
        pytest.param(True, False, ["arm.disconnect"], id="arm-only"),
        pytest.param(False, True, ["hand.disconnect"], id="hand-only"),
        pytest.param(False, False, [], id="neither"),
    ],
)
def test_disconnect_attempts_every_connected_child_arm_first_without_homing(
    monkeypatch,
    tmp_path,
    arm_connected: bool,
    hand_connected: bool,
    expected_events: list[str],
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    arm.connected = arm_connected
    hand.connected = hand_connected

    robot.disconnect()

    assert events == expected_events
    assert "arm.home" not in events
    assert "hand.calibrate" not in events
    assert not robot.is_connected


@pytest.mark.parametrize("failing_child", ["arm", "hand"])
def test_disconnect_reports_one_cleanup_failure_after_attempting_both_children(
    monkeypatch, tmp_path, failing_child: str
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    failure = RuntimeError(f"{failing_child} cleanup failed")
    (arm if failing_child == "arm" else hand).failures["disconnect"] = failure

    with pytest.raises(RuntimeError) as raised:
        robot.disconnect()

    assert raised.value is failure
    assert raised.value.__cause__ is None
    assert events == ["arm.disconnect", "hand.disconnect"]


def test_disconnect_retains_both_cleanup_failures_in_arm_then_hand_exception_chain(
    monkeypatch, tmp_path
) -> None:
    events: list[str] = []
    arm, hand = make_fake_children(events)
    robot = make_composite(monkeypatch, tmp_path, arm, hand)
    connect_both(robot, arm, hand, events)
    arm_root = OSError("arm cleanup root")
    hand_root = OSError("hand cleanup root")
    arm_failure = runtime_error_from("arm cleanup failed", arm_root)
    hand_failure = runtime_error_from("hand cleanup failed", hand_root)
    arm.failures["disconnect"] = arm_failure
    hand.failures["disconnect"] = hand_failure

    with pytest.raises(RuntimeError) as raised:
        robot.disconnect()

    assert raised.value is arm_failure
    assert explicit_cause_chain(raised.value) == [
        arm_failure,
        arm_root,
        hand_failure,
        hand_root,
    ]
    assert events == ["arm.disconnect", "hand.disconnect"]
