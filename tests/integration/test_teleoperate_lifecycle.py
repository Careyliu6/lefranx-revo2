from typing import Any

import pytest

import lerobot.teleoperate as teleoperate_module
from lerobot.teleoperate import TeleoperateConfig, teleoperate
from lerobot.teleoperators import RobotAwareTeleoperator, TeleoperationExitRequested
from tests.mocks.mock_robot import MockRobotConfig
from tests.mocks.mock_teleop import MockTeleopConfig

ACTION = {"right_index_proximal_joint.pos": 0.25}


class _LifecycleRobot:
    action_features = {"right_index_proximal_joint.pos": float}

    def __init__(self, events: list[str], fail_at: str | None = None) -> None:
        self.events = events
        self.fail_at = fail_at
        self.is_connected = False

    def connect(self) -> None:
        self.events.append("robot.connect")
        if self.fail_at == "connect":
            raise RuntimeError("robot connect failed")
        self.is_connected = True

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        self.events.append("robot.send_action")
        if self.fail_at == "send_action":
            raise RuntimeError("robot runtime failed")
        return action

    def disconnect(self) -> None:
        self.events.append("robot.disconnect")
        self.is_connected = False
        if self.fail_at == "disconnect":
            raise RuntimeError("robot disconnect failed")


class _LifecycleTeleop:
    def __init__(self, events: list[str], fail_at: str | None = None) -> None:
        self.events = events
        self.fail_at = fail_at
        self.is_connected = False

    def connect(self) -> None:
        self.events.append("teleop.connect")
        self.is_connected = True
        if self.fail_at == "connect":
            raise RuntimeError("Quest connect failed")

    def get_action(self) -> dict[str, float]:
        self.events.append("teleop.get_action")
        if self.fail_at == "get_action":
            raise RuntimeError("Quest runtime failed")
        return ACTION.copy()

    def disconnect(self) -> None:
        self.events.append("teleop.disconnect")
        self.is_connected = False
        if self.fail_at == "disconnect":
            raise RuntimeError("Quest disconnect failed")


class _RobotAwareLifecycleTeleop(_LifecycleTeleop, RobotAwareTeleoperator):
    def __init__(self, events: list[str], fail_at: str | None = None) -> None:
        super().__init__(events, fail_at)
        self.bound_robot: _LifecycleRobot | None = None

    def bind_robot(self, robot: _LifecycleRobot) -> None:
        self.events.append("teleop.bind_robot")
        if self.fail_at == "bind_robot":
            raise RuntimeError("robot binding failed")
        self.bound_robot = robot


def _run_with_components(
    monkeypatch: pytest.MonkeyPatch,
    robot: _LifecycleRobot,
    teleop: _LifecycleTeleop,
) -> None:
    monkeypatch.setattr(teleoperate_module, "make_robot_from_config", lambda _: robot)
    monkeypatch.setattr(teleoperate_module, "make_teleoperator_from_config", lambda _: teleop)
    teleoperate(
        TeleoperateConfig(
            robot=MockRobotConfig(),
            teleop=MockTeleopConfig(),
            fps=50,
            teleop_time_s=0.0,
        )
    )


def test_teleoperate_connects_robot_before_quest_and_disconnects_in_same_priority_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    _run_with_components(monkeypatch, _LifecycleRobot(events), _LifecycleTeleop(events))

    assert events == [
        "robot.connect",
        "teleop.connect",
        "teleop.get_action",
        "robot.send_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]


def test_robot_aware_teleoperator_binds_exact_connected_robot_before_teleop_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    robot = _LifecycleRobot(events)
    teleop = _RobotAwareLifecycleTeleop(events)

    _run_with_components(monkeypatch, robot, teleop)

    assert teleop.bound_robot is robot
    assert events == [
        "robot.connect",
        "teleop.bind_robot",
        "teleop.connect",
        "teleop.get_action",
        "robot.send_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]


def test_robot_connect_failure_never_starts_quest(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="robot connect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at="connect"),
            _LifecycleTeleop(events),
        )

    assert events == ["robot.connect"]


def test_binding_failure_disconnects_only_connected_robot_and_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="robot binding failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events),
            _RobotAwareLifecycleTeleop(events, fail_at="bind_robot"),
        )

    assert events == ["robot.connect", "teleop.bind_robot", "robot.disconnect"]


def test_teleop_connect_failure_disconnects_robot_then_connected_teleop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="Quest connect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events),
            _LifecycleTeleop(events, fail_at="connect"),
        )

    assert events == [
        "robot.connect",
        "teleop.connect",
        "robot.disconnect",
        "teleop.disconnect",
    ]


def test_typed_operator_exit_ends_normally_and_disconnects_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    teleop = _LifecycleTeleop(events)

    def request_exit() -> dict[str, float]:
        events.append("teleop.get_action")
        raise TeleoperationExitRequested

    teleop.get_action = request_exit

    _run_with_components(monkeypatch, _LifecycleRobot(events), teleop)

    assert events == [
        "robot.connect",
        "teleop.connect",
        "teleop.get_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]


@pytest.mark.parametrize(
    ("robot_failure", "teleop_failure", "message", "expected_events"),
    (
        (
            None,
            "get_action",
            "Quest runtime failed",
            [
                "robot.connect",
                "teleop.connect",
                "teleop.get_action",
                "robot.disconnect",
                "teleop.disconnect",
            ],
        ),
        (
            "send_action",
            None,
            "robot runtime failed",
            [
                "robot.connect",
                "teleop.connect",
                "teleop.get_action",
                "robot.send_action",
                "robot.disconnect",
                "teleop.disconnect",
            ],
        ),
    ),
)
def test_ordinary_loop_failure_propagates_after_both_cleanup_attempts(
    monkeypatch: pytest.MonkeyPatch,
    robot_failure: str | None,
    teleop_failure: str | None,
    message: str,
    expected_events: list[str],
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match=message):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at=robot_failure),
            _LifecycleTeleop(events, fail_at=teleop_failure),
        )

    assert events == expected_events


def test_robot_disconnect_failure_still_disconnects_quest(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="robot disconnect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at="disconnect"),
            _LifecycleTeleop(events),
        )

    assert events == [
        "robot.connect",
        "teleop.connect",
        "teleop.get_action",
        "robot.send_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]


def test_teleop_disconnect_failure_propagates_after_robot_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="Quest disconnect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events),
            _LifecycleTeleop(events, fail_at="disconnect"),
        )

    assert events == [
        "robot.connect",
        "teleop.connect",
        "teleop.get_action",
        "robot.send_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]


def test_both_cleanup_failures_preserve_robot_failure_as_teleop_failure_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="Quest disconnect failed") as exc_info:
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at="disconnect"),
            _LifecycleTeleop(events, fail_at="disconnect"),
        )

    assert events == [
        "robot.connect",
        "teleop.connect",
        "teleop.get_action",
        "robot.send_action",
        "robot.disconnect",
        "teleop.disconnect",
    ]
    assert isinstance(exc_info.value.__context__, RuntimeError)
    assert str(exc_info.value.__context__) == "robot disconnect failed"
