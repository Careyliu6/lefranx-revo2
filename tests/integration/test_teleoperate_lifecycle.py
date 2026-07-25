from typing import Any

import pytest

import lerobot.teleoperate as teleoperate_module
from lerobot.teleoperate import TeleoperateConfig, teleoperate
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


def test_robot_connect_failure_never_starts_quest(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="robot connect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at="connect"),
            _LifecycleTeleop(events),
        )

    assert events == ["robot.connect"]


@pytest.mark.parametrize(
    ("robot_failure", "teleop_failure", "message"),
    (
        (None, "connect", "Quest connect failed"),
        (None, "get_action", "Quest runtime failed"),
        ("send_action", None, "robot runtime failed"),
    ),
)
def test_connection_and_runtime_failures_disconnect_robot_then_quest(
    monkeypatch: pytest.MonkeyPatch,
    robot_failure: str | None,
    teleop_failure: str | None,
    message: str,
) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match=message):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at=robot_failure),
            _LifecycleTeleop(events, fail_at=teleop_failure),
        )

    assert events[-2:] == ["robot.disconnect", "teleop.disconnect"]


def test_robot_disconnect_failure_still_disconnects_quest(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    with pytest.raises(RuntimeError, match="robot disconnect failed"):
        _run_with_components(
            monkeypatch,
            _LifecycleRobot(events, fail_at="disconnect"),
            _LifecycleTeleop(events),
        )

    assert events[-2:] == ["robot.disconnect", "teleop.disconnect"]
