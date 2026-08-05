import os
import subprocess
import sys
from dataclasses import is_dataclass
from pathlib import Path

import draccus
import pytest

REPOSITORY_ROOT = Path(__file__).parents[2]


def _subprocess_env() -> dict[str, str]:
    return os.environ | {"PYTHONPATH": str(REPOSITORY_ROOT / "src")}


def _forbid_transport_and_input_start(monkeypatch) -> None:
    from lerobot.robots.franka_fer.franka_fer import FrankaFER
    from lerobot.robots.revo2.revo2 import Revo2Robot
    from lerobot.teleoperators.quest3_revo2._stream import _QuestFrameStream

    def fail(*_args, **_kwargs) -> None:
        raise AssertionError("factory construction attempted a transport or input thread")

    monkeypatch.setattr(FrankaFER, "connect", fail)
    monkeypatch.setattr(Revo2Robot, "connect", fail)
    monkeypatch.setattr(_QuestFrameStream, "start", fail)


def test_teleoperate_import_registers_composite_choices_without_optional_runtime_modules(tmp_path) -> None:
    code = """
import sys

for name in (
    "hand_tracking_sdk",
    "bc_stark_sdk",
    "bc_stark_sdk.main_mod",
    "weighted_ik_bridge",
    "pybullet",
):
    sys.modules[name] = None

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
import lerobot.teleoperate

assert RobotConfig.get_choice_class("franka_fer").__name__ == "FrankaFERConfig"
assert RobotConfig.get_choice_class("franka_revo2").__name__ == "FrankaRevo2Config"
assert (
    TeleoperatorConfig.get_choice_class("quest3_franka_revo2").__name__
    == "Quest3FrankaRevo2Config"
)
"""

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=_subprocess_env(),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_component_configs_are_plain_dataclasses_with_exact_device_defaults() -> None:
    from lerobot.robots.config import RobotConfig
    from lerobot.robots.franka_fer.franka_fer_config import (
        FrankaFERComponentConfig,
        FrankaFERConfig,
    )
    from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig, Revo2Config

    arm = FrankaFERComponentConfig()
    hand = Revo2ComponentConfig()

    assert is_dataclass(FrankaFERComponentConfig)
    assert is_dataclass(Revo2ComponentConfig)
    assert not issubclass(FrankaFERComponentConfig, RobotConfig)
    assert not issubclass(Revo2ComponentConfig, RobotConfig)
    assert not issubclass(FrankaFERComponentConfig, draccus.ChoiceRegistry)
    assert not issubclass(Revo2ComponentConfig, draccus.ChoiceRegistry)
    assert issubclass(FrankaFERConfig, FrankaFERComponentConfig)
    assert issubclass(Revo2Config, Revo2ComponentConfig)
    assert not hasattr(arm, "id")
    assert not hasattr(arm, "calibration_dir")
    assert not hasattr(arm, "type")
    assert not hasattr(hand, "id")
    assert not hasattr(hand, "calibration_dir")
    assert not hasattr(hand, "type")

    assert arm.server_ip == "127.0.0.1"
    assert arm.server_port == 5000
    assert arm.socket_timeout_s == 1.0
    assert arm.home_position == [
        0.0,
        -1.3089969389957472,
        0.0,
        -2.8797932657906435,
        0.0,
        3.141592653589793,
        0.0,
    ]
    assert hand.port == "/dev/ttyACM0"
    assert hand.baudrate == 460800
    assert hand.slave_id == 127
    assert hand.command_speed == 500
    assert hand.home_position_threshold == 50
    assert hand.home_timeout_s == 5.0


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
def test_franka_component_and_standalone_configs_reject_the_same_invalid_transport(
    override: dict[str, object], message: str
) -> None:
    from lerobot.robots.franka_fer.franka_fer_config import (
        FrankaFERComponentConfig,
        FrankaFERConfig,
    )

    for config_type in (FrankaFERComponentConfig, FrankaFERConfig):
        with pytest.raises(ValueError, match=message):
            config_type(**override)


@pytest.mark.parametrize(
    ("override", "message"),
    (
        ({"port": ""}, "port"),
        ({"baudrate": 12345}, "baudrate"),
        ({"slave_id": 248}, "slave_id"),
        ({"command_speed": 0}, "command_speed"),
        ({"home_position_threshold": -1}, "home_position_threshold"),
        ({"home_timeout_s": 0.0}, "home_timeout_s"),
    ),
)
def test_revo2_component_and_standalone_configs_reject_the_same_invalid_transport(
    override: dict[str, object], message: str
) -> None:
    from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig, Revo2Config

    for config_type in (Revo2ComponentConfig, Revo2Config):
        with pytest.raises(ValueError, match=message):
            config_type(**override)


def test_franka_standalone_factory_constructs_exact_disconnected_robot(monkeypatch, tmp_path) -> None:
    from lerobot.robots import robot as robot_module
    from lerobot.robots.franka_fer.franka_fer import FrankaFER
    from lerobot.robots.franka_fer.franka_fer_config import FrankaFERConfig
    from lerobot.robots.utils import make_robot_from_config

    _forbid_transport_and_input_start(monkeypatch)
    monkeypatch.setattr(robot_module, "HF_LEROBOT_CALIBRATION", tmp_path / "calibration")
    config = FrankaFERConfig(
        id="task7-standalone-arm",
        calibration_dir=tmp_path / "standalone-arm",
        server_ip="127.0.0.23",
        socket_timeout_s=0.25,
    )

    robot = make_robot_from_config(config)

    assert type(robot) is FrankaFER
    assert robot.config is config
    assert not robot.is_connected


@pytest.mark.parametrize("registered_child", ("arm", "hand"))
def test_composite_config_rejects_registered_child_configs(registered_child: str) -> None:
    from lerobot.robots.franka_fer.franka_fer_config import (
        FrankaFERComponentConfig,
        FrankaFERConfig,
    )
    from lerobot.robots.franka_revo2.config_franka_revo2 import FrankaRevo2Config
    from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig, Revo2Config

    kwargs = {
        "arm": FrankaFERComponentConfig(),
        "hand": Revo2ComponentConfig(),
    }
    kwargs[registered_child] = FrankaFERConfig() if registered_child == "arm" else Revo2Config()

    with pytest.raises(TypeError):
        FrankaRevo2Config(**kwargs)


def test_composite_factory_materializes_exact_child_configs_without_alias_or_transport(
    monkeypatch, tmp_path
) -> None:
    from lerobot.robots import robot as robot_module
    from lerobot.robots.franka_fer.franka_fer import FrankaFER
    from lerobot.robots.franka_fer.franka_fer_config import (
        FrankaFERComponentConfig,
        FrankaFERConfig,
    )
    from lerobot.robots.franka_revo2.config_franka_revo2 import FrankaRevo2Config
    from lerobot.robots.franka_revo2.franka_revo2 import FrankaRevo2Robot
    from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig, Revo2Config
    from lerobot.robots.revo2.revo2 import Revo2Robot
    from lerobot.robots.utils import make_robot_from_config

    _forbid_transport_and_input_start(monkeypatch)
    monkeypatch.setattr(robot_module, "HF_LEROBOT_CALIBRATION", tmp_path / "calibration")
    home_position = [0.1, -1.2, 0.2, -2.8, 0.3, 3.0, 0.4]
    arm_component = FrankaFERComponentConfig(
        server_ip="127.0.0.37",
        server_port=5000,
        socket_timeout_s=0.25,
        home_position=home_position,
    )
    hand_component = Revo2ComponentConfig(
        port="/dev/task7-fake",
        baudrate=115200,
        slave_id=42,
        command_speed=321,
        home_position_threshold=17,
        home_timeout_s=2.5,
    )
    config = FrankaRevo2Config(
        id="task7-composite",
        calibration_dir=tmp_path / "composite",
        arm=arm_component,
        hand=hand_component,
    )

    robot = make_robot_from_config(config)

    assert type(config.arm) is FrankaFERComponentConfig
    assert type(config.hand) is Revo2ComponentConfig
    assert type(robot) is FrankaRevo2Robot
    assert type(robot.arm) is FrankaFER
    assert type(robot.hand) is Revo2Robot
    assert type(robot.arm.config) is FrankaFERConfig
    assert type(robot.hand.config) is Revo2Config
    assert robot.arm.config.id is None
    assert robot.arm.config.calibration_dir is None
    assert robot.hand.config.id is None
    assert robot.hand.config.calibration_dir is None

    assert robot.arm.config.server_ip == "127.0.0.37"
    assert robot.arm.config.server_port == 5000
    assert robot.arm.config.socket_timeout_s == 0.25
    assert robot.arm.config.home_position == [0.1, -1.2, 0.2, -2.8, 0.3, 3.0, 0.4]
    assert robot.hand.config.port == "/dev/task7-fake"
    assert robot.hand.config.baudrate == 115200
    assert robot.hand.config.slave_id == 42
    assert robot.hand.config.command_speed == 321
    assert robot.hand.config.home_position_threshold == 17
    assert robot.hand.config.home_timeout_s == 2.5

    assert robot.arm.config.home_position is not arm_component.home_position
    arm_component.home_position[0] = 1.5
    assert robot.arm.config.home_position[0] == 0.1
    assert not robot.arm.is_connected
    assert not robot.hand.is_connected
    assert not robot.is_connected


def test_quest_factory_constructs_exact_idle_single_owner(monkeypatch, tmp_path) -> None:
    from lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2 import (
        Quest3FrankaRevo2Config,
    )
    from lerobot.teleoperators.quest3_franka_revo2.quest3_franka_revo2 import (
        Quest3FrankaRevo2,
    )
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    _forbid_transport_and_input_start(monkeypatch)
    config = Quest3FrankaRevo2Config(
        id="task7-quest",
        calibration_dir=tmp_path / "quest",
    )

    teleop = make_teleoperator_from_config(config)

    assert type(teleop) is Quest3FrankaRevo2
    assert teleop.config is config
    assert teleop._stream.thread is None
    assert teleop._stream.receiver is None
    assert teleop._stream.client is None
    assert not teleop.is_connected


def test_draccus_parses_nested_composite_without_component_choice_tags() -> None:
    import lerobot.teleoperate as teleoperate_module
    from lerobot.robots.franka_fer.franka_fer_config import FrankaFERComponentConfig
    from lerobot.robots.franka_revo2.config_franka_revo2 import FrankaRevo2Config
    from lerobot.robots.revo2.config_revo2 import Revo2ComponentConfig
    from lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2 import (
        Quest3FrankaRevo2Config,
    )

    cfg = draccus.parse(
        teleoperate_module.TeleoperateConfig,
        args=[
            "--robot.type=franka_revo2",
            "--robot.arm.server_ip=127.0.0.1",
            "--robot.arm.socket_timeout_s=0.25",
            "--robot.hand.port=/dev/task7-fake",
            "--robot.hand.command_speed=321",
            "--teleop.type=quest3_franka_revo2",
            "--fps=60",
            "--display_data=false",
        ],
    )

    assert type(cfg.robot) is FrankaRevo2Config
    assert type(cfg.robot.arm) is FrankaFERComponentConfig
    assert type(cfg.robot.hand) is Revo2ComponentConfig
    assert cfg.robot.arm.server_ip == "127.0.0.1"
    assert cfg.robot.arm.socket_timeout_s == 0.25
    assert cfg.robot.hand.port == "/dev/task7-fake"
    assert cfg.robot.hand.command_speed == 321
    assert type(cfg.teleop) is Quest3FrankaRevo2Config
    assert cfg.fps == 60
    assert cfg.display_data is False


def test_draccus_retains_standalone_franka_choice() -> None:
    import lerobot.teleoperate as teleoperate_module
    from lerobot.robots.franka_fer.franka_fer_config import FrankaFERConfig
    from lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2 import (
        Quest3FrankaRevo2Config,
    )

    cfg = draccus.parse(
        teleoperate_module.TeleoperateConfig,
        args=[
            "--robot.type=franka_fer",
            "--robot.server_ip=127.0.0.1",
            "--teleop.type=quest3_franka_revo2",
        ],
    )

    assert type(cfg.robot) is FrankaFERConfig
    assert cfg.robot.server_ip == "127.0.0.1"
    assert type(cfg.teleop) is Quest3FrankaRevo2Config


def test_draccus_retains_standalone_revo2_choice() -> None:
    import lerobot.teleoperate as teleoperate_module
    from lerobot.robots.revo2.config_revo2 import Revo2Config
    from lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2 import (
        Quest3FrankaRevo2Config,
    )

    cfg = draccus.parse(
        teleoperate_module.TeleoperateConfig,
        args=[
            "--robot.type=revo2",
            "--robot.port=/dev/task7-fake",
            "--teleop.type=quest3_franka_revo2",
        ],
    )

    assert type(cfg.robot) is Revo2Config
    assert cfg.robot.port == "/dev/task7-fake"
    assert type(cfg.teleop) is Quest3FrankaRevo2Config


def test_fresh_teleoperate_help_exposes_nested_component_flags_without_nested_types(tmp_path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "lerobot.teleoperate", "--help"],
        cwd=tmp_path,
        env=_subprocess_env(),
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--robot.arm.server_ip" in completed.stdout
    assert "--robot.hand.port" in completed.stdout
    assert "--robot.arm.type" not in completed.stdout
    assert "--robot.hand.type" not in completed.stdout
