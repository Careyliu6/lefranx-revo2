"""Configuration for a physical BrainCo Revo 2 right hand."""

from dataclasses import dataclass

from ..config import RobotConfig

SUPPORTED_BAUDRATES = {19200, 57600, 115200, 460800, 1_000_000, 2_000_000, 3_000_000, 5_000_000}


@dataclass
class Revo2ComponentConfig:
    """Fixed Modbus transport and homing parameters for the physical hand."""

    port: str = "/dev/ttyACM0"
    baudrate: int = 460800
    slave_id: int = 127
    command_speed: int = 500
    home_position_threshold: int = 50
    home_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if not self.port:
            raise ValueError("port must be non-empty")
        if self.baudrate not in SUPPORTED_BAUDRATES:
            raise ValueError("baudrate is not supported by the BrainCo SDK")
        if not 0 <= self.slave_id <= 247:
            raise ValueError("slave_id must be in [0, 247]")
        if not 1 <= self.command_speed <= 1000:
            raise ValueError("command_speed must be in [1, 1000]")
        if not 0 <= self.home_position_threshold <= 1000:
            raise ValueError("home_position_threshold must be in [0, 1000]")
        if self.home_timeout_s <= 0:
            raise ValueError("home_timeout_s must be positive")


@RobotConfig.register_subclass("revo2")
@dataclass
class Revo2Config(RobotConfig, Revo2ComponentConfig):
    """Registered standalone BrainCo Revo 2 robot configuration."""

    def __post_init__(self) -> None:
        RobotConfig.__post_init__(self)
        Revo2ComponentConfig.__post_init__(self)
