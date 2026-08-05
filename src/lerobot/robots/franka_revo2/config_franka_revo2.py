from dataclasses import dataclass, field

from ..config import RobotConfig
from ..franka_fer.franka_fer_config import FrankaFERComponentConfig
from ..revo2.config_revo2 import Revo2ComponentConfig


@RobotConfig.register_subclass("franka_revo2")
@dataclass
class FrankaRevo2Config(RobotConfig):
    arm: FrankaFERComponentConfig = field(default_factory=FrankaFERComponentConfig)
    hand: Revo2ComponentConfig = field(default_factory=Revo2ComponentConfig)

    def __post_init__(self) -> None:
        RobotConfig.__post_init__(self)
        if type(self.arm) is not FrankaFERComponentConfig:
            raise TypeError("arm must be an exact FrankaFERComponentConfig")
        if type(self.hand) is not Revo2ComponentConfig:
            raise TypeError("hand must be an exact Revo2ComponentConfig")
