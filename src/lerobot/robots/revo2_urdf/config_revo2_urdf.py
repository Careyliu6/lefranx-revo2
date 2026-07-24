"""Configuration for the packaged Revo 2 PyBullet robot."""

from dataclasses import dataclass

from ..config import RobotConfig


@RobotConfig.register_subclass("revo2_urdf")
@dataclass
class Revo2URDFConfig(RobotConfig):
    """Select whether PyBullet connects with its GUI or DIRECT backend."""

    use_gui: bool = True
