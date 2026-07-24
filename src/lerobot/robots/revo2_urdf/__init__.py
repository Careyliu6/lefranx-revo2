"""PyBullet execution model for the official Revo 2 right hand."""

from .config_revo2_urdf import Revo2URDFConfig
from .revo2_urdf import Revo2URDFRobot

__all__ = ["Revo2URDFConfig", "Revo2URDFRobot"]
