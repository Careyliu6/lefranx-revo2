from dataclasses import dataclass, field
from ipaddress import ip_address
from math import isfinite

from ..config import RobotConfig

HOME_POSITION = [
    0.0,
    -1.3089969389957472,
    0.0,
    -2.8797932657906435,
    0.0,
    3.141592653589793,
    0.0,
]


@dataclass
class FrankaFERComponentConfig:
    server_ip: str = "127.0.0.1"
    server_port: int = 5000
    socket_timeout_s: float = 1.0
    home_position: list[float] = field(default_factory=lambda: list(HOME_POSITION))

    def __post_init__(self) -> None:
        try:
            address = ip_address(self.server_ip)
            loopback = address.is_loopback
        except ValueError:
            address = None
            loopback = False
        if not loopback:
            raise ValueError("server_ip must be a numeric loopback IP address")
        if address is None or address.version != 4:
            raise ValueError("server_ip must be an IPv4 loopback address")
        if self.server_port != 5000:
            raise ValueError("server_port must be 5000")
        if not isfinite(self.socket_timeout_s) or self.socket_timeout_s <= 0:
            raise ValueError("socket_timeout_s must be finite and positive")


@RobotConfig.register_subclass("franka_fer")
@dataclass
class FrankaFERConfig(RobotConfig, FrankaFERComponentConfig):
    def __post_init__(self) -> None:
        RobotConfig.__post_init__(self)
        FrankaFERComponentConfig.__post_init__(self)
