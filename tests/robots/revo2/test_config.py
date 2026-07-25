import pytest

from lerobot.robots.revo2.config_revo2 import Revo2Config


def test_config_has_exact_hardware_defaults() -> None:
    config = Revo2Config()

    assert config.type == "revo2"
    assert config.port == "/dev/ttyACM0"
    assert config.baudrate == 460800
    assert config.slave_id == 127
    assert config.command_speed == 500
    assert config.home_position_threshold == 50
    assert config.home_timeout_s == 5.0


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
def test_config_rejects_values_outside_transport_and_command_ranges(
    override: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Revo2Config(**override)
