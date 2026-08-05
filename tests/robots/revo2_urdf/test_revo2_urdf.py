import pytest

from lerobot.robots.config import RobotConfig
from lerobot.robots.revo2_urdf import Revo2URDFConfig, Revo2URDFRobot
from lerobot.robots.revo2_urdf.model import MIMIC_JOINTS, PUBLIC_TO_URDF_JOINT


def test_config_is_registered_with_gui_as_its_default_connection_mode():
    config = Revo2URDFConfig()

    assert config.type == "revo2_urdf"
    assert config.use_gui is True
    assert RobotConfig.get_choice_class("revo2_urdf") is Revo2URDFConfig


@pytest.fixture
def robot(tmp_path):
    instance = Revo2URDFRobot(Revo2URDFConfig(use_gui=False, calibration_dir=tmp_path))
    yield instance
    instance.disconnect()


def test_direct_connect_loads_and_validates_all_active_and_mimic_joints(robot):
    assert not robot.is_connected

    robot.connect()

    assert robot.is_connected
    assert tuple(robot.active_joint_indices) == tuple(PUBLIC_TO_URDF_JOINT.values())
    assert tuple(robot.mimic_joint_indices) == tuple(mimic.urdf_name for mimic in MIMIC_JOINTS)

    robot.disconnect()
    robot.disconnect()
    assert not robot.is_connected


@pytest.mark.parametrize(
    "action",
    [
        {"right_thumb_proximal_joint.pos": 0.0},
        {**dict.fromkeys(PUBLIC_TO_URDF_JOINT, 0.0), "unexpected.pos": 0.0},
        {**dict.fromkeys(PUBLIC_TO_URDF_JOINT, 0.0), "right_index_proximal_joint.pos": float("nan")},
    ],
)
def test_send_action_rejects_non_exact_or_non_finite_schema(robot, action):
    robot.connect()

    with pytest.raises(ValueError):
        robot.send_action(action)


def test_send_action_clips_active_joints_and_updates_mimic_joint_states(robot):
    robot.connect()
    action = {
        "right_thumb_proximal_joint.pos": 2.0,
        "right_thumb_metacarpal_joint.pos": -1.0,
        "right_index_proximal_joint.pos": 2.0,
        "right_middle_proximal_joint.pos": 0.2,
        "right_ring_proximal_joint.pos": 0.3,
        "right_pinky_proximal_joint.pos": 0.4,
    }

    sent_action = robot.send_action(action)
    pybullet, client_id, body_id = robot._require_connected()

    assert sent_action == {
        "right_thumb_proximal_joint.pos": 1.03,
        "right_thumb_metacarpal_joint.pos": 0.0,
        "right_index_proximal_joint.pos": 1.41,
        "right_middle_proximal_joint.pos": 0.2,
        "right_ring_proximal_joint.pos": 0.3,
        "right_pinky_proximal_joint.pos": 0.4,
    }
    assert (
        pybullet.getJointState(
            body_id, robot.active_joint_indices["right_index_proximal_joint"], physicsClientId=client_id
        )[0]
        == 1.41
    )
    assert pybullet.getJointState(
        body_id, robot.mimic_joint_indices["right_index_distal_joint"], physicsClientId=client_id
    )[0] == pytest.approx(1.41 * 1.155)


def test_non_finite_last_action_field_leaves_all_joint_states_unchanged(robot):
    robot.connect()
    initial_action = dict(zip(PUBLIC_TO_URDF_JOINT, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), strict=True))
    robot.send_action(initial_action)
    pybullet, client_id, body_id = robot._require_connected()
    all_joint_indices = robot.active_joint_indices | robot.mimic_joint_indices

    def joint_positions() -> dict[str, float]:
        return {
            name: pybullet.getJointState(body_id, index, physicsClientId=client_id)[0]
            for name, index in all_joint_indices.items()
        }

    before = joint_positions()
    invalid_action = dict(zip(PUBLIC_TO_URDF_JOINT, (0.7, 0.8, 0.9, 1.0, 1.1, float("nan")), strict=True))

    with pytest.raises(ValueError):
        robot.send_action(invalid_action)

    assert joint_positions() == before


def test_observation_reads_active_joint_values_in_the_public_order(robot):
    robot.connect()
    expected = dict(zip(PUBLIC_TO_URDF_JOINT, (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), strict=True))
    robot.send_action(expected)

    assert robot.get_observation() == expected
