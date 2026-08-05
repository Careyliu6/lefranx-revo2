import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pybullet
import pytest

import lerobot.robots.revo2_urdf.model as model
from lerobot.robots.revo2_urdf.model import (
    MIMIC_JOINTS,
    PUBLIC_TO_URDF_JOINT,
    validate_urdf_metadata,
)


def test_validator_discovers_the_pinned_active_and_mimic_joint_metadata():
    urdf_path = (
        Path(__file__).parents[3]
        / "src"
        / "lerobot"
        / "robots"
        / "revo2_urdf"
        / "assets"
        / "revo2_right"
        / "urdf"
        / "revo2_right_hand.urdf"
    )

    validated = validate_urdf_metadata(urdf_path)

    assert tuple(PUBLIC_TO_URDF_JOINT) == (
        "right_thumb_proximal_joint.pos",
        "right_thumb_metacarpal_joint.pos",
        "right_index_proximal_joint.pos",
        "right_middle_proximal_joint.pos",
        "right_ring_proximal_joint.pos",
        "right_pinky_proximal_joint.pos",
    )
    assert tuple(validated.active_joints) == tuple(PUBLIC_TO_URDF_JOINT.values())
    assert validated.active_joints["right_thumb_proximal_joint"].limits == (0.0, 1.03)
    assert validated.active_joints["right_thumb_metacarpal_joint"].max_velocity == 2.6175
    assert validated.active_joints["right_index_proximal_joint"].max_velocity == 2.2685
    assert tuple(validated.mimic_joints) == tuple(mimic.urdf_name for mimic in MIMIC_JOINTS)
    assert validated.mimic_joints["right_index_distal_joint"].source_joint == "right_index_proximal_joint"
    assert validated.mimic_joints["right_index_distal_joint"].multiplier == 1.155


def test_validator_rejects_changed_mimic_joint_velocity(tmp_path):
    source_path = (
        Path(__file__).parents[3]
        / "src"
        / "lerobot"
        / "robots"
        / "revo2_urdf"
        / "assets"
        / "revo2_right"
        / "urdf"
        / "revo2_right_hand.urdf"
    )
    root = ET.parse(source_path)
    changed_limit = root.find(".//joint[@name='right_index_distal_joint']/limit")
    assert changed_limit is not None
    changed_limit.attrib["velocity"] = "9.99"
    changed_path = tmp_path / "changed.urdf"
    root.write(changed_path)

    with pytest.raises(ValueError, match="right_index_distal_joint"):
        validate_urdf_metadata(changed_path)


def test_live_validator_rejects_changed_mimic_joint_velocity(monkeypatch):
    client_id = pybullet.connect(pybullet.DIRECT)
    try:
        body_id = pybullet.loadURDF(
            str(model.packaged_urdf_path()), useFixedBase=True, physicsClientId=client_id
        )
        changed_mimic = replace(
            MIMIC_JOINTS[1], metadata=replace(MIMIC_JOINTS[1].metadata, max_velocity=9.99)
        )
        monkeypatch.setattr(model, "MIMIC_JOINTS", (MIMIC_JOINTS[0], changed_mimic, *MIMIC_JOINTS[2:]))

        with pytest.raises(ValueError, match="right_index_distal_joint"):
            model.validate_live_model(pybullet, client_id, body_id)
    finally:
        pybullet.disconnect(physicsClientId=client_id)
