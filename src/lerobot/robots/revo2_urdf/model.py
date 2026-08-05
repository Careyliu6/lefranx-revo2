"""Pinned Revo 2 right-hand URDF schema and validation helpers."""

import xml.etree.ElementTree as ET  # nosec B405 - only the packaged, pinned URDF is parsed
from dataclasses import dataclass
from pathlib import Path

PUBLIC_ACTION_FIELDS = (
    "right_thumb_proximal_joint.pos",
    "right_thumb_metacarpal_joint.pos",
    "right_index_proximal_joint.pos",
    "right_middle_proximal_joint.pos",
    "right_ring_proximal_joint.pos",
    "right_pinky_proximal_joint.pos",
)

# This is the only public-schema-to-URDF mapping.  The pinned source uses the
# same names for its active joints as the public schema without the `.pos` suffix.
PUBLIC_TO_URDF_JOINT = {field: field.removesuffix(".pos") for field in PUBLIC_ACTION_FIELDS}


@dataclass(frozen=True)
class JointMetadata:
    """Pinned metadata for one revolute URDF joint."""

    limits: tuple[float, float]
    max_velocity: float


@dataclass(frozen=True)
class MimicJoint:
    """Pinned relationship for one dependent revolute joint."""

    urdf_name: str
    source_joint: str
    multiplier: float
    metadata: JointMetadata
    offset: float = 0.0


@dataclass(frozen=True)
class ValidatedMimicJoint:
    """Verified mimic relationship parsed from a URDF."""

    source_joint: str
    multiplier: float
    offset: float


@dataclass(frozen=True)
class ValidatedModel:
    """Validated active and dependent joint metadata."""

    active_joints: dict[str, JointMetadata]
    mimic_joints: dict[str, ValidatedMimicJoint]


ACTIVE_JOINTS = {
    "right_thumb_proximal_joint": JointMetadata((0.0, 1.03), 2.5303),
    "right_thumb_metacarpal_joint": JointMetadata((0.0, 1.57), 2.6175),
    "right_index_proximal_joint": JointMetadata((0.0, 1.41), 2.2685),
    "right_middle_proximal_joint": JointMetadata((0.0, 1.41), 2.2685),
    "right_ring_proximal_joint": JointMetadata((0.0, 1.41), 2.2685),
    "right_pinky_proximal_joint": JointMetadata((0.0, 1.41), 2.2685),
}

MIMIC_JOINTS = (
    MimicJoint(
        "right_thumb_distal_joint",
        "right_thumb_proximal_joint",
        1.0,
        JointMetadata((0.0, 1.03), 2.5303),
    ),
    MimicJoint(
        "right_index_distal_joint",
        "right_index_proximal_joint",
        1.155,
        JointMetadata((0.0, 1.63), 2.2685),
    ),
    MimicJoint(
        "right_middle_distal_joint",
        "right_middle_proximal_joint",
        1.155,
        JointMetadata((0.0, 1.63), 2.2685),
    ),
    MimicJoint(
        "right_ring_distal_joint",
        "right_ring_proximal_joint",
        1.155,
        JointMetadata((0.0, 1.63), 2.2685),
    ),
    MimicJoint(
        "right_pinky_distal_joint",
        "right_pinky_proximal_joint",
        1.155,
        JointMetadata((0.0, 1.63), 2.2685),
    ),
)


def packaged_urdf_path() -> Path:
    """Return the packaged, PyBullet-loadable right-hand URDF."""
    return Path(__file__).parent / "assets" / "revo2_right" / "urdf" / "revo2_right_hand.urdf"


def _parse_joint_metadata(joint: ET.Element) -> JointMetadata:
    limit = joint.find("limit")
    if joint.attrib.get("type") != "revolute" or limit is None:
        raise ValueError(f"Expected revolute joint with limits: {joint.attrib.get('name')}")
    return JointMetadata(
        (float(limit.attrib["lower"]), float(limit.attrib["upper"])),
        float(limit.attrib["velocity"]),
    )


def validate_urdf_metadata(urdf_path: Path) -> ValidatedModel:
    """Reject a URDF whose pinned active or mimic metadata has changed."""
    root = ET.parse(urdf_path).getroot()  # nosec B314 - urdf_path is an internal packaged asset
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}

    active_joints: dict[str, JointMetadata] = {}
    for joint_name, expected in ACTIVE_JOINTS.items():
        if joint_name not in joints:
            raise ValueError(f"Missing expected active joint: {joint_name}")
        actual = _parse_joint_metadata(joints[joint_name])
        if actual != expected:
            raise ValueError(f"Unexpected metadata for active joint: {joint_name}")
        active_joints[joint_name] = actual

    mimic_joints: dict[str, ValidatedMimicJoint] = {}
    for expected in MIMIC_JOINTS:
        if expected.urdf_name not in joints:
            raise ValueError(f"Missing expected mimic joint: {expected.urdf_name}")
        if _parse_joint_metadata(joints[expected.urdf_name]) != expected.metadata:
            raise ValueError(f"Unexpected metadata for mimic joint: {expected.urdf_name}")
        mimic = joints[expected.urdf_name].find("mimic")
        if mimic is None:
            raise ValueError(f"Missing mimic relation: {expected.urdf_name}")
        actual = ValidatedMimicJoint(
            mimic.attrib["joint"],
            float(mimic.attrib.get("multiplier", "1")),
            float(mimic.attrib.get("offset", "0")),
        )
        if actual != ValidatedMimicJoint(expected.source_joint, expected.multiplier, expected.offset):
            raise ValueError(f"Unexpected mimic relation: {expected.urdf_name}")
        mimic_joints[expected.urdf_name] = actual

    return ValidatedModel(active_joints=active_joints, mimic_joints=mimic_joints)


def validate_live_model(pybullet, client_id: int, body_id: int) -> dict[str, int]:
    """Reject a loaded PyBullet model whose active/mimic joint metadata disagrees."""
    joint_infos = {
        pybullet.getJointInfo(body_id, index, physicsClientId=client_id)[1].decode(): (
            index,
            pybullet.getJointInfo(body_id, index, physicsClientId=client_id),
        )
        for index in range(pybullet.getNumJoints(body_id, physicsClientId=client_id))
    }
    expected_joints = {**ACTIVE_JOINTS, **{mimic.urdf_name: mimic.metadata for mimic in MIMIC_JOINTS}}
    joint_indices: dict[str, int] = {}
    for joint_name in expected_joints:
        if joint_name not in joint_infos:
            raise ValueError(f"Missing expected loaded joint: {joint_name}")
        joint_index, joint_info = joint_infos[joint_name]
        if joint_info[2] != pybullet.JOINT_REVOLUTE:
            raise ValueError(f"Expected loaded revolute joint: {joint_name}")
        expected = expected_joints[joint_name]
        if (joint_info[8], joint_info[9]) != expected.limits or joint_info[11] != expected.max_velocity:
            raise ValueError(f"Unexpected loaded metadata for joint: {joint_name}")
        joint_indices[joint_name] = joint_index
    return joint_indices
