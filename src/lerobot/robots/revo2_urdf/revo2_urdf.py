"""PyBullet Robot implementation for the packaged Revo 2 right-hand URDF."""

import math
from importlib import import_module
from typing import Any

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_revo2_urdf import Revo2URDFConfig
from .model import (
    ACTIVE_JOINTS,
    MIMIC_JOINTS,
    PUBLIC_ACTION_FIELDS,
    PUBLIC_TO_URDF_JOINT,
    packaged_urdf_path,
    validate_live_model,
    validate_urdf_metadata,
)


class Revo2URDFRobot(Robot):
    """Execute right-hand joint targets against the packaged Revo 2 PyBullet model."""

    config_class = Revo2URDFConfig
    name = "revo2_urdf"

    def __init__(self, config: Revo2URDFConfig):
        super().__init__(config)
        self.config = config
        self._pybullet = None
        self._client_id: int | None = None
        self._body_id: int | None = None
        self.active_joint_indices: dict[str, int] = {}
        self.mimic_joint_indices: dict[str, int] = {}

    @property
    def observation_features(self) -> dict[str, type]:
        """Describe six scalar radian joint observations."""
        return dict.fromkeys(PUBLIC_ACTION_FIELDS, float)

    @property
    def action_features(self) -> dict[str, type]:
        """Describe six scalar radian joint actions."""
        return dict.fromkeys(PUBLIC_ACTION_FIELDS, float)

    @property
    def is_connected(self) -> bool:
        """Return whether this robot owns an active PyBullet client."""
        return self._client_id is not None

    @property
    def is_calibrated(self) -> bool:
        """The fixed URDF model has no calibration procedure."""
        return True

    def connect(self, calibrate: bool = True) -> None:
        """Open one PyBullet client and validate the fixed-base packaged model."""
        del calibrate
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        pybullet = import_module("pybullet")
        connection_mode = pybullet.GUI if self.config.use_gui else pybullet.DIRECT
        client_id = pybullet.connect(connection_mode)
        try:
            body_id = pybullet.loadURDF(
                str(packaged_urdf_path()), useFixedBase=True, physicsClientId=client_id
            )
            validate_urdf_metadata(packaged_urdf_path())
            joint_indices = validate_live_model(pybullet, client_id, body_id)
            if self.config.use_gui:
                pybullet.resetDebugVisualizerCamera(
                    cameraDistance=0.35,
                    cameraYaw=50.0,
                    cameraPitch=-35.0,
                    cameraTargetPosition=(0.0, 0.04, 0.08),
                    physicsClientId=client_id,
                )
        except Exception:
            pybullet.disconnect(physicsClientId=client_id)
            raise

        self._pybullet = pybullet
        self._client_id = client_id
        self._body_id = body_id
        self.active_joint_indices = {
            joint_name: joint_indices[joint_name] for joint_name in PUBLIC_TO_URDF_JOINT.values()
        }
        self.mimic_joint_indices = {mimic.urdf_name: joint_indices[mimic.urdf_name] for mimic in MIMIC_JOINTS}

    def calibrate(self) -> None:
        """Perform no calibration because this is a fixed simulation model."""

    def configure(self) -> None:
        """Perform no configuration because motor dynamics are out of scope."""

    def _require_connected(self) -> tuple[Any, int, int]:
        if not self.is_connected or self._pybullet is None or self._body_id is None:
            raise DeviceNotConnectedError(f"{self} is not connected")
        return self._pybullet, self._client_id, self._body_id

    def get_observation(self) -> dict[str, float]:
        """Read the active joint positions in the exact public schema order."""
        pybullet, client_id, body_id = self._require_connected()
        return {
            field: float(
                pybullet.getJointState(
                    body_id, self.active_joint_indices[joint_name], physicsClientId=client_id
                )[0]
            )
            for field, joint_name in PUBLIC_TO_URDF_JOINT.items()
        }

    def send_action(self, action: dict[str, Any]) -> dict[str, float]:
        """Validate, clip, and set active plus dependent right-hand joint states."""
        pybullet, client_id, body_id = self._require_connected()
        if set(action) != set(PUBLIC_ACTION_FIELDS):
            raise ValueError("Action fields must exactly match the Revo 2 public schema")

        sent_action: dict[str, float] = {}
        for field, joint_name in PUBLIC_TO_URDF_JOINT.items():
            try:
                value = float(action[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Action value for {field} must be finite") from exc
            if not math.isfinite(value):
                raise ValueError(f"Action value for {field} must be finite")
            lower, upper = ACTIVE_JOINTS[joint_name].limits
            sent_action[field] = min(max(value, lower), upper)

        for field, joint_name in PUBLIC_TO_URDF_JOINT.items():
            pybullet.resetJointState(
                body_id,
                self.active_joint_indices[joint_name],
                sent_action[field],
                physicsClientId=client_id,
            )

        for mimic in MIMIC_JOINTS:
            source_field = f"{mimic.source_joint}.pos"
            pybullet.resetJointState(
                body_id,
                self.mimic_joint_indices[mimic.urdf_name],
                sent_action[source_field] * mimic.multiplier + mimic.offset,
                physicsClientId=client_id,
            )

        return sent_action

    def disconnect(self) -> None:
        """Close only this robot's PyBullet client; repeated calls are no-ops."""
        if not self.is_connected:
            return
        self._pybullet.disconnect(physicsClientId=self._client_id)
        self._pybullet = None
        self._client_id = None
        self._body_id = None
        self.active_joint_indices = {}
        self.mimic_joint_indices = {}
