import importlib.metadata
import os
import posixpath
import re
import socket
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

from lerobot.robots.revo2_urdf import Revo2URDFConfig, Revo2URDFRobot
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.teleoperate import teleop_loop
from lerobot.teleoperators.quest3_revo2.config_quest3_revo2 import Quest3Revo2Config
from lerobot.teleoperators.quest3_revo2.quest3_revo2 import Quest3Revo2
from tests.teleoperators.quest3_revo2.conftest import bend_finger, landmarks_line, make_open_frame, wrist_line

REPOSITORY_ROOT = Path(__file__).parents[2]
WORKSPACE_ROOT = REPOSITORY_ROOT.parents[1]


class _VirtualHTSClient:
    def __init__(self, port: int) -> None:
        self.port = port
        self.socket: socket.socket | None = None

    def connect(self) -> None:
        deadline = time.monotonic() + 1.0
        while True:
            candidate = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                candidate.connect(("127.0.0.1", self.port))
            except ConnectionRefusedError:
                candidate.close()
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)
                continue
            self.socket = candidate
            return

    def send(self, line: str) -> None:
        assert self.socket is not None
        self.socket.sendall((line + "\n").encode())

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None


def _unused_local_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def _connect_with_open_hand_calibration(teleop: Quest3Revo2) -> _VirtualHTSClient:
    client = _VirtualHTSClient(teleop.config.port)
    sender_error: list[BaseException] = []

    def send_calibration_frames() -> None:
        try:
            client.connect()
            client.send(wrist_line())
            client.send(landmarks_line(make_open_frame()))
            time.sleep(0.015)
            client.send(landmarks_line(make_open_frame()))
        except BaseException as exc:
            sender_error.append(exc)

    sender = threading.Thread(target=send_calibration_frames, daemon=True)
    sender.start()
    teleop.connect()
    sender.join(1.0)
    assert not sender.is_alive()
    if sender_error:
        raise sender_error[0]
    return client


def _wait_for_nonzero_index_action(teleop: Quest3Revo2) -> dict[str, float]:
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        action = teleop.get_action()
        if action["right_index_proximal_joint.pos"] > 0.09:
            return action
        time.sleep(0.002)
    raise AssertionError("Retargeted index action did not arrive")


def test_normal_teleoperate_import_registers_quest3_revo2_config_types(tmp_path) -> None:
    script = """
import sys

sys.modules['hand_tracking_sdk'] = None

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
import lerobot.teleoperate

assert RobotConfig.get_choice_class('revo2_urdf').__name__ == 'Revo2URDFConfig'
assert TeleoperatorConfig.get_choice_class('quest3_revo2').__name__ == 'Quest3Revo2Config'
"""
    env = os.environ | {"PYTHONPATH": str(REPOSITORY_ROOT / "src")}

    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, check=True)


def test_factories_construct_exact_quest3_revo2_components(tmp_path) -> None:
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    robot = make_robot_from_config(Revo2URDFConfig(use_gui=False, calibration_dir=tmp_path))
    teleop = make_teleoperator_from_config(Quest3Revo2Config())

    assert type(robot) is Revo2URDFRobot
    assert type(teleop) is Quest3Revo2


def test_teleop_loop_passes_real_quest_retargeted_schema_to_direct_revo2(tmp_path) -> None:
    teleop = Quest3Revo2(
        Quest3Revo2Config(
            host="127.0.0.1",
            port=_unused_local_port(),
            landmark_stale_threshold_s=0.5,
            connect_calibration_timeout_s=1.0,
            min_stable_calibration_duration_s=0.01,
            min_new_landmark_frames=2,
        )
    )
    robot = Revo2URDFRobot(Revo2URDFConfig(use_gui=False, calibration_dir=tmp_path))
    client = _connect_with_open_hand_calibration(teleop)
    try:
        client.send(landmarks_line(bend_finger(make_open_frame(), "index", 0.5)))
        expected_action = _wait_for_nonzero_index_action(teleop)

        assert teleop.action_features == robot.action_features
        assert tuple(expected_action) == PUBLIC_ACTION_FIELDS

        robot.connect()
        teleop_loop(teleop, robot, fps=200, duration=0.01)

        assert robot.get_observation() == pytest.approx(expected_action)
    finally:
        robot.disconnect()
        teleop.disconnect()
        client.close()


def test_quest3_revo2_extra_and_wheel_are_self_contained(tmp_path) -> None:
    metadata = (REPOSITORY_ROOT / "pyproject.toml").read_text()
    assert re.search(
        r'^quest3-revo2 = \["hand-tracking-sdk==1\.1\.0", "pybullet==3\.2\.7"\]$', metadata, flags=re.MULTILINE
    )
    all_extra = re.search(r"^all = \[(?P<contents>.*?)^\]$", metadata, flags=re.MULTILINE | re.DOTALL)
    assert all_extra is not None
    assert '"lerobot[quest3-revo2]"' in all_extra.group("contents")

    wheel_dir = tmp_path / "wheel"
    try:
        importlib.metadata.version("build")
    except importlib.metadata.PackageNotFoundError:
        build_command = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_dir),
            ".",
        ]
    else:
        build_command = [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheel_dir)]
    subprocess.run(build_command, cwd=REPOSITORY_ROOT, check=True)
    wheel_path = next(wheel_dir.glob("lerobot-*.whl"))

    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
        asset_root = "lerobot/robots/revo2_urdf/assets/revo2_right"
        urdf_name = f"{asset_root}/urdf/revo2_right_hand.urdf"
        assert {urdf_name, f"{asset_root}/LICENSE", f"{asset_root}/SOURCE.md"} <= names
        referenced_meshes = {
            posixpath.normpath((Path(urdf_name).parent / mesh.attrib["filename"]).as_posix())
            for mesh in ElementTree.fromstring(wheel.read(urdf_name)).iterfind(".//mesh")
        }
        assert referenced_meshes <= names
        assert not any("left" in name.lower() for name in names if name.lower().endswith(".stl"))
        wheel.extractall(tmp_path / "unpacked")

    unpacked = tmp_path / "unpacked"
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    script = f"""
import sys
from pathlib import Path

workspace = Path({str(WORKSPACE_ROOT)!r}).resolve()
unpacked = Path({str(unpacked)!r}).resolve()
non_workspace_paths = [
    path
    for path in sys.path
    if path
    and not Path(path).resolve().is_relative_to(workspace)
    and Path(path).resolve() != unpacked
]
sys.path[:] = [str(unpacked), *non_workspace_paths]
assert all(not Path(path).resolve().is_relative_to(workspace) for path in sys.path if path)

import lerobot
assert Path(lerobot.__file__).resolve().is_relative_to(unpacked)
from lerobot.teleoperators.config import TeleoperatorConfig
import lerobot.teleoperate

assert Path(lerobot.teleoperate.__file__).resolve().is_relative_to(unpacked)
assert TeleoperatorConfig.get_choice_class('quest3_revo2').__name__ == 'Quest3Revo2Config'
assert 'hand_tracking_sdk' not in sys.modules
from lerobot.robots.revo2_urdf import Revo2URDFConfig, Revo2URDFRobot

robot = Revo2URDFRobot(Revo2URDFConfig(use_gui=False))
robot.connect()
assert set(robot.get_observation()) == {{
    'right_thumb_proximal_joint.pos',
    'right_thumb_metacarpal_joint.pos',
    'right_index_proximal_joint.pos',
    'right_middle_proximal_joint.pos',
    'right_ring_proximal_joint.pos',
    'right_pinky_proximal_joint.pos',
}}
robot.disconnect()
"""
    env = os.environ | {"PYTHONPATH": str(unpacked)}
    subprocess.run([sys.executable, "-c", script], cwd=isolated, env=env, check=True)
