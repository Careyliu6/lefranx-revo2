import math
from collections.abc import Callable
from dataclasses import replace

from hand_tracking_sdk import HandFrame, HandLandmarks, HandSide, JointName, WristPose

_JOINT_INDEX = {joint: index for index, joint in enumerate(JointName)}


def make_open_frame(*, timestamp_ns: int = 1) -> HandFrame:
    points = (
        (0.0, 0.0, 0.0),  # Wrist
        (-0.25, 0.25, 0.0),  # ThumbMetacarpal
        (-0.60, 0.55, 0.0),  # ThumbProximal
        (-0.775, 0.70, 0.0),  # ThumbDistal
        (-0.915, 0.82, 0.0),  # ThumbTip
        (-0.35, 0.95, 0.0),  # IndexProximal
        (-0.35, 1.30, 0.0),  # IndexIntermediate
        (-0.35, 1.62, 0.0),  # IndexDistal
        (-0.35, 1.90, 0.0),  # IndexTip
        (0.0, 1.00, 0.0),  # MiddleProximal
        (0.0, 1.38, 0.0),  # MiddleIntermediate
        (0.0, 1.72, 0.0),  # MiddleDistal
        (0.0, 2.02, 0.0),  # MiddleTip
        (0.32, 0.94, 0.0),  # RingProximal
        (0.32, 1.29, 0.0),  # RingIntermediate
        (0.32, 1.60, 0.0),  # RingDistal
        (0.32, 1.87, 0.0),  # RingTip
        (0.58, 0.82, 0.0),  # LittleProximal
        (0.58, 1.13, 0.0),  # LittleIntermediate
        (0.58, 1.40, 0.0),  # LittleDistal
        (0.58, 1.64, 0.0),  # LittleTip
    )
    return HandFrame(
        side=HandSide.RIGHT,
        frame_id="test_right_hand",
        wrist=WristPose(3.0, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
        landmarks=HandLandmarks(points=points),
        sequence_id=0,
        recv_ts_ns=timestamp_ns,
        recv_time_unix_ns=None,
        source_ts_ns=None,
        wrist_recv_ts_ns=timestamp_ns,
        landmarks_recv_ts_ns=timestamp_ns,
    )


def with_points(
    frame: HandFrame,
    updates: dict[JointName, tuple[float, float, float]],
) -> HandFrame:
    points = list(frame.landmarks.points)
    for joint, point in updates.items():
        points[_JOINT_INDEX[joint]] = point
    return replace(frame, landmarks=HandLandmarks(points=tuple(points)))


def _normalize(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector)


def bend_finger(frame: HandFrame, finger: str, angle_rad: float) -> HandFrame:
    joints = {
        "thumb": (JointName.THUMB_METACARPAL, JointName.THUMB_PROXIMAL, JointName.THUMB_DISTAL, JointName.THUMB_TIP),
        "index": (JointName.INDEX_PROXIMAL, JointName.INDEX_INTERMEDIATE, JointName.INDEX_DISTAL, JointName.INDEX_TIP),
        "middle": (JointName.MIDDLE_PROXIMAL, JointName.MIDDLE_INTERMEDIATE, JointName.MIDDLE_DISTAL, JointName.MIDDLE_TIP),
        "ring": (JointName.RING_PROXIMAL, JointName.RING_INTERMEDIATE, JointName.RING_DISTAL, JointName.RING_TIP),
        "little": (JointName.LITTLE_PROXIMAL, JointName.LITTLE_INTERMEDIATE, JointName.LITTLE_DISTAL, JointName.LITTLE_TIP),
    }[finger]
    before, pivot, distal_joint, tip_joint = joints
    before_point = frame.get_joint(before)
    pivot_point = frame.get_joint(pivot)
    incoming = _normalize(tuple(a - b for a, b in zip(pivot_point, before_point, strict=True)))
    tangent = _normalize((-incoming[1], incoming[0], 0.0))
    outgoing = tuple(
        math.cos(angle_rad) * incoming[i] + math.sin(angle_rad) * tangent[i] for i in range(3)
    )
    distal = tuple(pivot_point[i] + 0.28 * outgoing[i] for i in range(3))
    tip = tuple(distal[i] + 0.24 * outgoing[i] for i in range(3))
    return with_points(frame, {distal_joint: distal, tip_joint: tip})


def move_thumb_inward(frame: HandFrame, angle_rad: float) -> HandFrame:
    metacarpal = frame.get_joint(JointName.THUMB_METACARPAL)
    proximal = frame.get_joint(JointName.THUMB_PROXIMAL)
    direction = tuple(a - b for a, b in zip(proximal, metacarpal, strict=True))
    cos_angle = math.cos(-angle_rad)
    sin_angle = math.sin(-angle_rad)
    rotated = (
        cos_angle * direction[0] - sin_angle * direction[1],
        sin_angle * direction[0] + cos_angle * direction[1],
        direction[2],
    )
    new_proximal = tuple(metacarpal[i] + rotated[i] for i in range(3))
    unit = _normalize(rotated)
    distal = tuple(new_proximal[i] + 0.28 * unit[i] for i in range(3))
    tip = tuple(distal[i] + 0.24 * unit[i] for i in range(3))
    return with_points(
        frame,
        {
            JointName.THUMB_PROXIMAL: new_proximal,
            JointName.THUMB_DISTAL: distal,
            JointName.THUMB_TIP: tip,
        },
    )


def transform_frame(
    frame: HandFrame,
    transform: Callable[[tuple[float, float, float]], tuple[float, float, float]],
) -> HandFrame:
    points = tuple(transform(point) for point in frame.landmarks.points)
    return replace(frame, landmarks=HandLandmarks(points=points))


def landmarks_line(frame: HandFrame) -> str:
    values = (str(value) for point in frame.landmarks.points for value in point)
    return "Right landmarks:, " + ", ".join(values)


def wrist_line() -> str:
    return "Right wrist:, 0, 0, 0, 0, 0, 0, 1"
