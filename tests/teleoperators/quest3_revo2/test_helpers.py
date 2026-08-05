import math

import pytest
from hand_tracking_sdk import HandSide, LandmarksPacket, WristPacket, parse_line

from .conftest import landmarks_line, make_open_frame, wrist_line


def test_frame_and_wire_helpers_preserve_side_pose_component_times_and_source_metadata() -> None:
    from .conftest import make_metric_wrist_pose

    wrist = make_metric_wrist_pose(
        position_m=(0.12, -0.08, 0.34),
        quaternion_xyzw=(0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
    )
    frame = make_open_frame(
        side=HandSide.LEFT,
        wrist=wrist,
        wrist_recv_ts_ns=11,
        landmarks_recv_ts_ns=23,
        sequence_id=7,
        source_frame_seq=41,
        source_ts_ns=9001,
    )

    assert frame.recv_ts_ns == 23
    assert frame.wrist_recv_ts_ns == 11
    assert frame.landmarks_recv_ts_ns == 23
    assert frame.sequence_id == 7
    assert max(abs(wrist.x), abs(wrist.y), abs(wrist.z)) < 1.0
    assert math.sqrt(wrist.qx**2 + wrist.qy**2 + wrist.qz**2 + wrist.qw**2) == pytest.approx(1.0)

    wrist_packet = parse_line(wrist_line(frame))
    landmark_packet = parse_line(landmarks_line(frame))

    assert isinstance(wrist_packet, WristPacket)
    assert isinstance(landmark_packet, LandmarksPacket)
    assert wrist_packet.side is HandSide.LEFT
    assert landmark_packet.side is HandSide.LEFT
    assert wrist_packet.data == wrist
    assert landmark_packet.data == frame.landmarks
    assert wrist_packet.debug is not None
    assert landmark_packet.debug is not None
    assert wrist_packet.debug.source_frame_seq == 41
    assert landmark_packet.debug.source_frame_seq == 41
    assert wrist_packet.debug.source_ts_ns == 9001
    assert landmark_packet.debug.source_ts_ns == 9001
