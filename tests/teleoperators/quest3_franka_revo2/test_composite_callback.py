import threading
from dataclasses import replace

import pytest
from hand_tracking_sdk import HandLandmarks, HandSide, WristPose

from tests.teleoperators.quest3_franka_revo2.conftest import make_composite
from tests.teleoperators.quest3_revo2.conftest import make_open_frame


def _module():
    from lerobot.teleoperators.quest3_franka_revo2 import (
        quest3_franka_revo2 as module,
    )

    return module


def _set_active(teleop) -> None:
    with teleop._condition:
        teleop._mode = _module()._Mode.ACTIVE


def test_callback_commits_independent_right_component_deltas():
    teleop, stream, _, _ = make_composite()
    _set_active(teleop)

    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=10,
            landmarks_recv_ts_ns=20,
        )
    )
    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=11,
            landmarks_recv_ts_ns=20,
        )
    )
    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=11,
            landmarks_recv_ts_ns=21,
        )
    )
    assert teleop._last_seen_right_wrist_ts_ns == 11
    assert teleop._last_seen_right_landmarks_ts_ns == 21
    assert teleop._sensor_version == 3
    deltas = tuple(teleop._pending_right_deltas)
    assert [(delta.new_wrist, delta.new_landmarks) for delta in deltas] == [
        (True, True),
        (True, False),
        (False, True),
    ]
    assert [(delta.wrist_ts_ns, delta.landmarks_ts_ns) for delta in deltas] == [
        (10, 20),
        (11, 20),
        (11, 21),
    ]


def test_callback_rejects_invalid_side_and_latches_the_identical_error():
    teleop, stream, _, _ = make_composite()
    invalid = replace(make_open_frame(), side=HandSide.HEAD)

    with pytest.raises(ValueError, match="only RIGHT") as raised:
        stream.on_frame(invalid)

    assert teleop._callback_terminal_error is raised.value
    assert teleop._sensor_version == 0


def test_callback_validates_both_new_right_components_before_atomic_commit():
    teleop, stream, _, _ = make_composite()
    _set_active(teleop)
    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=10,
            landmarks_recv_ts_ns=10,
        )
    )
    with teleop._condition:
        teleop._pending_right_deltas.clear()
        before = (
            teleop._sensor_version,
            teleop._last_seen_right_wrist_ts_ns,
            teleop._last_seen_right_landmarks_ts_ns,
            teleop._latest_right_wrist_frame,
            teleop._latest_right_landmarks_frame,
        )

    malformed = replace(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist=WristPose(3.02, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=11,
            landmarks_recv_ts_ns=11,
        ),
        landmarks=HandLandmarks(points=((0.0, 0.0, 0.0),) * 21),
    )
    with pytest.raises(ValueError) as raised:
        stream.on_frame(malformed)

    assert teleop._callback_terminal_error is raised.value
    assert teleop._sensor_version == before[0]
    assert teleop._last_seen_right_wrist_ts_ns == before[1]
    assert teleop._last_seen_right_landmarks_ts_ns == before[2]
    assert teleop._latest_right_wrist_frame is before[3]
    assert teleop._latest_right_landmarks_frame is before[4]
    assert tuple(teleop._pending_right_deltas) == ()


@pytest.mark.parametrize("component", ("wrist", "landmarks"))
def test_callback_timestamp_regression_is_terminal_without_partial_commit(component):
    teleop, stream, _, _ = make_composite()
    _set_active(teleop)
    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=10,
            landmarks_recv_ts_ns=10,
        )
    )
    regressed = make_open_frame(
        side=HandSide.RIGHT,
        wrist_recv_ts_ns=9 if component == "wrist" else 11,
        landmarks_recv_ts_ns=9 if component == "landmarks" else 11,
    )
    version = teleop._sensor_version

    with pytest.raises(RuntimeError, match="regression") as raised:
        stream.on_frame(regressed)

    assert teleop._callback_terminal_error is raised.value
    assert teleop._sensor_version == version


def test_unready_calibration_uses_only_strictly_new_right_landmarks():
    teleop, stream, _, _ = make_composite()
    first_ts = 1_000_000_000

    for index in range(19):
        timestamp = first_ts + index * 30_000_000
        frame = make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=1,
            landmarks_recv_ts_ns=timestamp,
        )
        stream.on_frame(frame)
        stream.on_frame(frame)

    assert teleop._calibration_zero is None
    assert teleop._sensor_version == 19

    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=1,
            landmarks_recv_ts_ns=first_ts + 19 * 30_000_000,
        )
    )

    assert teleop._calibration_zero is not None
    assert len(teleop._calibration_zero) == 6
    assert teleop._sensor_version == 20
    assert tuple(teleop._pending_right_deltas) == ()


def test_callback_thread_does_not_cross_into_control_work(monkeypatch):
    teleop, stream, ik, _ = make_composite()
    _set_active(teleop)
    forbidden_calls = []

    def forbidden(*args, **kwargs):
        forbidden_calls.append((args, kwargs))
        raise AssertionError("callback crossed into caller-thread control work")

    teleop._wrist_mapper.update = forbidden
    teleop._hand_ema.update = forbidden
    ik.solve = forbidden
    monkeypatch.setattr(_module(), "retarget", forbidden)
    callback_error = []

    def run_callback() -> None:
        try:
            stream.on_frame(
                make_open_frame(
                    side=HandSide.RIGHT,
                    wrist_recv_ts_ns=100,
                    landmarks_recv_ts_ns=100,
                )
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            callback_error.append(exc)

    worker = threading.Thread(target=run_callback)
    worker.start()
    worker.join()

    assert callback_error == []
    assert forbidden_calls == []


def test_paused_callback_stores_candidates_without_calibration_or_action_queue(monkeypatch):
    teleop, stream, _, _ = make_composite()
    original_zero = (0.0,) * 6
    calibration_calls = []
    with teleop._condition:
        teleop._mode = _module()._Mode.PAUSED_RECONNECT
        teleop._calibration_zero = original_zero
    monkeypatch.setattr(
        teleop._calibrator,
        "update",
        lambda *args, **kwargs: calibration_calls.append((args, kwargs)),
    )
    frame = make_open_frame(
        wrist_recv_ts_ns=1_990_000_000,
        landmarks_recv_ts_ns=1_990_000_000,
    )

    stream.on_frame(frame)

    assert calibration_calls == []
    assert teleop._calibration_zero is original_zero
    assert teleop._latest_right_wrist_frame is not frame
    assert teleop._latest_right_landmarks_frame is not frame
    assert teleop._last_seen_right_wrist_ts_ns == 1_990_000_000
    assert teleop._last_seen_right_landmarks_ts_ns == 1_990_000_000
    assert tuple(teleop._pending_right_deltas) == ()
