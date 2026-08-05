import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from hand_tracking_sdk import HandSide, TransportDisconnectedError, WristPose

from lerobot.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from lerobot.robots.franka_fer.franka_fer import FR3_UPPER_LIMITS
from lerobot.robots.revo2_urdf.model import PUBLIC_ACTION_FIELDS
from lerobot.teleoperators.teleoperator import (
    RobotAwareTeleoperator,
    TeleoperationExitRequested,
    Teleoperator,
)
from tests.teleoperators.quest3_franka_revo2.conftest import (
    ACTION_FIELDS,
    MEASURED_ARM,
    MEASURED_HAND,
    FakeClock,
    FakePauseKeySource,
    expected_action,
    feed_ready_frames,
    make_arm_observation,
    make_composite,
    make_hand_observation,
    make_robot,
    offset_wrist_pose,
)
from tests.teleoperators.quest3_revo2.conftest import make_open_frame


def _module():
    from lerobot.teleoperators.quest3_franka_revo2 import (
        quest3_franka_revo2 as module,
    )

    return module


def _wait_until(check, timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true before timeout")
        time.sleep(0.002)


def _bind_ready(
    *,
    clock: FakeClock | None = None,
    arm_observations=None,
    hand_observations=None,
    ik=None,
    pause_key_source=None,
    reference_wrist=None,
):
    teleop, stream, resolved_ik, resolved_clock = make_composite(
        clock=clock,
        ik=ik,
        pause_key_source=pause_key_source,
    )
    robot = make_robot(
        arm_observations=arm_observations,
        hand_observations=hand_observations,
    )
    teleop.bind_robot(robot)
    stream.start_hook = lambda: feed_ready_frames(stream, wrist=reference_wrist)
    return teleop, stream, resolved_ik, resolved_clock, robot


def _connect_ready(**kwargs):
    result = _bind_ready(**kwargs)
    result[0].connect()
    result[1].start_hook = None
    return result


def test_composite_has_exact_public_interface_and_schema():
    teleop, _, _, _ = make_composite()

    assert isinstance(teleop, Teleoperator)
    assert isinstance(teleop, RobotAwareTeleoperator)
    assert teleop.name == "quest3_franka_revo2"
    assert tuple(teleop.action_features) == ACTION_FIELDS
    assert tuple(teleop.action_features.values()) == (float,) * 13
    assert teleop.feedback_features == {}
    assert teleop.is_connected is False
    assert teleop.is_calibrated is False


def test_unconnected_calibration_and_feedback_fail_while_configure_is_side_effect_free():
    teleop, stream, _, _ = make_composite()
    robot = make_robot()

    with pytest.raises(DeviceNotConnectedError):
        teleop.calibrate()
    with pytest.raises(DeviceNotConnectedError):
        teleop.send_feedback({})
    teleop.configure()

    assert stream.start_calls == 0
    assert robot.arm.connect_calls == 0
    assert robot.arm.home_calls == 0
    assert robot.arm.configure_calls == 0
    assert robot.hand.connect_calls == 0
    assert robot.hand.configure_calls == 0


def test_binding_requires_exact_connected_composite_schema_and_has_no_robot_side_effects():
    teleop, stream, _, _ = make_composite()
    robot = make_robot()

    teleop.bind_robot(robot)

    assert teleop._robot is robot
    assert teleop._arm is robot.arm
    assert teleop._hand is robot.hand
    assert stream.start_calls == 0
    assert robot.arm.connect_calls == 0
    assert robot.arm.home_calls == 0
    assert robot.arm.configure_calls == 0
    assert robot.arm.observation_calls == 0
    assert robot.hand.connect_calls == 0
    assert robot.hand.configure_calls == 0
    assert robot.hand.observation_calls == 0
    with pytest.raises(DeviceAlreadyConnectedError):
        teleop.bind_robot(robot)


@pytest.mark.parametrize("invalid", ("type", "arm-disconnected", "hand-disconnected", "schema"))
def test_binding_rejects_invalid_robot_without_retaining_it(invalid):
    teleop, _, _, _ = make_composite()
    robot = make_robot()
    candidate = robot
    if invalid == "type":
        candidate = object()
    elif invalid == "arm-disconnected":
        robot.arm.is_connected = False
    elif invalid == "hand-disconnected":
        robot.hand.is_connected = False
    else:
        robot.__dict__["action_features"] = {"wrong.pos": float}

    with pytest.raises((TypeError, ValueError, DeviceNotConnectedError)):
        teleop.bind_robot(candidate)

    assert teleop._robot is None
    assert teleop._arm is None
    assert teleop._hand is None


def test_disconnect_before_stream_start_clears_binding_without_stream_cleanup_and_allows_rebind():
    teleop, stream, _, _ = make_composite()
    first = make_robot()
    second = make_robot()
    teleop.bind_robot(first)

    teleop.disconnect()

    assert teleop._robot is None
    assert teleop._arm is None
    assert teleop._hand is None
    assert stream.stop_calls == []
    assert stream.clear_calls == []
    teleop.bind_robot(second)
    assert teleop._robot is second
    assert teleop._arm is second.arm
    assert teleop._hand is second.hand
    for robot in (first, second):
        assert robot.arm.connect_calls == 0
        assert robot.arm.home_calls == 0
        assert robot.arm.configure_calls == 0
        assert robot.arm.disconnect_calls == 0
        assert robot.hand.connect_calls == 0
        assert robot.hand.configure_calls == 0
        assert robot.hand.disconnect_calls == 0


def test_connect_commits_measured_reference_and_first_action_exactly_once():
    teleop, stream, ik, _, robot = _connect_ready()
    measured = expected_action()

    assert teleop.is_connected is True
    assert teleop.is_calibrated is True
    assert teleop._mode is _module()._Mode.ACTIVE
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_970_000_000
    np.testing.assert_allclose(teleop._last_applied_wrist.position, (3.0, -2.0, 7.0))
    assert robot.arm.observation_calls == 1
    assert robot.hand.observation_calls == 1
    assert len(ik.measured_calls) == 1
    assert ik.solve_calls == []

    first = teleop.get_action()
    first["arm_joint_0.pos"] = 999.0
    second = teleop.get_action()

    assert first != measured
    assert second == measured
    assert second is not teleop._active_action
    assert teleop._first_measured_action_pending is False
    teleop.calibrate()
    teleop.send_feedback({})
    with pytest.raises(ValueError, match="empty"):
        teleop.send_feedback({"unexpected": 1.0})
    assert stream.start_calls == 1


@pytest.mark.parametrize(
    ("translation_m", "rotation_deg", "should_resume"),
    (
        (0.050000, 15.000, True),
        (0.050001, 15.000, False),
        (0.050000, 15.001, False),
        (0.0500000000005, 0.0, False),
    ),
)
def test_reconnect_wrist_proximity_boundaries_are_inclusive_without_recalibration(
    monkeypatch,
    translation_m,
    rotation_deg,
    should_resume,
):
    pause_key_source = FakePauseKeySource()
    original_wrist = WristPose(3.0, -2.0, 7.0, 0.0, 0.0, 0.0, 1.0)
    resumed_arm = tuple(np.asarray(MEASURED_ARM) + 0.01)
    resumed_hand = tuple(np.asarray(MEASURED_HAND) + 0.05)
    teleop, stream, _, _, robot = _connect_ready(
        pause_key_source=pause_key_source,
        reference_wrist=original_wrist,
        arm_observations=[make_arm_observation(), make_arm_observation(q=resumed_arm)],
        hand_observations=[make_hand_observation(), make_hand_observation(resumed_hand)],
    )
    assert teleop.get_action() == expected_action()
    original_zero = teleop._calibration_zero
    calibration_calls = []
    monkeypatch.setattr(
        teleop._calibrator,
        "update",
        lambda *args, **kwargs: calibration_calls.append((args, kwargs)),
    )
    action_outcome: list[dict[str, float]] = []
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            action_outcome.append(teleop.get_action())
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    with stream.condition:
        stream.background_error = TransportDisconnectedError("Quest peer disconnected")
        stream.condition.notify_all()
    worker = threading.Thread(target=run_get_action)
    worker.start()
    _wait_until(lambda: stream.start_calls == 2)
    reconnect_frame = make_open_frame(
        wrist=offset_wrist_pose(
            original_wrist,
            translation_m=translation_m,
            rotation_rad=math.radians(rotation_deg),
        ),
        wrist_recv_ts_ns=1_990_000_000,
        landmarks_recv_ts_ns=1_990_000_000,
    )
    stream.on_frame(reconnect_frame)

    if should_resume:
        worker.join(1.0)
        assert worker.is_alive() is False
        assert error_outcome == []
        assert action_outcome == [expected_action(arm=resumed_arm, hand=resumed_hand)]
        assert robot.arm.observation_calls == 2
        assert robot.hand.observation_calls == 2
        assert teleop._mode is _module()._Mode.ACTIVE
        assert teleop._first_measured_action_pending is False
        assert teleop._active_action == action_outcome[0]
        assert teleop._last_applied_right_wrist_ts_ns == 1_990_000_000
        assert teleop._last_applied_right_landmarks_ts_ns == 1_990_000_000
        assert tuple(teleop._pending_right_deltas) == ()
    else:
        time.sleep(0.05)
        assert worker.is_alive() is True
        assert action_outcome == []
        assert error_outcome == []
        assert teleop._mode is _module()._Mode.PAUSED_RECONNECT
        assert teleop._control_terminal_error is None
        assert robot.arm.observation_calls == 1
        assert robot.hand.observation_calls == 1
        with stream.condition:
            pause_key_source.keys.append(b"q")
            stream.condition.notify_all()
        worker.join(1.0)
        assert worker.is_alive() is False
        assert len(error_outcome) == 1
        assert isinstance(error_outcome[0], TeleoperationExitRequested)

    assert calibration_calls == []
    assert teleop._calibration_zero is original_zero


@pytest.mark.parametrize("failure_kind", ("observation", "profile", "measured-fk"))
def test_reconnect_operation_failure_is_latched_and_re_raised_identically(failure_kind):
    invalid_reconnect_observation = make_arm_observation()
    if failure_kind == "profile":
        invalid_reconnect_observation["F_T_EE.r2c3"] += 0.01
    teleop, stream, ik, _, robot = _connect_ready(
        arm_observations=[make_arm_observation(), invalid_reconnect_observation],
    )
    teleop.get_action()
    operation_failure = RuntimeError(f"reconnect {failure_kind} failed")
    if failure_kind == "observation":
        robot.arm.observation_error = operation_failure
    elif failure_kind == "measured-fk":
        ik.measured_error = operation_failure
    stream.start_hook = lambda: stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )
    stream.background_error = TransportDisconnectedError("Quest peer disconnected")

    with pytest.raises((TypeError, ValueError, RuntimeError)) as first:
        teleop.get_action()
    with pytest.raises((TypeError, ValueError, RuntimeError)) as later:
        teleop.get_action()

    if failure_kind != "profile":
        assert first.value is operation_failure
    assert later.value is first.value
    assert teleop._control_terminal_error is first.value
    assert teleop._mode is _module()._Mode.PAUSED_RECONNECT
    assert teleop.is_connected is True


@pytest.mark.parametrize("terminal", (KeyboardInterrupt("operator abort"), SystemExit(23)))
def test_reconnect_base_exception_is_never_latched_or_reclassified(terminal):
    teleop, stream, _, _, robot = _connect_ready()
    teleop.get_action()
    robot.arm.observation_error = terminal
    stream.start_hook = lambda: stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )
    stream.background_error = TransportDisconnectedError("Quest peer disconnected")

    with pytest.raises(type(terminal)) as raised:
        teleop.get_action()

    assert raised.value is terminal
    assert teleop._control_terminal_error is None
    assert teleop._mode is _module()._Mode.PAUSED_RECONNECT
    assert teleop.is_connected is True


def test_reconnect_stream_terminal_has_priority_over_local_rebind_failure():
    teleop, stream, _, _, robot = _connect_ready()
    teleop.get_action()
    operation_failure = RuntimeError("reconnect observation failed")
    stream_terminal = ConnectionError("Quest decoder failed")

    def fail_reconnect_observation(call: int) -> None:
        if call == 2:
            stream.background_error = stream_terminal
            raise operation_failure

    robot.arm.observation_hook = fail_reconnect_observation
    stream.start_hook = lambda: stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )
    stream.background_error = TransportDisconnectedError("Quest peer disconnected")

    with pytest.raises(RuntimeError) as raised:
        teleop.get_action()

    assert raised.value is not operation_failure
    assert raised.value.__cause__ is stream_terminal
    assert teleop._control_terminal_error is None


def test_reconnect_transport_during_local_failure_replaces_stream_and_stays_paused():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, robot = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()
    initial_disconnect = TransportDisconnectedError("initial peer disconnected")
    repeated_disconnect = TransportDisconnectedError("replacement peer disconnected")
    operation_failure = RuntimeError("reconnect observation failed")

    def fail_reconnect_observation(call: int) -> None:
        if call == 2:
            stream.background_error = repeated_disconnect
            raise operation_failure

    def feed_only_generation_two() -> None:
        if stream.generation == 2:
            stream.on_frame(
                make_open_frame(
                    wrist_recv_ts_ns=1_990_000_000,
                    landmarks_recv_ts_ns=1_990_000_000,
                )
            )

    robot.arm.observation_hook = fail_reconnect_observation
    stream.start_hook = feed_only_generation_two
    action_outcome: list[dict[str, float]] = []
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            action_outcome.append(teleop.get_action())
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    stream.background_error = initial_disconnect
    worker = threading.Thread(target=run_get_action)
    worker.start()
    _wait_until(lambda: stream.start_calls == 3 or bool(error_outcome))

    assert error_outcome == []
    assert action_outcome == []
    assert worker.is_alive() is True
    assert stream.start_calls == 3
    assert stream.stop_calls == [1, 2]
    assert stream.clear_calls == [1, 2]
    assert stream.generation == 3
    assert teleop._stream_generation == 3
    assert teleop._mode is _module()._Mode.PAUSED_RECONNECT
    assert teleop._control_terminal_error is None

    with stream.condition:
        pause_key_source.keys.append(b"q")
        stream.condition.notify_all()
    worker.join(1.0)

    assert worker.is_alive() is False
    assert action_outcome == []
    assert len(error_outcome) == 1
    assert isinstance(error_outcome[0], TeleoperationExitRequested)
    assert not isinstance(error_outcome[0], _module()._PauseRequestedError)
    assert error_outcome[0].__cause__ is initial_disconnect
    assert teleop._control_terminal_error is None
    assert pause_key_source.close_calls == 1


def test_resumed_motion_is_relative_to_measured_rebind_and_ema_seed(monkeypatch):
    pause_key_source = FakePauseKeySource()
    resumed_arm = tuple(np.asarray(MEASURED_ARM) + 0.01)
    resumed_hand = tuple(np.asarray(MEASURED_HAND) + 0.05)
    measured_transform = np.eye(4)
    measured_transform[:3, 3] = (0.55, 0.02, 0.62)
    resumed_o_t_h = make_arm_observation(q=resumed_arm, o_t_ee=measured_transform)
    teleop, stream, ik, _, robot = _connect_ready(
        pause_key_source=pause_key_source,
        arm_observations=[
            make_arm_observation(),
            resumed_o_t_h,
            resumed_o_t_h,
        ],
        hand_observations=[make_hand_observation(), make_hand_observation(resumed_hand)],
    )
    teleop.get_action()
    original_zero = teleop._calibration_zero
    mapper_lock_probe_failures = []
    original_mapper = _module().QuestRelativePoseMapper

    class ProbingMapper(original_mapper):
        def set_reference(self, wrist, o_t_h0):
            acquired = threading.Event()

            def probe() -> None:
                with teleop._condition:
                    acquired.set()

            probe_thread = threading.Thread(target=probe)
            probe_thread.start()
            if not acquired.wait(0.5):
                mapper_lock_probe_failures.append("condition held across mapper rebind")
            probe_thread.join(0.5)
            return super().set_reference(wrist, o_t_h0)

    monkeypatch.setattr(_module(), "QuestRelativePoseMapper", ProbingMapper)
    accepted_wrist = offset_wrist_pose(
        make_open_frame().wrist,
        translation_m=0.01,
        rotation_rad=0.0,
    )
    action_outcome: list[dict[str, float]] = []

    with stream.condition:
        stream.background_error = TransportDisconnectedError("Quest peer disconnected")
        stream.condition.notify_all()
    worker = threading.Thread(target=lambda: action_outcome.append(teleop.get_action()))
    worker.start()
    _wait_until(lambda: stream.start_calls == 2)
    stream.on_frame(
        make_open_frame(
            wrist=accepted_wrist,
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )
    worker.join(1.0)

    assert worker.is_alive() is False
    assert action_outcome == [expected_action(arm=resumed_arm, hand=resumed_hand)]
    assert robot.arm.observation_calls == 2
    assert robot.hand.observation_calls == 2
    assert mapper_lock_probe_failures == []

    retargeted = {field: 0.2 + 0.01 * index for index, field in enumerate(PUBLIC_ACTION_FIELDS)}
    retarget_calls = []

    def fixed_retarget(frame, zero, **kwargs):
        retarget_calls.append((frame, zero, kwargs))
        return retargeted.copy()

    monkeypatch.setattr(_module(), "retarget", fixed_retarget)
    moved_wrist = offset_wrist_pose(
        accepted_wrist,
        translation_m=0.01,
        rotation_rad=0.0,
    )
    stream.on_frame(
        make_open_frame(
            wrist=moved_wrist,
            wrist_recv_ts_ns=2_000_000_000,
            landmarks_recv_ts_ns=2_000_000_000,
        )
    )

    action = teleop.get_action()

    relative = np.eye(4)
    relative[0, 3] = -0.003
    np.testing.assert_allclose(ik.solve_calls[-1][0], measured_transform @ relative)
    pre_pause_transform = np.eye(4)
    pre_pause_transform[:3, 3] = (0.4, -0.1, 0.5)
    assert not np.allclose(ik.solve_calls[-1][0], pre_pause_transform @ relative)
    expected_hand = {
        field: 0.3 * retargeted[field] + 0.7 * resumed_hand[index]
        for index, field in enumerate(PUBLIC_ACTION_FIELDS)
    }
    assert tuple(action[field] for field in ACTION_FIELDS[:7]) == tuple(ik.solution)
    assert tuple(action[field] for field in ACTION_FIELDS[7:]) == pytest.approx(
        tuple(expected_hand[field] for field in PUBLIC_ACTION_FIELDS)
    )
    assert len(retarget_calls) == 1
    assert retarget_calls[0][1] is original_zero
    assert teleop._calibration_zero is original_zero
    np.testing.assert_allclose(teleop._last_applied_wrist.position, (3.02, -2.0, 7.0))
    assert robot.arm.observation_calls == 3
    assert robot.hand.observation_calls == 2


def test_reconnect_revalidates_latest_candidate_after_unlocked_measurement():
    clock = FakeClock(2_100_000_000)
    pause_key_source = FakePauseKeySource()
    rejected_arm = tuple(np.asarray(MEASURED_ARM) + 0.005)
    rejected_hand = tuple(np.asarray(MEASURED_HAND) + 0.02)
    accepted_arm = tuple(np.asarray(MEASURED_ARM) + 0.01)
    accepted_hand = tuple(np.asarray(MEASURED_HAND) + 0.05)
    teleop, stream, _, _, robot = _connect_ready(
        clock=clock,
        pause_key_source=pause_key_source,
        arm_observations=[
            make_arm_observation(),
            make_arm_observation(q=rejected_arm),
            make_arm_observation(q=accepted_arm),
        ],
        hand_observations=[
            make_hand_observation(),
            make_hand_observation(rejected_hand),
            make_hand_observation(accepted_hand),
        ],
    )
    teleop.get_action()
    original_wrist = make_open_frame().wrist
    observation_entered = threading.Event()
    release_observation = threading.Event()

    def block_reconnect_observation(call: int) -> None:
        if call == 2:
            observation_entered.set()
            assert release_observation.wait(1.0)

    robot.arm.observation_hook = block_reconnect_observation
    action_outcome: list[dict[str, float]] = []
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            action_outcome.append(teleop.get_action())
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    with stream.condition:
        stream.background_error = TransportDisconnectedError("Quest peer disconnected")
        stream.condition.notify_all()
    worker = threading.Thread(target=run_get_action)
    worker.start()
    _wait_until(lambda: stream.start_calls == 2)
    stream.on_frame(
        make_open_frame(
            wrist=offset_wrist_pose(original_wrist, translation_m=0.01, rotation_rad=0.0),
            wrist_recv_ts_ns=2_000_000_000,
            landmarks_recv_ts_ns=2_000_000_000,
        )
    )
    assert observation_entered.wait(1.0)
    stream.on_frame(
        make_open_frame(
            wrist=offset_wrist_pose(
                original_wrist,
                translation_m=0.050001,
                rotation_rad=0.0,
            ),
            wrist_recv_ts_ns=2_010_000_000,
            landmarks_recv_ts_ns=2_010_000_000,
        )
    )
    release_observation.set()
    _wait_until(lambda: robot.hand.observation_calls == 2)
    time.sleep(0.05)

    assert worker.is_alive() is True
    assert action_outcome == []
    assert error_outcome == []
    stream.on_frame(
        make_open_frame(
            wrist=offset_wrist_pose(original_wrist, translation_m=0.02, rotation_rad=0.0),
            wrist_recv_ts_ns=2_020_000_000,
            landmarks_recv_ts_ns=2_020_000_000,
        )
    )
    worker.join(1.0)

    assert worker.is_alive() is False
    assert error_outcome == []
    assert action_outcome == [expected_action(arm=accepted_arm, hand=accepted_hand)]
    assert robot.arm.observation_calls == 3
    assert robot.hand.observation_calls == 3


def test_active_transport_disconnect_blocks_in_paused_listener_until_lowercase_q_exits():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, robot = _connect_ready(pause_key_source=pause_key_source)
    assert teleop.get_action() == expected_action()
    preserved = {
        "robot": teleop._robot,
        "arm": teleop._arm,
        "hand": teleop._hand,
        "calibration_zero": teleop._calibration_zero,
        "last_applied_wrist": teleop._last_applied_right_wrist_ts_ns,
        "last_applied_landmarks": teleop._last_applied_right_landmarks_ts_ns,
        "mapper": teleop._wrist_mapper,
        "ema": teleop._hand_ema,
        "arm_target": teleop._active_arm_target,
        "hand_target": teleop._active_hand_target,
        "action": teleop._active_action,
    }
    disconnect = TransportDisconnectedError("Quest peer disconnected")
    action_outcome: list[dict[str, float]] = []
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            action_outcome.append(teleop.get_action())
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    with stream.condition:
        stream.background_error = disconnect
        stream.condition.notify_all()
    worker = threading.Thread(target=run_get_action)
    worker.start()
    _wait_until(lambda: stream.start_calls == 2)

    assert teleop._mode.name == "PAUSED_RECONNECT"
    assert teleop.is_connected is True
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert action_outcome == []
    assert error_outcome == []
    assert pause_key_source.open_calls == 1
    assert teleop._robot is preserved["robot"] is robot
    assert teleop._arm is preserved["arm"] is robot.arm
    assert teleop._hand is preserved["hand"] is robot.hand
    assert teleop._calibration_zero is preserved["calibration_zero"]
    assert teleop._last_applied_right_wrist_ts_ns == preserved["last_applied_wrist"]
    assert teleop._last_applied_right_landmarks_ts_ns == preserved["last_applied_landmarks"]
    assert teleop._wrist_mapper is preserved["mapper"]
    assert teleop._hand_ema is preserved["ema"]
    assert teleop._active_arm_target is preserved["arm_target"]
    assert teleop._active_hand_target is preserved["hand_target"]
    assert teleop._active_action is preserved["action"]

    with stream.condition:
        pause_key_source.keys.append(b"q")
        stream.condition.notify_all()
    worker.join(1.0)

    assert worker.is_alive() is False
    assert action_outcome == []
    assert len(error_outcome) == 1
    assert isinstance(error_outcome[0], TeleoperationExitRequested)
    assert error_outcome[0].__cause__ is disconnect
    assert pause_key_source.close_calls == 1


def test_disconnect_completed_before_paused_replacement_prevents_new_generation():
    pause_key_source = FakePauseKeySource()
    pause_opened = threading.Event()
    release_pause_open = threading.Event()
    original_open = pause_key_source.open

    def blocking_open() -> None:
        original_open()
        pause_opened.set()
        assert release_pause_open.wait(1.0)

    pause_key_source.open = blocking_open
    teleop, stream, _, _, _ = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()
    action_outcome: list[dict[str, float]] = []
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            action_outcome.append(teleop.get_action())
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    with stream.condition:
        stream.background_error = TransportDisconnectedError("Quest peer disconnected")
        stream.condition.notify_all()
    worker = threading.Thread(target=run_get_action)
    worker.start()
    assert pause_opened.wait(1.0)

    teleop.disconnect()
    release_pause_open.set()
    worker.join(1.0)

    assert worker.is_alive() is False
    assert action_outcome == []
    assert len(error_outcome) == 1
    assert isinstance(error_outcome[0], DeviceNotConnectedError)
    assert stream.start_calls == 1
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert stream.thread is None
    assert teleop.is_connected is False
    assert teleop._robot is None
    assert pause_key_source.close_calls == 1


def test_disconnect_waits_for_paused_start_publication_then_cleans_new_generation():
    pause_key_source = FakePauseKeySource()
    start_entered = threading.Event()
    release_start = threading.Event()
    disconnect_started = threading.Event()
    disconnect_finished = threading.Event()
    teleop, stream, _, _, _ = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()

    def blocking_start() -> None:
        start_entered.set()
        assert release_start.wait(1.0)

    stream.start_hook = blocking_start
    action_errors: list[BaseException] = []

    def run_get_action() -> None:
        try:
            teleop.get_action()
        except BaseException as exc:  # pragma: no cover - asserted below
            action_errors.append(exc)

    def run_disconnect() -> None:
        disconnect_started.set()
        teleop.disconnect()
        disconnect_finished.set()

    with stream.condition:
        stream.background_error = TransportDisconnectedError("Quest peer disconnected")
        stream.condition.notify_all()
    action_worker = threading.Thread(target=run_get_action, daemon=True)
    action_worker.start()
    assert start_entered.wait(1.0)
    disconnect_worker = threading.Thread(target=run_disconnect)
    disconnect_worker.start()
    assert disconnect_started.wait(1.0)
    assert disconnect_finished.wait(0.05) is False

    release_start.set()
    disconnect_worker.join(1.0)
    action_worker.join(1.0)

    assert disconnect_worker.is_alive() is False
    assert action_worker.is_alive() is False
    assert disconnect_finished.is_set()
    assert len(action_errors) == 1
    assert isinstance(action_errors[0], DeviceNotConnectedError)
    assert stream.start_calls == 2
    assert stream.stop_calls == [1, 2]
    assert stream.clear_calls == [1, 2]
    assert stream.thread is None
    assert teleop.is_connected is False
    assert teleop._robot is None
    assert pause_key_source.close_calls == 1


def test_paused_start_failure_after_generation_advance_cleans_actual_owner_and_binding():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, _ = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()
    failure = RuntimeError("replacement stream start failed")
    stream.start_hook = None
    stream.start_error_after_generation = failure
    stream.background_error = TransportDisconnectedError("Quest peer disconnected")

    with pytest.raises(RuntimeError) as raised:
        teleop.get_action()

    assert raised.value is failure
    assert stream.generation == 2
    assert stream.start_calls == 2
    assert stream.stop_calls == [1, 2]
    assert stream.clear_calls == [1, 2]
    assert stream.thread is None
    assert teleop.is_connected is False
    assert teleop._stream_generation is None
    assert teleop._robot is None
    assert teleop._arm is None
    assert teleop._hand is None
    assert teleop._mode.name == "UNREADY"
    assert teleop._calibration_zero is None
    assert teleop._active_arm_target is None
    assert teleop._active_hand_target is None
    assert teleop._active_action is None
    assert pause_key_source.open_calls == 1
    assert pause_key_source.close_calls == 1
    teleop.disconnect()
    assert stream.stop_calls == [1, 2]
    assert stream.clear_calls == [1, 2]


def test_paused_listener_replaces_each_repeated_transport_disconnect_and_stays_blocked():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, _ = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()
    first_disconnect = TransportDisconnectedError("first peer disconnected")
    second_disconnect = TransportDisconnectedError("second peer disconnected")
    error_outcome: list[BaseException] = []

    def run_get_action() -> None:
        try:
            teleop.get_action()
        except BaseException as exc:  # pragma: no cover - asserted below
            error_outcome.append(exc)

    with stream.condition:
        stream.background_error = first_disconnect
        stream.condition.notify_all()
    worker = threading.Thread(target=run_get_action)
    worker.start()
    _wait_until(lambda: stream.start_calls == 2)
    with stream.condition:
        stream.background_error = second_disconnect
        stream.condition.notify_all()
    _wait_until(lambda: stream.start_calls == 3)

    assert teleop._mode.name == "PAUSED_RECONNECT"
    assert stream.stop_calls == [1, 2]
    assert stream.clear_calls == [1, 2]
    assert error_outcome == []

    with stream.condition:
        pause_key_source.keys.append(b"q")
        stream.condition.notify_all()
    worker.join(1.0)

    assert worker.is_alive() is False
    assert len(error_outcome) == 1
    assert isinstance(error_outcome[0], TeleoperationExitRequested)
    assert pause_key_source.open_calls == 1
    assert pause_key_source.close_calls == 1


def test_active_non_disconnect_stream_failure_is_fatal_without_opening_pause_input():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, _ = _connect_ready(pause_key_source=pause_key_source)
    teleop.get_action()
    failure = RuntimeError("Quest decoder failed")
    stream.background_error = failure

    with pytest.raises(RuntimeError) as raised:
        teleop.get_action()

    assert raised.value.__cause__ is failure
    assert pause_key_source.open_calls == 0
    assert stream.stop_calls == []
    assert stream.clear_calls == []


def test_connects_from_latest_right_reference_without_left_or_sensor_quiescence():
    teleop, stream, _, clock, robot = _bind_ready()

    def feed_right_only() -> None:
        first_timestamp = 1_970_000_000 - 19 * 30_000_000
        for index in range(20):
            timestamp = first_timestamp + index * 30_000_000
            stream.on_frame(
                make_open_frame(
                    side=HandSide.RIGHT,
                    wrist_recv_ts_ns=timestamp,
                    landmarks_recv_ts_ns=timestamp,
                )
            )

    stream.start_hook = feed_right_only

    def advance_right_during_observation(call: int) -> None:
        if call == 1:
            stream.on_frame(
                make_open_frame(
                    side=HandSide.RIGHT,
                    wrist_recv_ts_ns=1_990_000_000,
                    landmarks_recv_ts_ns=1_990_000_000,
                )
            )

    robot.arm.observation_hook = advance_right_during_observation
    outcome: list[BaseException] = []

    def run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome.append(exc)

    thread = threading.Thread(target=run_connect)
    thread.start()
    thread.join(0.2)
    try:
        assert thread.is_alive() is False
        assert outcome == []
        assert teleop.is_connected is True
        assert teleop.get_action() == expected_action()
        assert teleop._last_applied_right_wrist_ts_ns == 1_990_000_000
        assert teleop._last_applied_right_landmarks_ts_ns == 1_990_000_000
        assert robot.arm.observation_calls == 1
        assert clock.now_ns == 2_000_000_000
    finally:
        if thread.is_alive() or teleop.is_connected:
            teleop.disconnect()
        thread.join(1.0)


def test_connect_rejects_calibrate_false_before_stream_start():
    teleop, stream, _, _, _ = _bind_ready()
    with pytest.raises(ValueError, match="calibrate=False"):
        teleop.connect(calibrate=False)
    assert stream.start_calls == 0


def test_initial_reference_uses_latest_right_frame_without_requiring_quiescence():
    first_q = tuple(np.asarray(MEASURED_ARM) + 0.01)
    second_q = tuple(np.asarray(MEASURED_ARM) + 0.02)
    first_hand = tuple(np.asarray(MEASURED_HAND) + 0.01)
    second_hand = tuple(np.asarray(MEASURED_HAND) + 0.02)
    teleop, stream, ik, _, robot = _bind_ready(
        arm_observations=[
            make_arm_observation(q=first_q),
            make_arm_observation(q=second_q),
        ],
        hand_observations=[
            make_hand_observation(first_hand),
            make_hand_observation(second_hand),
        ],
    )
    observation_entered = threading.Event()
    release_observation = threading.Event()

    def block_first_observation(call: int) -> None:
        if call == 1:
            observation_entered.set()
            assert release_observation.wait(1.0)

    robot.arm.observation_hook = block_first_observation
    outcome = []

    def run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome.append(exc)

    thread = threading.Thread(target=run_connect)
    thread.start()
    assert observation_entered.wait(1.0)
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )
    release_observation.set()
    thread.join(1.0)

    assert thread.is_alive() is False
    assert outcome == []
    assert robot.arm.observation_calls == 1
    assert robot.hand.observation_calls == 1
    assert len(ik.measured_calls) == 1
    assert teleop._last_applied_right_wrist_ts_ns == 1_990_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_990_000_000
    assert teleop.get_action() == expected_action(arm=first_q, hand=first_hand)


def test_connect_version_conflict_uses_original_deadline_and_cleans_same_generation():
    clock = FakeClock(2_000_000_000)
    teleop, stream, _, _, robot = _bind_ready(clock=clock)

    def conflict_and_expire(_call: int) -> None:
        stream.on_frame(
            make_open_frame(
                wrist_recv_ts_ns=1_990_000_000,
                landmarks_recv_ts_ns=1_990_000_000,
            )
        )
        clock.now_ns = 32_000_000_000

    robot.arm.observation_hook = conflict_and_expire

    with pytest.raises((TimeoutError, RuntimeError), match="deadline|timed out|timeout"):
        teleop.connect()

    assert stream.start_calls == 1
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert teleop.is_connected is False
    assert teleop._robot is None
    assert robot.arm.observation_calls == 1


def test_reference_operation_failure_is_not_retried_and_successful_cleanup_preserves_identity():
    teleop, stream, _, _, robot = _bind_ready()
    failure = RuntimeError("observation failed")
    robot.arm.observation_error = failure

    with pytest.raises(RuntimeError) as raised:
        teleop.connect()

    assert raised.value is failure
    assert robot.arm.observation_calls == 1
    assert robot.hand.observation_calls == 0
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert teleop._robot is None
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0


def test_connect_cleanup_failure_is_top_level_and_appends_original_failure_chain():
    teleop, stream, _, _, robot = _bind_ready()
    operation_root = ValueError("observation root")
    operation_failure = RuntimeError("observation failed")
    operation_failure.__cause__ = operation_root
    cleanup_root = LookupError("stop root")
    cleanup_failure = OSError("stop failed")
    cleanup_failure.__cause__ = cleanup_root
    robot.arm.observation_error = operation_failure
    stream.stop_error = cleanup_failure

    with pytest.raises(OSError) as raised:
        teleop.connect()

    assert raised.value is cleanup_failure
    assert cleanup_failure.__cause__ is cleanup_root
    assert cleanup_root.__cause__ is operation_failure
    assert operation_failure.__cause__ is operation_root
    assert teleop._robot is robot
    assert stream.thread is not None


@pytest.mark.parametrize("terminal_source", ("callback", "background"))
@pytest.mark.parametrize("competing_terminal", ("cancel", "generation"))
def test_connect_input_terminal_precedes_later_cancel_or_generation_change(
    terminal_source,
    competing_terminal,
):
    teleop, stream, _, _, robot = _bind_ready()
    observation_entered = threading.Event()
    release_observation = threading.Event()
    terminal = ConnectionError(f"{terminal_source} input failed")
    outcome: list[BaseException] = []

    def block_observation(_call: int) -> None:
        observation_entered.set()
        assert release_observation.wait(1.0)

    def run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome.append(exc)

    robot.arm.observation_hook = block_observation
    thread = threading.Thread(target=run_connect)
    thread.start()
    assert observation_entered.wait(1.0)
    with teleop._condition:
        if terminal_source == "callback":
            teleop._callback_terminal_error = terminal
        else:
            stream.background_error = terminal
        generation = stream.generation
    if competing_terminal == "cancel":
        stream.request_cancel(generation)
    else:
        with teleop._condition:
            stream.generation += 1
    release_observation.set()
    thread.join(1.0)

    assert thread.is_alive() is False
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert outcome[0].__cause__ is terminal


def test_connect_keyboard_interrupt_during_observation_cleans_owner_and_re_raises_identical():
    teleop, stream, _, _, robot = _bind_ready()
    interrupt = KeyboardInterrupt("operator abort")
    robot.arm.observation_error = interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        teleop.connect()

    assert raised.value is interrupt
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert stream.thread is None
    assert stream.receiver is None
    assert stream.client is None
    assert teleop.is_connected is False
    assert teleop._robot is None
    assert teleop._arm is None
    assert teleop._hand is None
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0


def test_connect_cleanup_keyboard_interrupt_is_top_level_with_original_chain_at_tail():
    teleop, stream, _, _, robot = _bind_ready()
    operation_root = ValueError("observation root")
    operation_failure = RuntimeError("observation failed")
    operation_failure.__cause__ = operation_root
    cleanup_root = LookupError("cleanup root")
    cleanup_interrupt = KeyboardInterrupt("cleanup interrupted")
    cleanup_interrupt.__cause__ = cleanup_root
    robot.arm.observation_error = operation_failure
    stream.stop_error = cleanup_interrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        teleop.connect()

    assert raised.value is cleanup_interrupt
    assert cleanup_interrupt.__cause__ is cleanup_root
    assert cleanup_root.__cause__ is operation_failure
    assert operation_failure.__cause__ is operation_root
    assert stream.stop_calls == [1]
    assert stream.clear_calls == []
    assert teleop._robot is robot
    assert stream.thread is not None
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0


def test_connect_deadline_clock_failure_runs_generation_safe_cleanup_before_re_raise():
    deadline_failure = RuntimeError("deadline clock failed")

    def fail_deadline_clock() -> int:
        raise deadline_failure

    teleop, stream, _, _ = make_composite(clock=fail_deadline_clock)
    first = make_robot()
    second = make_robot()
    teleop.bind_robot(first)

    with pytest.raises(RuntimeError) as raised:
        teleop.connect()

    assert raised.value is deadline_failure
    assert stream.start_calls == 0
    assert stream.stop_calls == [0]
    assert stream.clear_calls == [0]
    assert teleop._robot is None
    assert teleop._arm is None
    assert teleop._hand is None
    assert first.arm.observation_calls == 0
    assert first.hand.observation_calls == 0
    assert first.arm.disconnect_calls == 0
    assert first.hand.disconnect_calls == 0
    teleop.bind_robot(second)
    assert teleop._robot is second


@pytest.mark.parametrize(
    "invalid",
    ("missing-position", "bool-position", "joint-limit", "profile-chain", "measured-fk"),
)
def test_every_invalid_measured_reference_fails_closed_without_solve(invalid):
    arm_observation = make_arm_observation()
    ik = None
    if invalid == "missing-position":
        del arm_observation["joint_0.pos"]
    elif invalid == "bool-position":
        arm_observation["joint_0.pos"] = True
    elif invalid == "joint-limit":
        arm_observation["joint_0.pos"] = float(FR3_UPPER_LIMITS[0] + 1e-6)
    elif invalid == "profile-chain":
        arm_observation["NE_T_EE.r2c3"] += 0.01

    teleop, stream, resolved_ik, _, _ = _bind_ready(
        arm_observations=[arm_observation],
        ik=ik,
    )
    if invalid == "measured-fk":
        resolved_ik.measured_error = RuntimeError("measured FK mismatch")

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        teleop.connect()

    assert resolved_ik.solve_calls == []
    assert stream.stop_calls == [1]


class _RecordingMapper:
    def __init__(self) -> None:
        self.wrist_x: list[float] = []

    def update(self, wrist):
        self.wrist_x.append(float(wrist.x))
        target = np.eye(4, dtype=np.float64)
        target[0, 3] = float(wrist.x) / 100.0
        return SimpleNamespace(jump_detected=False, target=target)


def test_active_wrist_ik_reads_arm_without_reading_hand_status():
    teleop, stream, ik, _, robot = _connect_ready()
    assert teleop.get_action() == expected_action()
    robot.hand.observation_error = RuntimeError("ACTIVE must not read Revo 2 status")
    teleop._wrist_mapper = _RecordingMapper()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    action = teleop.get_action()

    assert tuple(action[field] for field in ACTION_FIELDS[:7]) == tuple(ik.solution)
    assert robot.arm.observation_calls == 2
    assert robot.hand.observation_calls == 1


def test_active_batch_processes_adjacent_wrist_order_and_solves_only_final_target():
    teleop, stream, ik, _, robot = _connect_ready()
    assert teleop.get_action() == expected_action()
    mapper = _RecordingMapper()
    teleop._wrist_mapper = mapper
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_980_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.02, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    action = teleop.get_action()

    assert mapper.wrist_x == [3.01, 3.02]
    assert len(ik.solve_calls) == 1
    expected_target = np.eye(4)
    expected_target[0, 3] = 0.0302
    np.testing.assert_array_equal(ik.solve_calls[0][0], expected_target)
    assert robot.arm.observation_calls == 2
    assert robot.hand.observation_calls == 1
    assert action == expected_action(arm=ik.solution)
    assert teleop._last_applied_right_wrist_ts_ns == 1_990_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_970_000_000
    assert tuple(teleop._pending_right_deltas) == ()


def test_hand_only_batch_updates_hand_without_robot_or_ik_calls():
    teleop, stream, ik, _, robot = _connect_ready()
    first = teleop.get_action()
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_970_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )

    action = teleop.get_action()

    assert robot.arm.observation_calls == 1
    assert robot.hand.observation_calls == 1
    assert ik.solve_calls == []
    assert tuple(action) == ACTION_FIELDS
    assert tuple(action[field] for field in ACTION_FIELDS[:7]) == tuple(
        first[field] for field in ACTION_FIELDS[:7]
    )
    assert tuple(action[field] for field in ACTION_FIELDS[7:]) != tuple(
        first[field] for field in ACTION_FIELDS[7:]
    )
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_990_000_000


def test_both_new_frame_commits_arm_and_hand_as_one_action():
    teleop, stream, ik, _, robot = _connect_ready()
    first = teleop.get_action()
    teleop._wrist_mapper = _RecordingMapper()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )

    action = teleop.get_action()

    assert robot.arm.observation_calls == 2
    assert robot.hand.observation_calls == 1
    assert len(ik.solve_calls) == 1
    assert tuple(action[field] for field in ACTION_FIELDS[:7]) == tuple(ik.solution)
    assert tuple(action[field] for field in ACTION_FIELDS[7:]) != tuple(
        first[field] for field in ACTION_FIELDS[7:]
    )
    assert teleop._active_action == action
    assert teleop._last_applied_right_wrist_ts_ns == 1_990_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_990_000_000


def test_active_operation_failure_never_half_commits_and_remains_latched():
    teleop, stream, ik, _, _ = _connect_ready()
    first = teleop.get_action()
    failure = RuntimeError("IK failed")
    ik.solve_error = failure
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )

    with pytest.raises(RuntimeError) as first_raise:
        teleop.get_action()

    assert first_raise.value is failure
    assert teleop._control_terminal_error is failure
    assert teleop._active_action == first
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_970_000_000
    later_transport = ConnectionError("later disconnect")
    stream.background_error = later_transport
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=2_000_000_000,
            landmarks_recv_ts_ns=2_000_000_000,
        )
    )
    with pytest.raises(RuntimeError) as repeated:
        teleop.get_action()
    assert repeated.value is failure


def test_later_queue_tail_does_not_invalidate_successful_fixed_prefix():
    clock = FakeClock(2_100_000_000)
    teleop, stream, ik, _, _ = _connect_ready(clock=clock)
    teleop.get_action()
    teleop._wrist_mapper = _RecordingMapper()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=2_000_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    def append_tail(call: int) -> None:
        if call == 1:
            stream.on_frame(
                make_open_frame(
                    wrist=WristPose(3.02, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
                    wrist_recv_ts_ns=2_050_000_000,
                    landmarks_recv_ts_ns=1_970_000_000,
                )
            )

    ik.solve_hook = append_tail

    first_commit = teleop.get_action()

    assert first_commit == expected_action(arm=ik.solution)
    assert teleop._last_applied_right_wrist_ts_ns == 2_000_000_000
    assert len(teleop._pending_right_deltas) == 1
    ik.solve_hook = None
    teleop.get_action()
    assert teleop._last_applied_right_wrist_ts_ns == 2_050_000_000
    assert len(ik.solve_calls) == 2


def test_post_blocking_clock_is_used_before_active_commit():
    clock = FakeClock(2_110_000_000)
    teleop, stream, ik, _, _ = _connect_ready(clock=clock)
    teleop.get_action()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.01, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=2_000_000_000,
            landmarks_recv_ts_ns=2_100_000_000,
        )
    )
    ik.solve_hook = lambda _call: setattr(clock, "now_ns", 2_250_000_000)

    with pytest.raises(RuntimeError, match="right wrist|stale") as raised:
        teleop.get_action()

    assert teleop._control_terminal_error is raised.value
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000


def test_terminal_input_during_local_failure_has_priority_over_operation_error():
    teleop, stream, ik, _, _ = _connect_ready()
    teleop.get_action()
    operation_failure = RuntimeError("IK failed")
    transport_failure = ConnectionError("peer disconnected")
    ik.solve_error = operation_failure
    ik.solve_hook = lambda _call: setattr(
        stream,
        "background_error",
        transport_failure,
    )
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    with pytest.raises(RuntimeError) as raised:
        teleop.get_action()

    assert raised.value is not operation_failure
    assert raised.value.__cause__ is transport_failure
    assert teleop._control_terminal_error is None


def test_fresh_right_frame_updates_control():
    clock = FakeClock(2_000_000_000)
    teleop, stream, ik, _, robot = _connect_ready(clock=clock)
    teleop.get_action()
    stream.on_frame(
        make_open_frame(
            side=HandSide.RIGHT,
            wrist_recv_ts_ns=2_220_000_000,
            landmarks_recv_ts_ns=2_220_000_000,
        )
    )
    clock.now_ns = 2_230_000_000

    action = teleop.get_action()

    assert teleop._mode is _module()._Mode.ACTIVE
    assert tuple(action[f"arm_joint_{index}.pos"] for index in range(7)) == pytest.approx(ik.solution)
    assert robot.arm.observation_calls == 2


def test_active_right_stale_boundary_is_terminal_without_left_input():
    clock = FakeClock(2_000_000_000)
    teleop, _, _, _, _ = _connect_ready(clock=clock)
    teleop.get_action()
    clock.now_ns = 2_220_000_000

    with pytest.raises(RuntimeError, match="right wrist|landmarks|stale") as first:
        teleop.get_action()
    with pytest.raises(RuntimeError) as second:
        teleop.get_action()

    assert first.value is second.value
    assert teleop.is_connected is True


def test_wrist_jump_is_terminal_without_pause_or_resume_state():
    clock = FakeClock(2_000_000_000)
    teleop, stream, ik, _, robot = _connect_ready(clock=clock)
    teleop.get_action()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.16, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    with pytest.raises(RuntimeError, match="wrist jump") as first:
        teleop.get_action()
    with pytest.raises(RuntimeError) as second:
        teleop.get_action()

    assert first.value is second.value
    assert ik.solve_calls == []
    assert robot.arm.observation_calls == 1


def test_disconnect_owns_only_stream_is_idempotent_and_clears_binding_after_stop():
    teleop, stream, _, _, robot = _connect_ready()
    robot.arm.is_connected = False
    robot.hand.is_connected = False

    teleop.disconnect()
    teleop.disconnect()

    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert teleop.is_connected is False
    assert teleop.is_calibrated is False
    assert teleop._robot is None
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0


def test_disconnect_stop_failure_preserves_actual_owner_and_connected_state():
    teleop, stream, _, _, robot = _connect_ready()
    failure = OSError("stop failed")
    stream.stop_error = failure

    with pytest.raises(OSError) as raised:
        teleop.disconnect()

    assert raised.value is failure
    assert teleop.is_connected is True
    assert teleop._robot is robot
    assert stream.thread is not None
    assert stream.clear_calls == []


def test_first_measured_action_cannot_be_overtaken_by_already_queued_motion():
    teleop, stream, ik, _, _ = _connect_ready()
    teleop._wrist_mapper = _RecordingMapper()
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    first = teleop.get_action()

    assert first == expected_action()
    assert len(teleop._pending_right_deltas) == 1
    assert ik.solve_calls == []
    second = teleop.get_action()
    assert second == expected_action(arm=ik.solution)
    assert len(teleop._pending_right_deltas) == 0


@pytest.mark.parametrize("component", ("right-wrist", "right-landmarks"))
def test_negative_component_age_is_terminal_and_re_raises_identical_error(component):
    clock = FakeClock(2_000_000_000)
    teleop, stream, _, _, _ = _connect_ready(clock=clock)
    teleop.get_action()
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=(2_100_000_000 if component == "right-wrist" else 1_970_000_000),
            landmarks_recv_ts_ns=(2_100_000_000 if component == "right-landmarks" else 1_970_000_000),
        )
    )

    with pytest.raises(RuntimeError) as first:
        teleop.get_action()
    with pytest.raises(RuntimeError) as second:
        teleop.get_action()

    assert first.value is second.value
    assert teleop._control_terminal_error is first.value


@pytest.mark.parametrize("failure_kind", ("observation", "profile", "measured-fk"))
def test_active_measured_state_failure_is_latched_without_solve_or_public_commit(
    failure_kind,
):
    invalid_second = make_arm_observation()
    if failure_kind == "profile":
        invalid_second["F_T_EE.r2c3"] += 0.01
    teleop, stream, ik, _, robot = _connect_ready(arm_observations=[make_arm_observation(), invalid_second])
    first = teleop.get_action()
    failure = RuntimeError(f"{failure_kind} failed")
    if failure_kind == "observation":
        robot.arm.observation_error = failure
    elif failure_kind == "measured-fk":
        ik.measured_error = failure
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    with pytest.raises((TypeError, ValueError, RuntimeError)) as raised:
        teleop.get_action()

    if failure_kind != "profile":
        assert raised.value is failure
    assert teleop._active_action == first
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000
    assert ik.solve_calls == []


def test_same_frame_retarget_failure_never_reads_robot_or_commits_arm(monkeypatch):
    teleop, stream, ik, _, robot = _connect_ready()
    first = teleop.get_action()
    failure = RuntimeError("retarget failed")
    monkeypatch.setattr(_module(), "retarget", lambda *args, **kwargs: (_ for _ in ()).throw(failure))
    stream.on_frame(
        make_open_frame(
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_990_000_000,
        )
    )

    with pytest.raises(RuntimeError) as raised:
        teleop.get_action()

    assert raised.value is failure
    assert robot.arm.observation_calls == 1
    assert ik.solve_calls == []
    assert teleop._active_action == first
    assert teleop._last_applied_right_wrist_ts_ns == 1_970_000_000
    assert teleop._last_applied_right_landmarks_ts_ns == 1_970_000_000


def test_wrist_jump_does_not_read_measured_pause_state_or_fallback():
    clock = FakeClock(2_000_000_000)
    teleop, stream, _, _, robot = _connect_ready(clock=clock)
    first = teleop.get_action()
    stream.on_frame(
        make_open_frame(
            wrist=WristPose(3.16, -2.0, 7.0, 0.2, -0.3, 0.4, 0.5),
            wrist_recv_ts_ns=1_990_000_000,
            landmarks_recv_ts_ns=1_970_000_000,
        )
    )

    with pytest.raises(RuntimeError, match="wrist jump") as raised:
        teleop.get_action()

    assert teleop._control_terminal_error is raised.value
    assert robot.arm.observation_calls == 1
    assert teleop._active_action == first


def test_robot_observation_runs_without_holding_the_shared_condition():
    teleop, _, _, _, robot = _bind_ready()
    lock_probe_failures = []

    def assert_condition_available(_call: int) -> None:
        acquired = threading.Event()

        def probe() -> None:
            with teleop._condition:
                acquired.set()

        probe_thread = threading.Thread(target=probe)
        probe_thread.start()
        if not acquired.wait(0.5):
            lock_probe_failures.append("condition held across Robot observation")
        probe_thread.join(0.5)

    robot.arm.observation_hook = assert_condition_available

    teleop.connect()

    assert lock_probe_failures == []


def test_stream_start_failure_is_cleaned_and_raised_without_borrowed_robot_cleanup():
    teleop, stream, _, _, robot = _bind_ready()
    failure = RuntimeError("stream start failed")
    stream.start_error = failure

    with pytest.raises(RuntimeError) as raised:
        teleop.connect()

    assert raised.value is failure
    assert stream.stop_calls == [0]
    assert stream.clear_calls == [0]
    assert teleop._robot is None
    assert teleop.is_connected is False
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0


def test_initial_transport_disconnect_is_fatal_without_opening_pause_input():
    pause_key_source = FakePauseKeySource()
    teleop, stream, _, _, _ = _bind_ready(pause_key_source=pause_key_source)
    failure = TransportDisconnectedError("Quest peer disconnected")

    def fail_worker() -> None:
        stream.background_error = failure

    stream.start_hook = fail_worker

    with pytest.raises(RuntimeError) as raised:
        teleop.connect()

    assert raised.value.__cause__ is failure
    assert stream.stop_calls == [1]
    assert stream.clear_calls == [1]
    assert teleop._robot is None
    assert pause_key_source.open_calls == 0


def test_disconnect_cancels_in_progress_connect_and_both_paths_leave_no_owner():
    teleop, stream, _, _, robot = _bind_ready()
    stream.start_hook = None
    outcome: list[BaseException] = []

    def run_connect() -> None:
        try:
            teleop.connect()
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome.append(exc)

    connect_thread = threading.Thread(target=run_connect)
    connect_thread.start()
    deadline = threading.Event()
    for _ in range(1_000):
        if stream.thread is not None:
            break
        deadline.wait(0.001)
    assert stream.thread is not None

    teleop.disconnect()
    connect_thread.join(1.0)

    assert connect_thread.is_alive() is False
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert stream.thread is None
    assert stream.receiver is None
    assert stream.client is None
    assert teleop.is_connected is False
    assert teleop._robot is None
    assert robot.arm.disconnect_calls == 0
    assert robot.hand.disconnect_calls == 0
