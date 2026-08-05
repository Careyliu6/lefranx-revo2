def _calibrator():
    from lerobot.teleoperators.quest3_revo2.calibration import OpenHandCalibrator

    return OpenHandCalibrator(
        open_hand_flexion_threshold_rad=0.25,
        calibration_std_threshold_rad=0.01,
        min_new_landmark_frames=2,
        min_stable_calibration_duration_s=0.5,
    )


def test_open_hand_calibrator_requires_a_fresh_window_after_reset() -> None:
    calibrator = _calibrator()
    open_quantities = (0.0, 0.1, 0.0, 0.0, 0.0, 0.0)

    assert calibrator.update(open_quantities, 0) is None
    assert calibrator.update(open_quantities, 500_000_000) == open_quantities

    calibrator.reset()

    assert calibrator.zero is None
    assert calibrator.update(open_quantities, 1_000_000_000) is None
    assert calibrator.update(open_quantities, 1_500_000_000) == open_quantities


def test_closed_hand_resets_the_open_candidate_window() -> None:
    calibrator = _calibrator()
    open_quantities = (0.0, 0.1, 0.0, 0.0, 0.0, 0.0)
    closed_quantities = (0.0, 0.1, 0.3, 0.0, 0.0, 0.0)

    assert calibrator.update(open_quantities, 0) is None
    assert calibrator.update(closed_quantities, 500_000_000) is None
    assert calibrator.update(open_quantities, 1_000_000_000) is None
    assert calibrator.update(open_quantities, 1_500_000_000) == open_quantities


def test_unstable_open_candidate_restarts_from_the_current_sample() -> None:
    calibrator = _calibrator()
    initial = (0.0, 0.1, 0.0, 0.0, 0.0, 0.0)
    stable_after_jump = (0.0, 0.1, 0.1, 0.0, 0.0, 0.0)

    assert calibrator.update(initial, 0) is None
    assert calibrator.update(stable_after_jump, 500_000_000) is None
    assert calibrator.update(stable_after_jump, 1_000_000_000) == stable_after_jump
