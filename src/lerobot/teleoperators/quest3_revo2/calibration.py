"""Pure fresh-open-hand calibration state for Quest hand landmarks."""

import statistics

_FLEXION_QUANTITY_INDICES = (0, 2, 3, 4, 5)


class OpenHandCalibrator:
    """Collect one stable, fresh open-hand zero from distinct landmark samples."""

    def __init__(
        self,
        *,
        open_hand_flexion_threshold_rad: float,
        calibration_std_threshold_rad: float,
        min_new_landmark_frames: int,
        min_stable_calibration_duration_s: float,
    ) -> None:
        self.open_hand_flexion_threshold_rad = open_hand_flexion_threshold_rad
        self.calibration_std_threshold_rad = calibration_std_threshold_rad
        self.min_new_landmark_frames = min_new_landmark_frames
        self.min_stable_calibration_duration_s = min_stable_calibration_duration_s
        self.reset()

    @property
    def zero(self) -> tuple[float, ...] | None:
        return self._zero

    def reset(self) -> None:
        """Discard every prior zero and in-progress candidate window."""
        self._zero: tuple[float, ...] | None = None
        self._candidate_quantities: list[tuple[float, ...]] = []
        self._candidate_first_ts_ns: int | None = None

    def update(
        self,
        quantities: tuple[float, ...],
        landmark_ts_ns: int,
    ) -> tuple[float, ...] | None:
        """Consume one new landmark sample and return a zero once it is stable."""
        if self._zero is not None:
            return self._zero

        if any(
            quantities[index] >= self.open_hand_flexion_threshold_rad for index in _FLEXION_QUANTITY_INDICES
        ):
            self._candidate_quantities = []
            self._candidate_first_ts_ns = None
            return None

        self._candidate_quantities.append(quantities)
        if self._candidate_first_ts_ns is None:
            self._candidate_first_ts_ns = landmark_ts_ns

        channel_samples = tuple(zip(*self._candidate_quantities, strict=True))
        if any(
            statistics.pstdev(samples) > self.calibration_std_threshold_rad for samples in channel_samples
        ):
            self._candidate_quantities = [quantities]
            self._candidate_first_ts_ns = landmark_ts_ns
            return None

        elapsed_s = (landmark_ts_ns - self._candidate_first_ts_ns) / 1e9
        if (
            len(self._candidate_quantities) < self.min_new_landmark_frames
            or elapsed_s < self.min_stable_calibration_duration_s
        ):
            return None

        self._zero = tuple(statistics.fmean(samples) for samples in channel_samples)
        return self._zero
