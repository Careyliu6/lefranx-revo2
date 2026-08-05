import importlib
import math
import os
import runpy
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


def _ik():
    return importlib.import_module("lerobot.teleoperators.quest3_franka_revo2.ik")


FR3_LOWER = np.array(
    [-2.7501, -1.7918, -2.9065, -3.0481, -2.8101, 0.54092, -3.0196],
    dtype=np.float64,
)
FR3_UPPER = np.array(
    [2.7501, 1.7918, 2.9065, -0.1458, 2.8101, 4.5205, 3.0196],
    dtype=np.float64,
)
HOME = np.array(
    [0.0, -1.3089969389957472, 0.0, -2.8797932657906435, 0.0, math.pi, 0.0],
    dtype=np.float64,
)
SOLUTION = np.array([0.1, -1.0, 0.2, -2.0, 0.3, 3.0, 0.4], dtype=np.float64)


def _rz(angle: float, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array(
        [
            [cosine, -sine, 0.0, translation[0]],
            [sine, cosine, 0.0, translation[1]],
            [0.0, 0.0, 1.0, translation[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@dataclass
class _Result:
    success: object
    joint_angles: object


class _FakeSolver:
    def __init__(self, owner) -> None:
        self.owner = owner

    def solve_q7_optimized(self, **kwargs):
        self.owner.solve_kwargs = kwargs
        if self.owner.solve_error is not None:
            raise self.owner.solve_error
        return self.owner.result


class _FakeBridge:
    def __init__(self) -> None:
        self.constructor_kwargs = None
        self.solve_kwargs = None
        self.solve_error = None
        self.result = _Result(True, SOLUTION.copy())
        self.f_t_v = _rz(-math.pi / 4.0, (0.0, 0.0, 0.1034))
        self.flange = _rz(0.3, (0.42, -0.17, 0.55))
        self.flange_error = None
        self.flange_q = None

    def WeightedIKSolver(self, **kwargs):  # noqa: N802 - mirrors the native pybind API
        self.constructor_kwargs = kwargs
        return _FakeSolver(self)

    def fixed_F_T_V(self):  # noqa: N802 - mirrors the native pybind API
        return self.f_t_v.copy()

    def flange_fk(self, q):
        self.flange_q = np.asarray(q).copy()
        if self.flange_error is not None:
            raise self.flange_error
        return self.flange.copy()


def _valid_case():
    bridge = _FakeBridge()
    f_t_ee = _rz(-math.pi / 2.0, (0.0, 0.0, 0.029))
    target = bridge.flange @ f_t_ee
    return bridge, f_t_ee, target


def test_adapter_constructs_one_locked_solver_and_passes_exact_virtual_target_arguments():
    ik = _ik()
    bridge, f_t_ee, target = _valid_case()

    adapter = ik.WeightedIKAdapter(bridge=bridge)
    actual = adapter.solve(target, HOME, f_t_ee)

    np.testing.assert_array_equal(actual, SOLUTION)
    assert set(bridge.constructor_kwargs) == {
        "neutral_pose",
        "weight_manip",
        "weight_neutral",
        "weight_current",
        "joint_weights",
        "verbose",
    }
    np.testing.assert_array_equal(bridge.constructor_kwargs["neutral_pose"], HOME)
    assert bridge.constructor_kwargs["weight_manip"] == 1.0
    assert bridge.constructor_kwargs["weight_neutral"] == 2.0
    assert bridge.constructor_kwargs["weight_current"] == 2.0
    assert tuple(bridge.constructor_kwargs["joint_weights"]) == (2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert bridge.constructor_kwargs["verbose"] is False

    expected_virtual = target @ np.linalg.inv(f_t_ee) @ bridge.f_t_v
    assert set(bridge.solve_kwargs) == {
        "target_position",
        "target_orientation",
        "current_pose",
        "q7_min",
        "q7_max",
    }
    np.testing.assert_allclose(
        bridge.solve_kwargs["target_position"],
        expected_virtual[:3, 3],
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        bridge.solve_kwargs["target_orientation"],
        expected_virtual[:3, :3].reshape(9, order="C"),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_array_equal(bridge.solve_kwargs["current_pose"], HOME)
    assert bridge.solve_kwargs["q7_min"] == FR3_LOWER[6]
    assert bridge.solve_kwargs["q7_max"] == FR3_UPPER[6]
    np.testing.assert_array_equal(bridge.flange_q, SOLUTION)


@pytest.mark.parametrize(
    ("current_q", "mutate_target", "mutate_f_t_ee"),
    (
        ([0.0] * 6, None, None),
        ([True, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0], None, None),
        ([FR3_LOWER[0] - 1e-6, -1.0, 0.0, -2.0, 0.0, 3.0, 0.0], None, None),
        (HOME, "nan", None),
        (HOME, None, "reflection"),
    ),
)
def test_adapter_rejects_invalid_inputs_before_calling_solver(
    current_q,
    mutate_target,
    mutate_f_t_ee,
):
    bridge, f_t_ee, target = _valid_case()
    if mutate_target == "nan":
        target = target.copy()
        target[0, 3] = np.nan
    if mutate_f_t_ee == "reflection":
        f_t_ee = np.diag([-1.0, 1.0, 1.0, 1.0])
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        adapter.solve(target, current_q, f_t_ee)

    assert bridge.solve_kwargs is None


@pytest.mark.parametrize(
    "result",
    (
        _Result(False, np.zeros(7)),
        object(),
        _Result("yes", SOLUTION),
        _Result(True, np.zeros(6)),
        _Result(True, [*SOLUTION[:6], math.nan]),
        _Result(True, [FR3_UPPER[0] + 1e-6, *SOLUTION[1:]]),
    ),
)
def test_adapter_rejects_unsuccessful_malformed_nonfinite_or_out_of_limit_results(result):
    bridge, f_t_ee, target = _valid_case()
    bridge.result = result
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    with pytest.raises(RuntimeError, match="IK|result|joint|limit|success"):
        adapter.solve(target, HOME, f_t_ee)


def test_bridge_exception_is_wrapped_with_identical_original_cause():
    bridge, f_t_ee, target = _valid_case()
    cause = RuntimeError("native solve failed")
    bridge.solve_error = cause
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    with pytest.raises(_ik().WeightedIKError) as raised:
        adapter.solve(target, HOME, f_t_ee)

    assert raised.value.__cause__ is cause


def test_measured_fk_validation_checks_q_and_tcp_pose_without_solving():
    bridge, f_t_ee, _ = _valid_case()
    measured_o_t_ee = bridge.flange @ f_t_ee
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    result = adapter.validate_measured_fk(HOME, measured_o_t_ee, f_t_ee)

    assert result is None
    np.testing.assert_array_equal(bridge.flange_q, HOME)
    assert bridge.solve_kwargs is None


def test_measured_fk_accepts_valid_transform_quantization_without_weakening_tolerance():
    bridge, f_t_ee, _ = _valid_case()
    measured_o_t_ee = bridge.flange @ f_t_ee
    measured_o_t_ee = measured_o_t_ee.copy()
    measured_o_t_ee[:3, :3] *= 1.0 - 2e-8
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    assert adapter.validate_measured_fk(HOME, measured_o_t_ee, f_t_ee) is None


@pytest.mark.parametrize(
    ("failure", "expected_match"),
    (
        ("translation", "measured|FK|mismatch"),
        ("rotation", "measured|FK|mismatch"),
        ("invalid-q", "joint|limit"),
        ("invalid-pose", "measured|bottom"),
        ("fk-exception", "measured|FK"),
    ),
)
def test_measured_fk_validation_fails_closed_without_invoking_solver(failure, expected_match):
    bridge, f_t_ee, _ = _valid_case()
    measured_o_t_ee = bridge.flange @ f_t_ee
    measured_q = HOME.copy()
    if failure == "translation":
        measured_o_t_ee = measured_o_t_ee.copy()
        measured_o_t_ee[0, 3] += 2e-4
    elif failure == "rotation":
        measured_o_t_ee = measured_o_t_ee.copy()
        measured_o_t_ee[:3, :3] = _rz(2e-4)[:3, :3] @ measured_o_t_ee[:3, :3]
    elif failure == "invalid-q":
        measured_q[0] = FR3_UPPER[0] + 1e-6
    elif failure == "invalid-pose":
        measured_o_t_ee = np.zeros((4, 4))
    else:
        bridge.flange_error = ValueError("measured FK failed")
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    with pytest.raises((TypeError, ValueError, RuntimeError), match=expected_match):
        adapter.validate_measured_fk(measured_q, measured_o_t_ee, f_t_ee)

    assert bridge.solve_kwargs is None


def test_native_bridge_import_failure_is_wrapped_with_identical_original_cause(monkeypatch):
    ik = _ik()
    cause = ModuleNotFoundError("editable weighted_ik_bridge is unavailable")

    def fail_import():
        raise cause

    monkeypatch.setattr(ik, "load_weighted_ik_bridge", fail_import)

    with pytest.raises(ik.WeightedIKError, match="import|load") as raised:
        ik.WeightedIKAdapter()

    assert raised.value.__cause__ is cause


@pytest.mark.parametrize("failure", ("pose-mismatch", "invalid-fk", "fk-exception"))
def test_successful_solver_result_still_requires_independent_fk_pose_match(failure):
    bridge, f_t_ee, target = _valid_case()
    if failure == "pose-mismatch":
        bridge.flange = bridge.flange.copy()
        bridge.flange[0, 3] += 2e-4
    elif failure == "invalid-fk":
        bridge.flange = np.zeros((4, 4))
    else:
        bridge.flange_error = ValueError("bad FK")
    adapter = _ik().WeightedIKAdapter(bridge=bridge)

    with pytest.raises(RuntimeError, match="FK|pose|mismatch"):
        adapter.solve(target, HOME, f_t_ee)


def test_native_bridge_is_lazy_and_resolves_to_the_local_editable_install():
    repository_root = Path(__file__).resolve().parents[3]
    code = """
import sys
import lerobot.teleoperators.quest3_franka_revo2
import lerobot.teleoperators.quest3_franka_revo2.config_quest3_franka_revo2
import lerobot.teleoperators.quest3_franka_revo2.geometry
import lerobot.teleoperators.quest3_franka_revo2.timing
import lerobot.teleoperators.quest3_franka_revo2.profile
import lerobot.teleoperators.quest3_franka_revo2.ik as ik
assert "weighted_ik_bridge" not in sys.modules
bridge = ik.load_weighted_ik_bridge()
assert "weighted_ik_bridge" in sys.modules
print(bridge.__file__)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repository_root,
        env=os.environ.copy(),
        check=False,
        capture_output=True,
        text=True,
    )

    expected_root = Path(
        "/home/ubuntu/scince_manipulation/lefranx_revo2_ws/src/franka_xhand_teleoperator"
    ).resolve()
    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).resolve().is_relative_to(expected_root)


def test_real_adapter_solves_all_twenty_fixtures_over_the_full_fr3_q7_range():
    ik = _ik()
    bridge = ik.load_weighted_ik_bridge()
    fixture_namespace = runpy.run_path(
        "/home/ubuntu/scince_manipulation/lefranx_revo2_ws/"
        "src/franka_xhand_teleoperator/tests/test_weighted_ik_bridge.py"
    )
    fixtures = fixture_namespace["INTERIOR_Q_SAMPLES"]
    f_t_ee = _rz(-math.pi / 2.0, (0.0, 0.0, 0.029))
    adapter = ik.WeightedIKAdapter(bridge=bridge)

    for sample_index, current_q in enumerate(fixtures):
        target = bridge.flange_fk(current_q) @ f_t_ee
        try:
            result = adapter.solve(target, current_q, f_t_ee)
        except ik.WeightedIKError as exc:
            pytest.fail(f"sample {sample_index} failed: {exc}")

        actual = bridge.flange_fk(result) @ f_t_ee
        np.testing.assert_allclose(
            actual,
            target,
            rtol=0.0,
            atol=ik.IK_TRANSLATION_TOLERANCE_M,
        )
