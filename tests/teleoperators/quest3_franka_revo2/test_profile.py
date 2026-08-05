import copy
import importlib
import json
import math

import numpy as np
import pytest

from lerobot.robots.franka_fer.franka_fer import TRANSFORM_NAMES, _parse_state


def _profile():
    return importlib.import_module("lerobot.teleoperators.quest3_franka_revo2.profile")


def _rz(angle: float, *, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    result = np.array(
        [
            [cosine, -sine, 0.0, translation[0]],
            [sine, cosine, 0.0, translation[1]],
            [0.0, 0.0, 1.0, translation[2]],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return result


def _profile_document() -> dict:
    return {
        "id": "13db9cce-8b37-11f1-8001-0030593c2c48",
        "name": "Revo2_right_lsr",
        "inertial": {},
        "tcp": {
            "rotation": {"pitch": 0.0, "roll": 0.0, "yaw": -math.pi / 2.0},
            "translation": {"x": 0.0, "y": 0.0, "z": 0.029},
        },
        "deviceId": "ee-no-gripper",
    }


def _write_profile(tmp_path, document: dict):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _state_line(transforms: dict[str, np.ndarray]) -> str:
    tokens = [
        "FRANKA/1",
        "STATE",
        "1",
        "1000",
        "IDLE",
        "0.0",
        "-1.0",
        "0.0",
        "-2.0",
        "0.0",
        "3.0",
        "0.0",
        *(["0.0"] * 7),
    ]
    for name in TRANSFORM_NAMES:
        tokens.extend(repr(float(value)) for value in transforms[name].flatten(order="F"))
    return " ".join(tokens)


def _observation(transforms: dict[str, np.ndarray]) -> dict[str, object]:
    observation: dict[str, object] = {"hand_right_index_proximal_joint.pos": 0.4}
    for name, transform in transforms.items():
        for row in range(4):
            for column in range(4):
                observation[f"arm_{name}.r{row}c{column}"] = transform[row, column]
    observation["arm_O_T_EE.r9c9"] = "unrelated-lookalike"
    return observation


def _valid_transforms() -> dict[str, np.ndarray]:
    profile = _rz(-math.pi / 2.0, translation=(0.0, 0.0, 0.029))
    f_t_ne = _rz(-0.35, translation=(0.01, -0.02, 0.005))
    ne_t_ee = np.linalg.inv(f_t_ne) @ profile
    return {
        "O_T_EE": _rz(0.63, translation=(0.11, -0.22, 0.33)),
        "F_T_EE": profile,
        "F_T_NE": f_t_ne,
        "NE_T_EE": ne_t_ee,
    }


def test_column_major_wire_pose_is_not_transposed_again_from_composite_observation():
    rebuild = _profile().reconstruct_observation_transform
    expected = _valid_transforms()
    parsed = _parse_state(_state_line(expected))
    observation = _observation({name: getattr(parsed, name) for name in TRANSFORM_NAMES})

    actual = rebuild(observation, "O_T_EE")

    np.testing.assert_allclose(actual, expected["O_T_EE"], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(actual[:3, 3], np.array([0.11, -0.22, 0.33]), atol=1e-12)
    assert actual[0, 1] != pytest.approx(expected["O_T_EE"][1, 0])


@pytest.mark.parametrize("mutation", ("missing", "bool", "text", "nan"))
def test_observation_reconstruction_requires_every_exact_numeric_component(mutation):
    rebuild = _profile().reconstruct_observation_transform
    observation = _observation(_valid_transforms())
    key = "arm_F_T_EE.r2c3"
    if mutation == "missing":
        del observation[key]
    else:
        observation[key] = {"bool": True, "text": "0.029", "nan": math.nan}[mutation]

    with pytest.raises((TypeError, ValueError), match="F_T_EE"):
        rebuild(observation, "F_T_EE")


def test_profile_json_derives_the_locked_effective_flange_to_tcp_transform(tmp_path):
    load = _profile().load_desk_profile
    path = _write_profile(tmp_path, _profile_document())

    actual = load(path)

    expected = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.029],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "mutation",
    (
        "root-list",
        "missing-tcp",
        "wrong-name",
        "wrong-yaw-sign",
        "wrong-z",
        "bool-number",
    ),
)
def test_profile_loader_rejects_missing_malformed_or_wrong_locked_values(tmp_path, mutation):
    load = _profile().load_desk_profile
    document = _profile_document()
    if mutation == "root-list":
        document = []
    elif mutation == "missing-tcp":
        del document["tcp"]
    elif mutation == "wrong-name":
        document["name"] = "another_profile"
    elif mutation == "wrong-yaw-sign":
        document["tcp"]["rotation"]["yaw"] = math.pi / 2.0
    elif mutation == "wrong-z":
        document["tcp"]["translation"]["z"] = 0.03
    else:
        document["tcp"]["translation"]["x"] = False

    with pytest.raises((TypeError, ValueError, RuntimeError)):
        load(_write_profile(tmp_path, document))


@pytest.mark.parametrize("field", ("id", "name", "inertial", "tcp", "deviceId"))
@pytest.mark.parametrize("mutation", ("missing", "wrong-type"))
def test_profile_loader_requires_every_typed_root_member(tmp_path, field, mutation):
    document = _profile_document()
    if mutation == "missing":
        del document[field]
    else:
        document[field] = {
            "id": 17,
            "name": ["Revo2_right_lsr"],
            "inertial": [],
            "tcp": [],
            "deviceId": 17,
        }[field]

    with pytest.raises((TypeError, ValueError), match=field):
        _profile().load_desk_profile(_write_profile(tmp_path, document))


def test_profile_loader_rejects_unknown_root_members(tmp_path):
    document = _profile_document()
    document["unexpected"] = "not part of the Desk export schema"

    with pytest.raises(ValueError, match="root"):
        _profile().load_desk_profile(_write_profile(tmp_path, document))


def test_valid_profile_chain_accepts_arbitrary_split_and_defines_h_as_o_t_ee(tmp_path):
    validate = _profile().validate_profile_observation
    transforms = _valid_transforms()

    actual = validate(
        _observation(transforms),
        _write_profile(tmp_path, _profile_document()),
    )

    np.testing.assert_allclose(actual.O_T_H, transforms["O_T_EE"], atol=1e-12)
    np.testing.assert_allclose(actual.F_T_EE, transforms["F_T_EE"], atol=1e-12)
    assert not np.allclose(transforms["F_T_NE"], transforms["F_T_EE"])
    assert not np.allclose(transforms["NE_T_EE"], np.eye(4))


@pytest.mark.parametrize("failure", ("chain", "profile"))
def test_profile_observation_rejects_invalid_chain_or_wrong_effective_tcp(tmp_path, failure):
    validate = _profile().validate_profile_observation
    transforms = _valid_transforms()
    if failure == "chain":
        transforms["F_T_NE"] = transforms["F_T_NE"].copy()
        transforms["F_T_NE"][0, 3] += 1e-3
    else:
        wrong = _rz(math.pi / 2.0, translation=(0.0, 0.0, 0.029))
        transforms["F_T_EE"] = wrong
        transforms["F_T_NE"] = wrong
        transforms["NE_T_EE"] = np.eye(4)

    with pytest.raises(ValueError, match="chain|profile"):
        validate(
            _observation(transforms),
            _write_profile(tmp_path, _profile_document()),
        )


def test_chain_and_profile_comparisons_share_the_exported_production_tolerance(tmp_path):
    profile = _profile()
    transforms = _valid_transforms()
    transforms["F_T_EE"] = transforms["F_T_EE"].copy()
    transforms["F_T_NE"] = transforms["F_T_NE"].copy()
    delta = profile.TRANSFORM_ATOL * 0.5
    transforms["F_T_EE"][2, 3] += delta
    transforms["F_T_NE"][2, 3] += delta

    accepted = profile.validate_profile_observation(
        _observation(transforms),
        _write_profile(tmp_path, _profile_document()),
    )

    np.testing.assert_allclose(
        accepted.F_T_EE,
        _rz(-math.pi / 2.0, translation=(0.0, 0.0, 0.029)),
        rtol=profile.TRANSFORM_RTOL,
        atol=profile.TRANSFORM_ATOL,
    )

    rejected = copy.deepcopy(transforms)
    rejected["F_T_EE"][2, 3] += profile.TRANSFORM_ATOL * 2.0
    rejected["F_T_NE"][2, 3] += profile.TRANSFORM_ATOL * 2.0
    with pytest.raises(ValueError, match="profile"):
        profile.validate_profile_observation(
            _observation(rejected),
            _write_profile(tmp_path, _profile_document()),
        )
