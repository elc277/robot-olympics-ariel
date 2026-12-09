"""Structural checks on the hexapod body: 6 mirrored legs, 12 hinges."""

import mujoco
import numpy as np
import pytest
from ariel.simulation.environments import SimpleFlatWorld

from hexapod.morphology import (
    LEG_NAMES,
    MORPHOLOGIES,
    NUM_JOINTS,
    TRIPOD_A,
    TRIPOD_B,
    HexapodConfig,
    build_hexapod,
    joint_names,
)


def _compile(config: HexapodConfig) -> tuple[mujoco.MjModel, mujoco.MjData]:
    world = SimpleFlatWorld(load_precompiled=False)
    world.spawn(build_hexapod(config).spec, position=(0, 0, 0))
    model = world.spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


@pytest.mark.parametrize("name", sorted(MORPHOLOGIES))
def test_twelve_hinges_two_per_leg(name: str) -> None:
    model, _ = _compile(MORPHOLOGIES[name])
    assert model.nu == NUM_JOINTS == 12
    actuators = {model.actuator(i).name for i in range(model.nu)}
    assert actuators == {f"robot1_{j}_servo" for j in joint_names()}


@pytest.mark.parametrize("name", sorted(MORPHOLOGIES))
def test_three_legs_per_side_and_mirror_symmetry(name: str) -> None:
    model, data = _compile(MORPHOLOGIES[name])
    hip = {
        leg: data.xanchor[model.joint(f"robot1_{leg}_hip_servo").id].copy()
        for leg in LEG_NAMES
    }
    for leg in LEG_NAMES:
        x = hip[leg][0]
        assert (x < 0) if leg.startswith("L") else (x > 0), leg
    for i in "123":
        left, right = hip[f"L{i}"], hip[f"R{i}"]
        np.testing.assert_allclose(left * [-1, 1, 1], right, atol=1e-6)
    # 1 = front (largest y), 3 = rear.
    assert hip["L1"][1] > hip["L2"][1] > hip["L3"][1]


def test_hip_is_vertical_axis_and_knee_is_horizontal_axis() -> None:
    model, data = _compile(HexapodConfig())
    for leg in LEG_NAMES:
        hip_axis = data.xaxis[model.joint(f"robot1_{leg}_hip_servo").id]
        knee_axis = data.xaxis[model.joint(f"robot1_{leg}_knee_servo").id]
        assert abs(hip_axis[2]) == pytest.approx(1.0, abs=1e-3)
        assert abs(knee_axis[2]) == pytest.approx(0.0, abs=1e-3)


def test_tripod_groups_partition_the_legs() -> None:
    assert set(TRIPOD_A) | set(TRIPOD_B) == set(LEG_NAMES)
    assert not set(TRIPOD_A) & set(TRIPOD_B)
    assert TRIPOD_A == ("L1", "R2", "L3")


def test_longer_legs_reach_further() -> None:
    def reach(config: HexapodConfig) -> float:
        model, data = _compile(config)
        return float(np.abs(data.geom_xpos[:, 0]).max())

    assert reach(MORPHOLOGIES["long"]) > reach(MORPHOLOGIES["short"]) + 0.15


def test_negative_brick_counts_rejected() -> None:
    with pytest.raises(ValueError, match="lower_leg_bricks"):
        HexapodConfig(lower_leg_bricks=-1)
