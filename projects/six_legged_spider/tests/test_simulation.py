"""Rollouts: the 15 s minimum, determinism, servo signs, friction, terrains;
the foot switches of task S9 (experiments/surface_design.md 6, T62) at the end."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hexapod.controller import GaitEncoding, OscillatorController, encoding_for, make_controller
from hexapod.morphology import LEG_NAMES, MORPHOLOGIES, NUM_JOINTS, HexapodConfig, joint_names
from hexapod.replay import load_champion
from hexapod.simulation import (
    FAILURE_FITNESS,
    LOW_BODY_PENALTY,
    LOW_BODY_WEIGHT,
    JOINT_LIMIT,
    MAX_SWITCH_DEBOUNCE,
    MAX_SWITCH_DELAY_STEPS,
    MAX_SWITCH_FLIP,
    MAX_SWITCH_GAP_M,
    MAX_SWITCH_THRESHOLD_N,
    MIN_EVAL_SECONDS,
    NOMINAL,
    SERVO_MAX_SPEED,
    FootSwitches,
    HexapodSim,
    RolloutResult,
    Scenario,
    SimConfig,
)
from hexapod.terrain import TERRAINS, bump_geom_ids, floor_geom_id, floor_geom_ids


class Constant:
    """Controller that holds one fixed pose."""

    def __init__(self, target: np.ndarray) -> None:
        self.target = target
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002
        return self.target


@pytest.fixture(scope="module")
def flat_sim() -> HexapodSim:
    return HexapodSim()


@pytest.fixture(scope="module")
def tripod() -> OscillatorController:
    encoding = GaitEncoding("bilateral")
    return OscillatorController(encoding.decode(encoding.prior()))


def test_minimum_evaluation_time_is_fifteen_seconds() -> None:
    assert MIN_EVAL_SECONDS == 15.0


@pytest.mark.parametrize("duration", [0.0, 5.0, 14.99])
def test_rollouts_shorter_than_fifteen_seconds_are_rejected(
    flat_sim: HexapodSim, tripod: OscillatorController, duration: float,
) -> None:
    with pytest.raises(ValueError, match="at least 15 s"):
        flat_sim.rollout(tripod, duration)


@pytest.mark.parametrize("duration", [15.0, 15.01, 20.0])
def test_rollout_simulates_at_least_the_requested_time(
    flat_sim: HexapodSim, tripod: OscillatorController, duration: float,
) -> None:
    result = flat_sim.rollout(tripod, duration)
    assert result.duration >= duration - 1e-9
    assert result.duration >= MIN_EVAL_SECONDS - 1e-9
    assert flat_sim.data.time == pytest.approx(result.duration)


def test_rollout_is_deterministic(flat_sim: HexapodSim, tripod: OscillatorController) -> None:
    assert flat_sim.rollout(tripod) == flat_sim.rollout(tripod)


def test_controller_is_reset_before_every_rollout(flat_sim: HexapodSim) -> None:
    controller = Constant(np.zeros(NUM_JOINTS))
    flat_sim.rollout(controller)
    flat_sim.rollout(controller)
    assert controller.resets == 2


def test_tripod_prior_walks_forward_upright(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    result = flat_sim.rollout(tripod)
    assert result.upright
    assert not result.diverged
    assert result.forward > 0.1
    assert abs(result.lateral) < 0.1
    assert result.body_too_low == 0
    assert result.min_clearance >= SimConfig().min_body_clearance


def test_holding_still_gives_no_displacement(flat_sim: HexapodSim) -> None:
    result = flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)))
    assert abs(result.forward) < 0.01
    assert abs(result.lateral) < 0.01
    # Lying on its belly the whole time: only the scraping penalty remains.
    assert result.fitness == pytest.approx(-(LOW_BODY_PENALTY + LOW_BODY_WEIGHT), abs=0.02)


def _foot_positions(sim: HexapodSim) -> np.ndarray:
    return np.array([sim.data.geom_xpos[foot].copy() for foot in sim._feet])


def test_normalised_signs_hip_forward_knee_up(flat_sim: HexapodSim) -> None:
    """hip > 0 swings every foot forward (+y), knee > 0 lifts every foot."""
    model, data = flat_sim.model, flat_sim.data
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    rest = _foot_positions(flat_sim)

    for column, axis in ((0, 1), (1, 2)):  # (hip, world y), (knee, world z)
        mujoco.mj_resetData(model, data)
        for i, joint in enumerate(joint_names()):
            if i % 2 == column:
                qpos = model.joint(f"robot1_{joint}_servo").qposadr[0]
                data.qpos[qpos] = flat_sim.servo_signs[i] * 0.2
        mujoco.mj_forward(model, data)
        moved = _foot_positions(flat_sim) - rest
        assert np.all(moved[:, axis] > 0.005), (column, moved)
    mujoco.mj_resetData(model, data)

    hip_signs = flat_sim.servo_signs[0::2]
    assert set(hip_signs[:3]) != set(hip_signs[3:])  # mirrored between sides


def test_targets_are_clipped_to_the_servo_range(flat_sim: HexapodSim) -> None:
    flat_sim.rollout(Constant(np.full(NUM_JOINTS, 10.0)))
    assert np.all(np.abs(flat_sim.data.ctrl) <= JOINT_LIMIT + 1e-12)


def test_command_slew_rate_is_limited_to_the_servo_speed() -> None:
    assert SERVO_MAX_SPEED == pytest.approx(5.818, abs=1e-3)
    sim = HexapodSim()
    commands = []
    sim.rollout(
        Constant(np.full(NUM_JOINTS, -1.0)),
        on_step=lambda s: commands.append(np.abs(s.data.ctrl).max()),
    )
    assert commands[0] == pytest.approx(SERVO_MAX_SPEED * sim.control_dt)
    assert commands[-1] == pytest.approx(1.0)

    unlimited = HexapodSim(config=SimConfig(max_joint_speed=None))
    commands.clear()
    unlimited.rollout(
        Constant(np.full(NUM_JOINTS, -1.0)),
        on_step=lambda s: commands.append(np.abs(s.data.ctrl).max()),
    )
    assert commands[0] == pytest.approx(1.0)


def test_control_rate_is_fifty_hertz(flat_sim: HexapodSim) -> None:
    assert flat_sim.control_dt == pytest.approx(0.02)
    assert flat_sim.substeps * flat_sim.model.opt.timestep == pytest.approx(0.02)


@pytest.mark.parametrize("name", sorted(TERRAINS))
def test_floor_friction_overrides_the_robot_geoms(name: str) -> None:
    terrain = TERRAINS[name]
    sim = HexapodSim(terrain=terrain)
    floor = floor_geom_id(sim.model)
    floors = floor_geom_ids(sim.model)  # one geom on a floor, 53 on a course
    assert floors[0] == floor
    assert sim.model.geom_friction[floor, 0] == pytest.approx(terrain.friction)
    assert np.all(sim.model.geom_priority[floors] == 1)
    # The lab course's bump-mat geoms are floor too (priority 1 by design,
    # surface_design.md 4.2 / 5.3 (c)); every other geom is the robot's.
    mat = bump_geom_ids(sim.model)
    assert np.all(sim.model.geom_priority[mat] == 1)
    robot_priorities = np.delete(sim.model.geom_priority, np.concatenate([floors, mat]))
    assert np.all(robot_priorities == 0)


def test_foot_material_scales_only_foot_friction() -> None:
    sim = HexapodSim(terrain=TERRAINS["linoleum"], config=SimConfig(foot_friction_scale=2.0))
    for foot in sim._feet:
        assert sim.model.geom_friction[foot, 0] == pytest.approx(0.8)
        assert sim.model.geom_priority[foot] == 2
    assert len(sim._feet) == len(LEG_NAMES)


def test_friction_changes_the_gait_outcome(tripod: OscillatorController) -> None:
    sim = HexapodSim()
    grippy = sim.rollout(tripod)
    sim.set_friction(0.05)
    icy = sim.rollout(tripod)
    assert icy.forward != pytest.approx(grippy.forward, abs=1e-3)


def test_rugged_terrain_is_bumpy_reproducible_and_walkable(
    tripod: OscillatorController,
) -> None:
    sim = HexapodSim(terrain=TERRAINS["rugged_carpet"])
    assert sim.model.nhfield == 1
    relief = sim.model.hfield_data.max() * sim.model.hfield_size[0][2]
    assert relief == pytest.approx(TERRAINS["rugged_carpet"].relief, rel=1e-3)

    result = sim.rollout(tripod)
    assert result.upright
    assert not result.diverged
    twin = HexapodSim(terrain=TERRAINS["rugged_carpet"]).rollout(tripod)
    assert twin == result


def test_failed_rollouts_get_the_failure_fitness() -> None:
    base = {
        "duration": 15.0, "forward": 3.0, "lateral": 0.0, "yaw": 0.0,
        "mean_height": 0.1, "min_clearance": 0.05, "body_too_low": 0.0,
    }
    assert RolloutResult(**base, upright=False, diverged=False).fitness == FAILURE_FITNESS
    assert RolloutResult(**base, upright=True, diverged=True).fitness == FAILURE_FITNESS
    assert RolloutResult(**base, upright=True, diverged=False).fitness == pytest.approx(3.0)


def test_fitness_penalises_sideways_drift_and_turning() -> None:
    base = {
        "duration": 15.0, "forward": 1.0, "mean_height": 0.1,
        "min_clearance": 0.05, "body_too_low": 0.0,
        "upright": True, "diverged": False,
    }
    straight = RolloutResult(**base, lateral=0.0, yaw=0.0).fitness
    assert RolloutResult(**base, lateral=0.4, yaw=0.0).fitness < straight
    assert RolloutResult(**base, lateral=-0.4, yaw=0.0).fitness < straight
    assert RolloutResult(**base, lateral=0.0, yaw=-1.0).fitness < straight


# --- regression tests for defects found in review --------------------------- #

ROTATED = {
    "hip30": HexapodConfig(hip_rotation_deg=30),
    "hip45": HexapodConfig(hip_rotation_deg=45),
    "knee60": HexapodConfig(knee_rotation_deg=60),
    "hip30_knee60_long": HexapodConfig(
        hip_rotation_deg=30, knee_rotation_deg=60, lower_leg_bricks=2,
    ),
}


def _foot_motion(sim: HexapodSim, column: int) -> np.ndarray:
    """Foot displacements when every hip (0) or knee (1) is commanded +0.2."""
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    rest = _foot_positions(sim)
    for i, joint in enumerate(joint_names()):
        if i % 2 == column:
            qpos = model.joint(f"robot1_{joint}_servo").qposadr[0]
            data.qpos[qpos] = sim.servo_signs[i] * 0.2
    mujoco.mj_forward(model, data)
    moved = _foot_positions(sim) - rest
    mujoco.mj_resetData(model, data)
    return moved


@pytest.mark.parametrize("name", [*sorted(MORPHOLOGIES), *sorted(ROTATED)])
def test_signs_and_mirror_symmetry_for_every_morphology(name: str) -> None:
    sim = HexapodSim({**MORPHOLOGIES, **ROTATED}[name])
    hips, knees = _foot_motion(sim, 0), _foot_motion(sim, 1)
    assert np.all(hips[:, 1] > 0.002), hips  # every hip swings its foot forward
    assert np.all(knees[:, 2] > 0.002), knees  # every knee lifts its foot
    for moved in (hips, knees):
        # Left legs (rows 0-2) are the mirror image of right legs (rows 3-5).
        np.testing.assert_allclose(moved[:3] * [-1, 1, 1], moved[3:], atol=1e-6)


@pytest.mark.parametrize(
    "config",
    [
        HexapodConfig(knee_rotation_deg=0),
        HexapodConfig(knee_rotation_deg=180),
        HexapodConfig(hip_rotation_deg=90),
    ],
)
def test_hinge_rotations_that_disable_a_joint_are_rejected(config: HexapodConfig) -> None:
    with pytest.raises(ValueError, match="cannot"):
        HexapodSim(config)


def test_knee45_bilateral_gait_walks_straight(tripod: OscillatorController) -> None:
    result = HexapodSim(MORPHOLOGIES["knee45"]).rollout(tripod)
    assert abs(result.yaw) < 0.1
    assert abs(result.lateral) < 0.05


def test_foot_material_keeps_the_carpet_contact_model(tripod: OscillatorController) -> None:
    carpet = TERRAINS["carpet"]
    sim = HexapodSim(terrain=carpet, config=SimConfig(foot_friction_scale=0.5))
    seen = []

    def check(sim: HexapodSim) -> None:
        for contact in sim.data.contact:
            if {contact.geom1, contact.geom2} & set(sim._feet):
                seen.append((contact.dim, contact.friction[0], contact.friction[2]))

    sim.rollout(tripod, on_step=check)
    assert seen
    assert {dim for dim, _, _ in seen} == {carpet.condim}
    assert {round(mu, 9) for _, mu, _ in seen} == {0.45}
    assert {round(torsion, 9) for _, _, torsion in seen} == {carpet.torsional}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -15.0])
def test_non_finite_durations_are_rejected(
    flat_sim: HexapodSim, tripod: OscillatorController, bad: float,
) -> None:
    with pytest.raises(ValueError, match="at least 15 s"):
        flat_sim.rollout(tripod, bad)


@pytest.mark.parametrize(
    "kwargs",
    [{"control_hz": 0}, {"foot_friction_scale": 0}, {"foot_friction_scale": float("nan")},
     {"max_joint_speed": -1.0}],
)
def test_sim_config_rejects_nonsense(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="positive"):
        SimConfig(**kwargs)


def test_set_friction_rejects_non_positive_values(flat_sim: HexapodSim) -> None:
    with pytest.raises(ValueError, match="positive"):
        flat_sim.set_friction(0.0)
    flat_sim.set_friction(TERRAINS["flat"].friction)


def test_non_finite_controller_output_fails_the_rollout(flat_sim: HexapodSim) -> None:
    result = flat_sim.rollout(Constant(np.full(NUM_JOINTS, np.nan)))
    assert result.diverged
    assert result.fitness == FAILURE_FITNESS
    assert result.to_dict()["speed"] == 0.0


def test_simulation_blow_up_fails_the_rollout(flat_sim: HexapodSim) -> None:
    def explode(sim: HexapodSim) -> None:
        if 1.0 <= sim.data.time < 1.02:
            sim.data.qvel[0] = 1e12  # MuJoCo warns and auto-resets the state

    result = flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)), on_step=explode)
    assert result.diverged
    assert result.fitness == FAILURE_FITNESS


def _teleport(x: float = 0.0, yaw: float = 0.0):  # noqa: ANN202
    def hook(sim: HexapodSim) -> None:
        if 1.0 <= sim.data.time < 1.02:
            sim.data.qpos[0] += x
            sim.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]

    return hook


def test_lateral_is_positive_to_the_left_and_yaw_counter_clockwise(
    flat_sim: HexapodSim,
) -> None:
    still = Constant(np.zeros(NUM_JOINTS))
    # The robot faces +y, so its left is -x.
    moved = flat_sim.rollout(still, on_step=_teleport(x=-0.5))
    assert moved.lateral == pytest.approx(0.5, abs=0.02)
    assert moved.forward == pytest.approx(0.0, abs=0.02)

    turned = flat_sim.rollout(still, on_step=_teleport(yaw=0.4))
    assert turned.yaw == pytest.approx(0.4, abs=0.02)
    assert flat_sim.rollout(still, on_step=_teleport(yaw=-0.4)).yaw == pytest.approx(
        -0.4, abs=0.02,
    )


def test_walking_off_a_heightfield_fails_but_planes_are_infinite() -> None:
    still = Constant(np.zeros(NUM_JOINTS))
    rugged = HexapodSim(terrain=TERRAINS["rugged_carpet"])
    fell = rugged.rollout(still, on_step=_teleport(x=19.5))
    assert fell.off_terrain
    assert fell.failed
    assert fell.fitness == FAILURE_FITNESS
    assert not rugged.rollout(still).off_terrain

    flat = HexapodSim().rollout(still, on_step=_teleport(x=30.0))
    assert not flat.off_terrain
    assert flat.upright


def test_a_robot_lying_on_its_belly_is_penalised(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    lying = flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)))
    assert lying.body_too_low == 1.0
    assert lying.min_clearance == pytest.approx(0.0, abs=0.003)
    assert lying.fitness == pytest.approx(
        lying.forward - 0.5 * abs(lying.lateral) - 0.2 * abs(lying.yaw)
        - LOW_BODY_PENALTY - LOW_BODY_WEIGHT,
    )
    walking = flat_sim.rollout(tripod)
    assert walking.body_too_low == 0
    assert walking.min_clearance > 0.02


def test_body_clearance_matches_mujoco_on_a_plane(flat_sim: HexapodSim) -> None:
    model, data = flat_sim.model, flat_sim.data
    rng = np.random.default_rng(0)
    for _ in range(100):
        mujoco.mj_resetData(model, data)
        data.qpos[2] = model.qpos0[2] + rng.uniform(0.0, 0.2)
        quat = rng.normal(size=4) * [1, 0.15, 0.15, 1]
        data.qpos[3:7] = quat / np.linalg.norm(quat)
        data.qpos[7:] = rng.uniform(-1.5, 1.5, model.nq - 7)
        mujoco.mj_forward(model, data)
        exact = min(
            mujoco.mj_geomDistance(model, data, int(g), flat_sim._floor, 1.0, None)
            for g in flat_sim._belly
        )
        if exact > 0:
            assert flat_sim.body_clearance() == pytest.approx(exact, abs=1e-9)
    mujoco.mj_resetData(model, data)


def test_body_clearance_follows_the_bumps_of_the_rugged_terrain() -> None:
    sim = HexapodSim(terrain=TERRAINS["rugged_carpet"])
    model, data = sim.model, sim.data
    for shift in ((0.0, 0.0), (3.3, -2.1), (-6.0, 4.5)):
        mujoco.mj_resetData(model, data)
        data.qpos[0], data.qpos[1] = shift
        data.qpos[2] += 0.05
        for _ in range(1500):  # zero commands: the robot settles onto its belly
            mujoco.mj_step(model, data)
        resting = sim.body_clearance()
        assert resting == pytest.approx(0.0, abs=0.002)
        data.qpos[2] += 0.04
        mujoco.mj_forward(model, data)
        assert sim.body_clearance() == pytest.approx(resting + 0.04, abs=1e-6)
    mujoco.mj_resetData(model, data)


def test_clearance_zero_only_forbids_touching(tripod: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(min_body_clearance=0.0))
    assert sim.rollout(tripod).body_too_low == 0
    assert sim.rollout(Constant(np.zeros(NUM_JOINTS))).body_too_low == 1.0


@pytest.mark.parametrize("bad", [-0.01, 0.5, float("nan")])
def test_min_body_clearance_is_validated(bad: float) -> None:
    with pytest.raises(ValueError, match="min_body_clearance"):
        SimConfig(min_body_clearance=bad)


def test_low_body_penalty_grows_with_the_time_spent_too_low() -> None:
    base = {
        "duration": 15.0, "forward": 2.0, "lateral": 0.0, "yaw": 0.0,
        "mean_height": 0.1, "min_clearance": 0.01, "upright": True, "diverged": False,
    }
    assert RolloutResult(**base, body_too_low=0.0).fitness == pytest.approx(2.0)
    assert RolloutResult(**base, body_too_low=0.01).fitness == pytest.approx(
        2.0 - LOW_BODY_PENALTY - LOW_BODY_WEIGHT * 0.01,
    )
    assert RolloutResult(**base, body_too_low=0.2).fitness < RolloutResult(
        **base, body_too_low=0.01,
    ).fitness


def test_command_range_reports_what_the_servos_were_sent(flat_sim: HexapodSim) -> None:
    flat_sim.rollout(Constant(np.full(NUM_JOINTS, 10.0)))
    lowest, highest = flat_sim.command_range
    np.testing.assert_allclose(highest, JOINT_LIMIT)
    np.testing.assert_allclose(lowest, JOINT_LIMIT)  # the ramp from 0 is skipped

    flat_sim.rollout(Constant(np.full(NUM_JOINTS, -1.0)))
    lowest, highest = flat_sim.command_range
    np.testing.assert_allclose(lowest, -1.0)
    np.testing.assert_allclose(highest, -1.0)  # 0 is never commanded


def test_rugged_terrain_is_large_enough_for_long_rollouts(tripod: OscillatorController) -> None:
    from hexapod.terrain import max_rollout_seconds  # noqa: PLC0415

    terrain = TERRAINS["rugged_carpet"]
    assert max_rollout_seconds(terrain) >= 30
    assert max_rollout_seconds(TERRAINS["flat"]) == float("inf")
    sim = HexapodSim(terrain=terrain)
    result = sim.rollout(tripod, 30.0)
    assert not result.failed
    assert result.duration >= 30.0 - 1e-9
    with pytest.raises(ValueError, match="at most"):
        sim.rollout(tripod, max_rollout_seconds(terrain) + 1)


def test_diverged_rollout_reports_when_it_failed(flat_sim: HexapodSim) -> None:
    def explode_at_six_seconds(sim: HexapodSim) -> None:
        if 6.0 <= sim.data.time < 6.02:
            sim.data.qvel[0] = 1e30

    result = flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)), on_step=explode_at_six_seconds)
    assert result.diverged
    assert result.duration == pytest.approx(6.04, abs=0.03)


@pytest.mark.parametrize("field", ["upper_leg_bricks", "lower_leg_bricks", "spine_spacer_bricks"])
def test_brick_counts_must_be_whole_numbers(field: str) -> None:
    with pytest.raises(ValueError, match="whole number"):
        HexapodConfig(**{field: 1.5})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, 10**400, "90", 400])
def test_rotations_must_be_plain_angles(bad: object) -> None:
    with pytest.raises(ValueError, match="degrees"):
        HexapodConfig(knee_rotation_deg=bad)


def test_absurdly_long_rollouts_are_rejected(flat_sim: HexapodSim) -> None:
    from hexapod.simulation import MAX_EVAL_SECONDS  # noqa: PLC0415

    with pytest.raises(ValueError, match="at most"):
        flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)), MAX_EVAL_SECONDS + 1)
    with pytest.raises(ValueError, match="at most"):
        flat_sim.rollout(Constant(np.zeros(NUM_JOINTS)), 1e308)


# --- foot switches, task S9 (experiments/surface_design.md 6; T62) -----------
#
# The six ``switch_*`` fields of a Scenario model a real foot switch on top of
# the ideal ``foot_contacts()``: a reading delay in control steps, a normal
# force threshold, a mounting offset (``geom_gap`` on the six feet: the switch
# is proud of the brick's edge and sees the floor first, the physics is not
# touched), random flips with their seed, and a debounce. At the defaults
# ``foot_switches()`` is ``foot_contacts()``, so every stored ``-contact``
# record replays bit for bit.

PROJECT = Path(__file__).resolve().parents[1]
CONTACT_CHAMPION = PROJECT / "runs" / "cvn-contact-diag-seed1-forever"  # read-only
SWITCH_DEFAULTS = {
    "switch_delay_steps": 0, "switch_threshold": 0.0, "switch_gap": 0.0, "switch_flip": 0.0,
    "switch_debounce": 1, "switch_seed": None,
}


def _readings(
    sim: HexapodSim, controller, scenario: Scenario = NOMINAL,  # noqa: ANN001
    duration: float = MIN_EVAL_SECONDS,
) -> tuple[RolloutResult, np.ndarray, np.ndarray]:
    """One rollout and, after every control step, what the switches and the
    ideal contacts read: (result, switches (steps, 6), contacts (steps, 6))."""
    switches: list[np.ndarray] = []
    contacts: list[np.ndarray] = []

    def watch(s: HexapodSim) -> None:
        switches.append(s.foot_switches().copy())
        contacts.append(s.foot_contacts().copy())

    result = sim.rollout(controller, duration, on_step=watch, scenario=scenario)
    return result, np.array(switches), np.array(contacts)


def _independent_foot_forces(sim: HexapodSim) -> np.ndarray:
    """The summed normal force on each foot from its active floor contacts,
    written out independently of ``HexapodSim.foot_forces``."""
    forces = np.zeros(len(LEG_NAMES))
    wrench = np.zeros(6)
    feet = list(sim._feet)
    for k in range(sim.data.ncon):
        contact = sim.data.contact[k]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if g1 in feet and sim._is_floor[g2]:
            foot = feet.index(g1)
        elif g2 in feet and sim._is_floor[g1]:
            foot = feet.index(g2)
        else:
            continue
        if contact.exclude:
            continue
        mujoco.mj_contactForce(sim.model, sim.data, k, wrench)
        forces[foot] += wrench[0]
    return forces


def test_switch_fields_default_to_the_ideal_switch_and_round_trip() -> None:
    for name, default in SWITCH_DEFAULTS.items():
        assert getattr(NOMINAL, name) == default, name
    assert FootSwitches(NOMINAL).ideal
    assert FootSwitches(Scenario(switch_gap=0.005)).ideal  # the gap acts on the model only
    for kwargs in ({"switch_delay_steps": 1}, {"switch_threshold": 0.5},
                   {"switch_flip": 0.01, "switch_seed": 3}, {"switch_debounce": 2}):
        assert not FootSwitches(Scenario(**kwargs)).ideal, kwargs
    widest = Scenario(
        switch_delay_steps=MAX_SWITCH_DELAY_STEPS, switch_threshold=MAX_SWITCH_THRESHOLD_N,
        switch_gap=MAX_SWITCH_GAP_M, switch_flip=MAX_SWITCH_FLIP, switch_debounce=MAX_SWITCH_DEBOUNCE,
        switch_seed=2**32 - 1,
    )
    assert Scenario.from_dict(json.loads(json.dumps(widest.to_dict()))) == widest
    assert Scenario(switch_seed=0).switch_seed == 0
    assert Scenario.from_dict({"switch_seed": None}) == NOMINAL
    assert tuple(widest.to_dict())[-6:] == tuple(SWITCH_DEFAULTS)
    # The ideal-at-defaults rule: nothing of a nominal scenario's dict changes
    # but the six new keys at the end.
    assert {k: v for k, v in NOMINAL.to_dict().items() if k.startswith("switch_")} == SWITCH_DEFAULTS


@pytest.mark.parametrize(
    ("bad", "name"),
    [
        ({"switch_delay_steps": -1}, "switch_delay_steps"),
        ({"switch_delay_steps": 1.0}, "switch_delay_steps"),
        ({"switch_delay_steps": True}, "switch_delay_steps"),
        ({"switch_delay_steps": MAX_SWITCH_DELAY_STEPS + 1}, "switch_delay_steps"),
        ({"switch_threshold": -0.1}, "switch_threshold"),
        ({"switch_threshold": float("nan")}, "switch_threshold"),
        ({"switch_threshold": True}, "switch_threshold"),
        ({"switch_threshold": MAX_SWITCH_THRESHOLD_N + 1}, "switch_threshold"),
        ({"switch_gap": -0.001}, "switch_gap"),
        ({"switch_gap": MAX_SWITCH_GAP_M + 0.001}, "switch_gap"),
        ({"switch_gap": float("inf")}, "switch_gap"),
        ({"switch_gap": "5mm"}, "switch_gap"),
        ({"switch_flip": -0.1, "switch_seed": 1}, "switch_flip"),
        ({"switch_flip": MAX_SWITCH_FLIP + 0.1, "switch_seed": 1}, "switch_flip"),
        ({"switch_flip": 0.1}, "switch_flip"),  # flips need a seed
        ({"switch_debounce": 0}, "switch_debounce"),
        ({"switch_debounce": 1.5}, "switch_debounce"),
        ({"switch_debounce": False}, "switch_debounce"),
        ({"switch_debounce": MAX_SWITCH_DEBOUNCE + 1}, "switch_debounce"),
        ({"switch_seed": -1}, "switch_seed"),
        ({"switch_seed": 2**32}, "switch_seed"),
        ({"switch_seed": 1.0}, "switch_seed"),
        ({"switch_seed": True}, "switch_seed"),
    ],
)
def test_switch_fields_are_validated(bad: dict, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Scenario(**bad)
    with pytest.raises(ValueError, match=name):
        Scenario.from_dict(bad)


def test_the_switch_pipeline_on_hand_sequences() -> None:
    # Two feet, ten samples: raw contact in, the sensor's reading out, one
    # sample per control step.
    raw = np.array([
        [0, 0], [1, 0], [1, 1], [0, 1], [1, 1], [1, 1], [0, 0], [1, 0], [1, 0], [1, 1],
    ], dtype=bool)

    def readings(scenario: Scenario, samples: np.ndarray = raw) -> np.ndarray:
        switches = FootSwitches(scenario, feet=samples.shape[1])
        return np.array([switches.read(k, sample) for k, sample in enumerate(samples)])

    np.testing.assert_array_equal(readings(NOMINAL), raw)
    # A delay of d steps: the first d readings are "up" (nothing sampled
    # yet), then every reading is the raw sample d steps earlier.
    for delay in (1, 2, 3):
        delayed = readings(Scenario(switch_delay_steps=delay))
        assert not delayed[:delay].any()
        np.testing.assert_array_equal(delayed[delay:], raw[:-delay])
    # A debounce of n: the reading changes only once the last n samples
    # agree, and starts "up" until they first do.
    np.testing.assert_array_equal(
        readings(Scenario(switch_debounce=2)),
        np.array([[0, 0], [0, 0], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0], [1, 0], [1, 0]],
                 dtype=bool),
    )
    np.testing.assert_array_equal(
        readings(Scenario(switch_debounce=3)),
        np.array([[0, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 0], [1, 0]],
                 dtype=bool),
    )
    # Debounce first, then the delay: the delayed reading is the debounced one.
    both = readings(Scenario(switch_debounce=2, switch_delay_steps=1))
    debounced = readings(Scenario(switch_debounce=2))
    assert not both[0].any()
    np.testing.assert_array_equal(both[1:], debounced[:-1])
    # Flips: reproducible per seed, at the asked rate, and never without a seed.
    many = np.tile(raw, (400, 1))
    a = readings(Scenario(switch_flip=0.5, switch_seed=3), many)
    b = readings(Scenario(switch_flip=0.5, switch_seed=3), many)
    c = readings(Scenario(switch_flip=0.5, switch_seed=4), many)
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()
    assert 0.45 < (a != many).mean() < 0.55
    assert 0.005 < (readings(Scenario(switch_flip=0.01, switch_seed=5), many) != many).mean() < 0.02
    assert readings(Scenario(switch_flip=0.5, switch_seed=3), many).shape == many.shape
    # A reading is one sample per control step: asked twice for the same
    # step, the switches answer the same without sampling again.
    switches = FootSwitches(Scenario(switch_delay_steps=1), feet=2)
    first = switches.read(0, raw[1])
    again = switches.read(0, raw[2])
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(switches.read(1, raw[2]), raw[1])
    # Readings are the caller's: changing one does not change the next.
    reading = switches.read(2, raw[3])
    reading[:] = True
    np.testing.assert_array_equal(switches.read(3, raw[4]), raw[3])
    # Outside a rollout the simulator's switches are the ideal contacts.
    sim = HexapodSim()
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    np.testing.assert_array_equal(sim.foot_switches(), sim.foot_contacts())
    assert sim.foot_switches().dtype == bool


def test_ideal_switches_reproduce_the_contact_champion_bit_for_bit() -> None:
    """T62: at the defaults the contact network reads exactly
    ``foot_contacts()``, so the stored record of a ``-contact`` champion
    (written before the switch fields existed) replays ``==``."""
    if not (CONTACT_CHAMPION / "best.json").exists():
        pytest.skip(f"{CONTACT_CHAMPION} is not available")
    record = json.loads((CONTACT_CHAMPION / "best.json").read_text())
    spec, genome = load_champion(CONTACT_CHAMPION)
    assert spec.controller == "neural-legs-contact"
    assert spec.duration == 15
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for name in ("linoleum", "carpet"):
        stored = record["terrains"][name]
        sim = HexapodSim(spec.morphology, spec.terrain(name), spec.sim)
        controller = make_controller(spec.controller, params, sim.control_dt)
        result, switches, contacts = _readings(sim, controller, duration=spec.duration)
        np.testing.assert_array_equal(switches, contacts)
        assert switches.any() and not switches.all()  # a walking gait: feet up and down
        for field in ("fitness", "forward", "min_clearance", "min_leg_gap"):
            assert getattr(result, field) == stored[field], (name, field)


def test_the_switch_gap_leaves_the_physics_bit_identical(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    """T62: ``switch_gap`` goes into ``geom_gap`` of the six feet (margin
    0): MuJoCo lists the contacts inside the gap but keeps them out of the
    solver, so the physics is ``==`` while the switch reads the floor
    before the brick touches it (surface_design.md 0, verified)."""
    feet = np.array(flat_sim._feet)
    model = flat_sim.model
    assert (model.geom_gap == 0).all() and (model.geom_margin == 0).all()
    path: list[np.ndarray] = []
    ideal: list[np.ndarray] = []

    def watch_plain(s: HexapodSim) -> None:
        path.append(s.data.qpos.copy())
        ideal.append(s.foot_switches().copy())

    plain = flat_sim.rollout(tripod, on_step=watch_plain)
    ideal = np.array(ideal)
    gapped: list[np.ndarray] = []
    seen: list[tuple[np.ndarray, float, float]] = []
    switches: list[np.ndarray] = []
    contacts: list[np.ndarray] = []

    def watch(s: HexapodSim) -> None:
        gapped.append(s.data.qpos.copy())
        others = np.delete(model.geom_gap, feet)
        seen.append((model.geom_gap[feet].copy(), float(others.max()), float(model.geom_margin.max())))
        switches.append(s.foot_switches().copy())
        contacts.append(s.foot_contacts().copy())

    proud = flat_sim.rollout(tripod, on_step=watch, scenario=Scenario(switch_gap=0.005))
    assert proud == plain
    np.testing.assert_array_equal(np.array(gapped), np.array(path))  # every step, every joint
    assert (model.geom_gap == 0).all() and (model.geom_margin == 0).all()  # restored
    assert all((gap == 0.005).all() and others == 0.0 and margin == 0.0
               for gap, others, margin in seen)
    switches, contacts = np.array(switches), np.array(contacts)
    # Every foot that touched without the gap still does; some read "down"
    # from inside the gap, and the ideal contacts see the gap too (they read
    # the same contact list).
    assert not (ideal & ~switches).any()
    assert (switches & ~ideal).any()
    np.testing.assert_array_equal(switches, contacts)
    assert switches.mean() > ideal.mean()
    assert flat_sim.rollout(tripod) == plain
    # The widest gap is allowed and a gap of 0 writes nothing new.
    assert flat_sim.rollout(tripod, scenario=Scenario(switch_gap=MAX_SWITCH_GAP_M)) == plain
    assert (model.geom_gap == 0).all()


def test_a_delay_shifts_the_readings_by_whole_control_steps(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    """T62: a 1-step delay shifts the readings by one step (and a CPG, which
    never reads the switches, walks exactly as before)."""
    plain, ideal, _ = _readings(flat_sim, tripod)
    assert ideal.any() and not ideal.all()
    for delay in (1, 2):
        result, delayed, contacts = _readings(flat_sim, tripod, Scenario(switch_delay_steps=delay))
        assert result == plain
        np.testing.assert_array_equal(contacts, ideal)
        assert not delayed[:delay].any()
        np.testing.assert_array_equal(delayed[delay:], ideal[:-delay])
        assert (delayed != ideal).mean() > 0.005  # a walking gait: some readings move
    # The ring buffer is the rollout's: a second rollout starts afresh.
    _, first, _ = _readings(flat_sim, tripod, Scenario(switch_delay_steps=1))
    _, second, _ = _readings(flat_sim, tripod, Scenario(switch_delay_steps=1))
    np.testing.assert_array_equal(first, second)


def test_the_threshold_reads_the_normal_force_of_the_foot(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    forces: list[np.ndarray] = []
    checked: list[np.ndarray] = []

    def record(s: HexapodSim) -> None:
        forces.append(s.foot_forces().copy())
        checked.append(_independent_foot_forces(s))

    plain = flat_sim.rollout(tripod, on_step=record)
    forces_plain = np.array(forces)
    np.testing.assert_array_equal(forces_plain, np.array(checked))
    assert forces_plain.shape[1] == len(LEG_NAMES) and (forces_plain >= 0).all()
    assert (forces_plain > 0).any()
    # A threshold in the middle of the stance forces: exactly the feet at or
    # above it read "down"; none that is off the floor; the light touches go.
    threshold = float(np.median(forces_plain[forces_plain > 0]))
    forces.clear()
    checked.clear()
    switches: list[np.ndarray] = []
    contacts: list[np.ndarray] = []

    def watch(s: HexapodSim) -> None:
        record(s)
        switches.append(s.foot_switches().copy())
        contacts.append(s.foot_contacts().copy())

    result = flat_sim.rollout(tripod, on_step=watch, scenario=Scenario(switch_threshold=threshold))
    assert result == plain
    switches, contacts = np.array(switches), np.array(contacts)
    np.testing.assert_array_equal(np.array(forces), forces_plain)
    np.testing.assert_array_equal(switches, forces_plain >= threshold)
    assert not (switches & ~contacts).any()
    assert switches.sum() < contacts.sum()
    # Above every stance force nothing reads down; a hair above zero reads
    # the feet that carry any force at all.
    _, none, _ = _readings(flat_sim, tripod, Scenario(switch_threshold=MAX_SWITCH_THRESHOLD_N))
    assert not none.any()
    _, hair, _ = _readings(flat_sim, tripod, Scenario(switch_threshold=1e-9))
    np.testing.assert_array_equal(hair, forces_plain >= 1e-9)
    # Lifted off the floor, no foot carries force.
    mujoco.mj_resetData(flat_sim.model, flat_sim.data)
    flat_sim.data.qpos[2] += 1.0
    mujoco.mj_forward(flat_sim.model, flat_sim.data)
    np.testing.assert_array_equal(flat_sim.foot_forces(), 0.0)


def test_switch_flips_are_reproducible_per_seed(
    flat_sim: HexapodSim, tripod: OscillatorController,
) -> None:
    plain, ideal, _ = _readings(flat_sim, tripod)
    noisy = Scenario(switch_flip=0.3, switch_seed=5)
    first, a, _ = _readings(flat_sim, tripod, noisy)
    second, b, _ = _readings(flat_sim, tripod, noisy)
    assert first == second == plain
    np.testing.assert_array_equal(a, b)
    _, c, _ = _readings(flat_sim, tripod, Scenario(switch_flip=0.3, switch_seed=6))
    assert (a != c).any()
    assert 0.25 < (a != ideal).mean() < 0.35
    # The seed alone changes nothing: without flips the readings are ideal.
    _, quiet, _ = _readings(flat_sim, tripod, Scenario(switch_seed=5))
    np.testing.assert_array_equal(quiet, ideal)


def test_the_contact_network_reads_the_realistic_switches() -> None:
    kind = "neural-legs-contact"
    encoding = encoding_for(kind, "none")
    params = encoding.decode(np.random.default_rng(10).uniform(-1, 1, encoding.size))
    sim = HexapodSim()

    def run(scenario: Scenario) -> tuple[RolloutResult, np.ndarray]:
        controller = make_controller(kind, params, sim.control_dt)
        inputs: list[np.ndarray] = []
        result = sim.rollout(
            controller, on_step=lambda s: inputs.append(controller._feet.copy()),  # noqa: ARG005
            scenario=scenario,
        )
        return result, np.array(inputs)

    plain, seen = run(NOMINAL)
    again, seen_again = run(NOMINAL)
    assert again == plain
    np.testing.assert_array_equal(seen_again, seen)
    assert (seen == 1.0).any() and (seen == -1.0).any()
    # A delayed switch feeds the network other inputs from the landing on;
    # the rollout stays deterministic.
    delayed, seen_delayed = run(Scenario(switch_delay_steps=1))
    assert (seen_delayed != seen).any()
    assert run(Scenario(switch_delay_steps=1))[0] == delayed
    # So does a switch proud of the edge, a threshold, or a flipping one.
    for scenario in (Scenario(switch_gap=0.005), Scenario(switch_threshold=2.0),
                     Scenario(switch_flip=0.1, switch_seed=1), Scenario(switch_debounce=2)):
        once, inputs = run(scenario)
        assert run(scenario)[0] == once, scenario
        assert inputs.shape == seen.shape
    # ... and the nominal rollout is unchanged afterwards.
    assert run(NOMINAL)[0] == plain
