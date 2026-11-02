"""Servo model, delay, payload, soft start, steering, delayed measurement,
race timing, scenarios and calibration files."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hexapod import simulation
from hexapod.calibration import Calibration, load_calibration
from hexapod.controller import GaitEncoding, OscillatorController, make_controller
from hexapod.morphology import NUM_JOINTS
from hexapod.simulation import (
    MAX_STEERING,
    NOMINAL,
    SERVO_MAX_SPEED,
    HexapodSim,
    Scenario,
    SimConfig,
)
from hexapod.terrain import TERRAINS

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tripod() -> OscillatorController:
    encoding = GaitEncoding("bilateral")
    return OscillatorController(encoding.decode(encoding.prior()))


def _gene(value: float, low: float, high: float) -> float:
    return 2 * (value - low) / (high - low) - 1


def _start_pose(sim: HexapodSim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Core position, forward and left unit vectors on the floor at t = 0."""
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    forward = sim.data.xmat[sim.core_body].reshape(3, 3)[:2, 1].copy()
    forward /= np.linalg.norm(forward)
    return sim.data.xpos[sim.core_body][:2].copy(), forward, np.array([-forward[1], forward[0]])


@pytest.fixture(scope="module")
def drifting() -> OscillatorController:
    """A walking tripod whose right legs swing less, so it curves right."""
    encoding = GaitEncoding("none")
    genome = encoding.prior()
    genome[encoding.gene_names.index("duty")] = _gene(0.5, 0.35, 0.8)
    for leg in ("L1", "L2", "L3", "R1", "R2", "R3"):
        hip = 0.9 if leg.startswith("L") else 0.6
        genome[encoding.gene_names.index(f"hip_amp_{leg}")] = _gene(hip, 0, 1.3)
        genome[encoding.gene_names.index(f"knee_amp_{leg}")] = _gene(0.8, 0, 1.5)
    return OscillatorController(encoding.decode(genome))


# --- servo model ------------------------------------------------------------- #


def test_default_servo_is_arieles_hinge() -> None:
    sim = HexapodSim()
    for actuator in sim._actuators:
        assert sim.model.actuator_gainprm[actuator, 0] == 1.0
        np.testing.assert_allclose(sim.model.actuator_biasprm[actuator, :3], [0, -1, -1])
        assert not sim.model.actuator_forcelimited[actuator]


def test_servo_model_and_strength_scaling() -> None:
    config = SimConfig(servo_kp=12.0, servo_kv=0.3, servo_torque_limit=1.32)
    sim = HexapodSim(config=config)
    for actuator in sim._actuators:
        assert sim.model.actuator_gainprm[actuator, 0] == 12.0
        np.testing.assert_allclose(sim.model.actuator_biasprm[actuator, 1:3], [-12.0, -0.3])
        assert sim.model.actuator_forcelimited[actuator]
        np.testing.assert_allclose(sim.model.actuator_forcerange[actuator], [-1.32, 1.32])
    sim.set_servo_strength(0.5)
    assert sim.model.actuator_gainprm[sim._actuators[0], 0] == 6.0
    np.testing.assert_allclose(sim.model.actuator_forcerange[sim._actuators[0]], [-0.66, 0.66])


def test_torque_limit_caps_actuator_force(tripod: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(servo_kp=20.0, servo_kv=0.3, servo_torque_limit=0.5))
    peaks = []
    sim.rollout(tripod, on_step=lambda s: peaks.append(np.abs(s.data.actuator_force).max()))
    assert max(peaks) <= 0.5 + 1e-9


def test_torque_falls_to_zero_at_the_no_load_speed(
    tripod: OscillatorController, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stiff = SimConfig(servo_kp=12.0, servo_kv=0.25, servo_torque_limit=1.32)

    def peak_speed() -> float:
        sim = HexapodSim(terrain=TERRAINS["linoleum"], config=stiff)
        peaks = []
        sim.rollout(tripod, on_step=lambda s: peaks.append(
            np.abs(s.data.qvel[s._servo_dofs]).max()))
        # The line is undone after the rollout.
        np.testing.assert_allclose(sim.model.actuator_forcerange[sim._actuators],
                                   np.tile([-1.32, 1.32], (NUM_JOINTS, 1)))
        return max(peaks)

    assert peak_speed() < 1.25 * SERVO_MAX_SPEED
    # A plain torque clamp (stall torque at any speed) drives hinges far faster.
    monkeypatch.setattr(HexapodSim, "_limit_torque_by_speed", lambda self: None)
    assert peak_speed() > 2 * SERVO_MAX_SPEED


def test_stiffer_servo_tracks_commands_better(tripod: OscillatorController) -> None:
    def swing(config: SimConfig) -> float:
        sim = HexapodSim(config=config)
        hip = sim.model.joint("robot1_L1_hip_servo").qposadr[0]
        angles = []
        sim.rollout(tripod, on_step=lambda s: angles.append(s.data.qpos[hip]))
        return float(np.ptp(angles[100:]))

    assert swing(SimConfig(servo_kp=12.0, servo_kv=0.2)) > 2 * swing(SimConfig())


# --- delay, payload ------------------------------------------------------------ #


def test_control_delay_shifts_the_commands(tripod: OscillatorController) -> None:
    def ctrl_trace(config: SimConfig) -> np.ndarray:
        sim = HexapodSim(config=config)
        trace = []
        sim.rollout(tripod, on_step=lambda s: trace.append(s.data.ctrl.copy()))
        return np.array(trace)

    prompt = ctrl_trace(SimConfig())
    late = ctrl_trace(SimConfig(control_delay=0.06))  # 3 control steps
    np.testing.assert_allclose(late[3:], prompt[:-3])
    assert np.all(late[:3] == 0)


def test_control_delay_has_physics_step_resolution(
    tripod: OscillatorController, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """30 ms = one 20 ms control step plus five 2 ms physics steps: each
    command reaches the servo halfway through the next control step."""
    real_step = mujoco.mj_step

    def sent(config: SimConfig) -> list[tuple[np.ndarray, int]]:
        sim = HexapodSim(config=config)
        calls = []

        def spy(model: mujoco.MjModel, data: mujoco.MjData, nstep: int = 1) -> None:
            calls.append((data.ctrl[sim._actuators].copy(), nstep))
            real_step(model, data, nstep)

        with monkeypatch.context() as patch:
            patch.setattr(mujoco, "mj_step", spy)
            sim.rollout(tripod)
        return calls

    commands = [ctrl for ctrl, nstep in sent(SimConfig()) if nstep == 10]
    late = sent(SimConfig(control_delay=0.03))
    assert len(late) == 2 * len(commands)
    zero = np.zeros(NUM_JOINTS)
    for j in range(len(commands)):
        (first, n_first), (second, n_second) = late[2 * j], late[2 * j + 1]
        assert (n_first, n_second) == (5, 5)
        np.testing.assert_array_equal(first, commands[j - 2] if j >= 2 else zero)
        np.testing.assert_array_equal(second, commands[j - 1] if j >= 1 else zero)


def test_payload_adds_mass_to_the_core_and_is_restored() -> None:
    sim = HexapodSim(config=SimConfig(payload_mass=0.4))
    assert sim.model.body_mass[sim.core_body] == pytest.approx(1.4)
    sim.set_payload(0.1)
    assert sim.model.body_mass[sim.core_body] == pytest.approx(1.5)
    sim.set_payload(0.0)
    assert sim.model.body_mass[sim.core_body] == pytest.approx(1.4)


def test_payload_scales_the_core_inertia_with_its_mass() -> None:
    plain = HexapodSim()
    inertia = plain.model.body_inertia[plain.core_body].copy()
    sim = HexapodSim(config=SimConfig(payload_mass=0.4))
    np.testing.assert_allclose(sim.model.body_inertia[sim.core_body], inertia * 1.4)
    sim.set_payload(0.1)
    np.testing.assert_allclose(sim.model.body_inertia[sim.core_body], inertia * 1.5)


def test_heavier_robot_walks_lower(tripod: OscillatorController) -> None:
    light = HexapodSim().rollout(tripod)
    heavy = HexapodSim(config=SimConfig(payload_mass=0.8)).rollout(tripod)
    assert heavy.mean_height < light.mean_height


# --- soft start, steering, delayed measurement, race clock ------------------------ #


def test_soft_start_holds_the_gait_centre_at_t0(tripod: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(soft_start=2.0, max_joint_speed=None))
    first = []
    sim.rollout(tripod, on_step=lambda s: first.append(s.data.ctrl.copy()) if not first else None)
    centre = tripod.params.offset.reshape(NUM_JOINTS) * sim.servo_signs
    np.testing.assert_allclose(first[0], np.clip(centre, -np.pi / 2, np.pi / 2), atol=1e-9)


def test_soft_start_follows_a_cosine_ramp(tripod: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(soft_start=2.0, max_joint_speed=None))
    sent = []
    sim.rollout(tripod, on_step=lambda s: sent.append(s.data.ctrl[s._actuators].copy()))
    centre = tripod.params.offset.reshape(NUM_JOINTS)
    for t, ramp in ((0.5, 0.5 * (1 - np.cos(np.pi / 4))), (1.0, 0.5), (3.0, 1.0)):
        wanted = np.clip(centre + ramp * (tripod(t) - centre), -np.pi / 2, np.pi / 2)
        np.testing.assert_allclose(sent[round(t / sim.control_dt)], sim.servo_signs * wanted,
                                   atol=1e-9)


def test_steering_keeps_a_curving_gait_straight(drifting: OscillatorController) -> None:
    open_loop = HexapodSim().rollout(drifting, 20.0)
    steered = HexapodSim(config=SimConfig(steering_gain=2.0)).rollout(drifting, 20.0)
    assert abs(open_loop.yaw) > 0.15  # it really curves without steering
    assert abs(steered.yaw) < abs(open_loop.yaw) / 3
    assert abs(steered.lateral) < abs(open_loop.lateral)


def test_steering_is_capped(drifting: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(steering_gain=100.0, max_joint_speed=None))
    hips = []
    sim.rollout(drifting, on_step=lambda s: hips.append(s.data.ctrl[sim._actuators[0]]))
    centre, amp = drifting.params.offset[0, 0], drifting.params.amplitude[0, 0]
    assert np.max(np.abs(np.array(hips) - centre)) <= amp * (1 + MAX_STEERING) + 1e-6


def test_measure_from_moves_only_the_start_point(drifting: OscillatorController) -> None:
    sim = HexapodSim()
    positions = []
    full = sim.rollout(
        drifting, on_step=lambda s: positions.append(s.data.xpos[s.core_body][:2].copy()),
    )
    late = HexapodSim(config=SimConfig(measure_from=2.0)).rollout(drifting)

    # The course stays the t = 0 heading, so a heading error built up before
    # 2 s still shows as drift and yaw.
    _, forward, left = _start_pose(sim)
    start = positions[round(2.0 / sim.control_dt) - 1]  # where it is when the clock reads 2 s
    moved = positions[-1] - start
    assert late.forward == pytest.approx(moved @ forward, abs=1e-9)
    assert late.lateral == pytest.approx(moved @ left, abs=1e-9)
    assert late.yaw == full.yaw
    assert abs(full.yaw) > 0.15
    assert late.forward < full.forward
    assert late.measured_from == pytest.approx(2.0)
    assert late.speed == pytest.approx(late.forward / (late.duration - 2.0))
    assert full.speed == pytest.approx(full.forward / full.duration)


def test_time_to_3m_is_the_race_clock(
    tripod: OscillatorController, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert HexapodSim().rollout(tripod, 15.0).time_to_3m is None  # 3 m is too far for it
    # The tripod prior walks about 1 m in 40 s: race it over 0.5 m instead.
    monkeypatch.setattr(simulation, "RACE_DISTANCE", 0.5)
    sim = HexapodSim()
    start, forward, _ = _start_pose(sim)
    ahead = []
    result = sim.rollout(
        tripod, 40.0,
        on_step=lambda s: ahead.append((s.data.xpos[s.core_body][:2] - start) @ forward),
    )
    crossed = next(i for i, distance in enumerate(ahead) if distance >= 0.5)
    assert result.time_to_3m == pytest.approx((crossed + 1) * sim.control_dt, abs=1e-9)
    assert result.time_to_3m < 40.0


# --- scenarios ------------------------------------------------------------------- #


def test_scenarios_are_temporary(tripod: OscillatorController) -> None:
    sim = HexapodSim(terrain=TERRAINS["carpet"])
    before = (
        sim.model.geom_friction[sim._floor].copy(),
        sim.model.actuator_gainprm[sim._actuators, 0].copy(),
        float(sim.model.body_mass[sim.core_body]),
    )
    nominal = sim.rollout(tripod)
    perturbed = sim.rollout(tripod, scenario=Scenario(
        friction_scale=0.6, servo_scale=1.3, extra_delay=0.04, extra_payload=0.3, phase=0.25,
    ))
    after = (
        sim.model.geom_friction[sim._floor].copy(),
        sim.model.actuator_gainprm[sim._actuators, 0].copy(),
        float(sim.model.body_mass[sim.core_body]),
    )
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2] == after[2]
    assert perturbed != nominal
    assert sim.rollout(tripod) == nominal


def test_scenario_perturbations_take_effect(tripod: OscillatorController) -> None:
    sim = HexapodSim(terrain=TERRAINS["carpet"], config=SimConfig(servo_torque_limit=1.0))
    inertia = sim.model.body_inertia[sim.core_body].copy()

    def run(scenario: Scenario) -> tuple[dict, np.ndarray]:
        seen, sent = {}, []

        def look(s: HexapodSim) -> None:
            sent.append(s.data.ctrl[s._actuators].copy())
            seen.setdefault("friction", float(s.model.geom_friction[s._floor, 0]))
            seen.setdefault("kp", float(s.model.actuator_gainprm[s._actuators[0], 0]))
            seen.setdefault("kv", float(-s.model.actuator_biasprm[s._actuators[0], 2]))
            seen.setdefault("stall", s._stall_torque)
            seen.setdefault("mass", float(s.model.body_mass[s.core_body]))
            seen.setdefault("inertia", s.model.body_inertia[s.core_body].copy())

        sim.rollout(tripod, on_step=look, scenario=scenario)
        return seen, np.array(sent)

    _, prompt = run(NOMINAL)
    seen, late = run(Scenario(friction_scale=0.5, servo_scale=1.5, extra_delay=0.04,
                              extra_payload=0.3))
    assert seen["friction"] == pytest.approx(0.9 * 0.5)
    assert (seen["kp"], seen["kv"], seen["stall"]) == pytest.approx((1.5, 1.5, 1.5))
    assert seen["mass"] == pytest.approx(1.3)
    np.testing.assert_allclose(seen["inertia"], inertia * 1.3)
    np.testing.assert_allclose(late[2:], prompt[:-2])  # 40 ms = two control steps late
    assert np.all(late[:2] == 0)


def test_half_cycle_start_mirrors_the_drift(tripod: OscillatorController) -> None:
    sim = HexapodSim()
    early = sim.rollout(tripod, scenario=NOMINAL)
    late = sim.rollout(tripod, scenario=Scenario(phase=0.5))
    assert late.lateral == pytest.approx(-early.lateral, abs=1e-9)
    assert late.yaw == pytest.approx(-early.yaw, abs=1e-9)


def test_nacpg_supports_start_phase() -> None:
    encoding = GaitEncoding("bilateral")
    params = encoding.decode(encoding.prior())
    sim = HexapodSim()
    controller = make_controller("nacpg", params, sim.control_dt)
    assert sim.rollout(controller, scenario=Scenario(phase=0.5)) != sim.rollout(controller)


class _CountingController:
    """Wraps a controller and counts its calls since the last reset."""

    def __init__(self, inner: object) -> None:
        self.inner, self.calls = inner, 0

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def reset(self) -> None:
        self.inner.reset()
        self.calls = 0

    def __call__(self, t: float) -> np.ndarray:
        self.calls += 1
        return self.inner(t)


def test_nacpg_start_phase_uses_the_frequency_it_runs_at() -> None:
    encoding = GaitEncoding("bilateral")
    genome = encoding.prior()
    genome[encoding.gene_names.index("frequency")] = 1.0  # 2 Hz gene; NaCPG runs at 1.2 Hz
    params = encoding.decode(genome)
    sim = HexapodSim()
    controller = make_controller("nacpg", params, sim.control_dt)
    assert controller.frequency < params.frequency

    hip = np.array([controller(0.0)[0] for _ in range(400)])[100:]  # after the transient
    rising = np.flatnonzero((hip[:-1] < hip.mean()) & (hip[1:] >= hip.mean()))
    period = float(np.mean(np.diff(rising)))  # control steps per cycle as it runs

    counting = _CountingController(controller)
    first = []
    sim.rollout(counting, scenario=Scenario(phase=0.5),
                on_step=lambda s: first.append(counting.calls) if not first else None)
    skipped = first[0] - 1  # calls before the first control step
    assert skipped / period == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize(
    ("field", "value"),
    [("servo_kp", 0.0), ("servo_kv", -1.0), ("servo_torque_limit", 0.0),
     ("control_delay", 2.0), ("payload_mass", -0.1), ("soft_start", float("nan")),
     ("steering_gain", -1.0), ("measure_from", 11.0), ("control_hz", True),
     ("payload_mass", False), ("servo_kp", None), ("servo_armature", -0.001),
     ("servo_frictionloss", 10.0)],
)
def test_sim_config_validates_the_new_settings(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        SimConfig(**{field: value})


# --- tripod encoding ------------------------------------------------------------- #


def test_tripod_encoding_has_seven_shared_genes() -> None:
    encoding = GaitEncoding("tripod")
    assert encoding.size == 7
    rng = np.random.default_rng(0)
    params = encoding.decode(rng.uniform(-1, 1, 7))
    assert np.all(params.amplitude == params.amplitude[0])
    assert np.all(params.offset == params.offset[0])
    np.testing.assert_allclose(params.leg_phase, [0, np.pi, 0, np.pi, 0, np.pi])


# --- calibration file ------------------------------------------------------------ #


def test_example_calibration_changes_nothing() -> None:
    calibration = load_calibration(PROJECT / "calibration.example.json")
    assert calibration.apply_to_sim(SimConfig()) == SimConfig()
    for terrain in TERRAINS.values():
        assert calibration.apply_to_terrain(terrain) == terrain
    # It holds measurements only: a run's design settings are left alone.
    design = SimConfig(foot_friction_scale=2.0, min_body_clearance=0.03, steering_gain=2.0)
    assert calibration.apply_to_sim(design) == design


def test_calibration_round_trips_through_a_run_record(tmp_path: Path) -> None:
    path = tmp_path / "lab.json"
    path.write_text(json.dumps({"servo_kp": 12.0, "servo_torque_limit": None,
                                "terrain_friction": {"carpet": 0.7}}))
    calibration = load_calibration(path)
    assert Calibration.from_dict(json.loads(json.dumps(calibration.to_dict()))) == calibration


def test_calibration_applies_measured_values(tmp_path: Path) -> None:
    path = tmp_path / "lab.json"
    path.write_text(json.dumps({
        "_note": "measured on 2026-10-01",
        "servo_kp": 12.0, "servo_torque_limit": 1.32, "payload_mass": 0.25,
        "terrain_friction": {"_note": "tilt test", "linoleum": 0.3},
    }))
    calibration = load_calibration(path)
    sim = calibration.apply_to_sim(SimConfig(min_body_clearance=0.03))
    assert (sim.servo_kp, sim.servo_torque_limit, sim.payload_mass) == (12.0, 1.32, 0.25)
    assert sim.min_body_clearance == 0.03  # untouched settings stay
    assert calibration.apply_to_terrain(TERRAINS["linoleum"]).friction == 0.3
    assert calibration.apply_to_terrain(TERRAINS["carpet"]) == TERRAINS["carpet"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"servo_gain": 3}, "unknown calibration keys"),
        ({"terrain_friction": {"ice": 0.1}}, "unknown terrains"),
        ({"terrain_friction": {"carpet": -1}}, "positive"),
        ({"terrain_friction": {"carpet": True}}, "positive"),
        ({"terrain_friction": [0.3]}, "terrain_friction must be"),
        ({"servo_kp": -2}, "servo_kp"),
        ({"servo_kp": None}, "servo_kp must be a number"),
        ({"servo_kv": "0.2"}, "servo_kv must be a number"),
        ({"control_hz": True}, "control_hz must be a number"),
        ([1, 2], "JSON object"),
    ],
)
def test_bad_calibration_files_are_rejected(tmp_path: Path, content: object, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match=message):
        load_calibration(path)
    with pytest.raises(ValueError, match="cannot read"):
        load_calibration(tmp_path / "missing.json")


# --- servo gearbox ---------------------------------------------------------------- #


def test_gearbox_defaults_leave_arieles_hinge_alone() -> None:
    plain = HexapodSim()
    assert np.all(plain.model.dof_armature == 0)
    assert np.all(plain.model.dof_frictionloss == 0)


def test_gearbox_is_added_to_the_twelve_hinges_only() -> None:
    sim = HexapodSim(config=SimConfig(servo_armature=0.005, servo_frictionloss=0.1))
    hinges = np.zeros(sim.model.nv, dtype=bool)
    hinges[sim._servo_dofs] = True
    assert hinges.sum() == NUM_JOINTS
    np.testing.assert_allclose(sim.model.dof_armature[hinges], 0.005)
    np.testing.assert_allclose(sim.model.dof_frictionloss[hinges], 0.1)
    assert np.all(sim.model.dof_armature[~hinges] == 0)  # the free body is untouched
    assert np.all(sim.model.dof_frictionloss[~hinges] == 0)


def test_a_gearbox_slows_a_stiff_servo(tripod: OscillatorController) -> None:
    stiff = dict(servo_kp=13.0, servo_kv=0.23, servo_torque_limit=1.32)

    def peak_knee_speed(config: SimConfig) -> float:
        sim = HexapodSim(terrain=TERRAINS["linoleum"], config=config)
        knees = sim._servo_dofs[1::2]
        peaks = []
        sim.rollout(tripod, on_step=lambda s: peaks.append(np.abs(s.data.qvel[knees]).max()))
        return max(peaks)

    bare = peak_knee_speed(SimConfig(**stiff))
    geared = peak_knee_speed(SimConfig(**stiff, servo_armature=0.005, servo_frictionloss=0.1))
    assert geared < bare


def test_geared_servo_file_loads() -> None:
    calibration = load_calibration(PROJECT / "experiments" / "geared_servo.json")
    sim = calibration.apply_to_sim(SimConfig())
    assert (sim.servo_armature, sim.servo_frictionloss) == (0.005, 0.1)
    assert sim.servo_torque_limit == 1.32


def test_walking_off_the_floor_after_the_finish_keeps_the_race_time(
    tripod: OscillatorController, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A tiny bumpy floor (edge 5 cm from the start) and a 2 cm race.
    monkeypatch.setattr(simulation, "RUGGED_SIZE_M", 1.6)
    monkeypatch.setattr(simulation, "RACE_DISTANCE", 0.02)
    result = HexapodSim(terrain=TERRAINS["rugged_carpet"]).rollout(tripod)
    assert result.off_terrain
    assert result.failed and result.fitness == simulation.FAILURE_FITNESS
    assert result.time_to_3m is not None
    assert result.time_to_3m < result.duration
