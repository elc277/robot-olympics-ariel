"""IMU conversion, tilt filter and RAW mode, against the simulator. Signs are tested three
ways: on poses against the training controller's own arithmetic; through a full rollout;
and by flipping each sign in the conversion and requiring these same tests to fail."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from bridge import dryrun, imu as imu_module
from bridge.fake_hw import FakeBus, FakeLsm6ds33, encode_burst
from bridge.gait import GYRO_SCALE, HEADING_SCALE, TILT_SCALE, load_gait
from bridge.hardware import Lsm6ds33
from bridge.imu import ImuConverter, ImuFilter, ImuScale, estimate_mount, is_at_rest, is_frozen, snap_mount
from bridge.mapping import ImuConfig
from hexapod.controller import NeuralController, NeuralParams
from hexapod.simulation import HexapodSim
from hexapod.terrain import TERRAINS

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "gaits" / "race-ds-legs.json"
CPG = ROOT / "gaits" / "speed-geared-steer2.json"
DT = 0.02
SCALE = ImuScale(0.488e-3, math.radians(0.035))
IDENTITY = np.eye(3)
# A mount unlike the identity: chip x = body forward, chip y = body up, chip z = body right.
MOUNT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rotation(axis: str, angle: float) -> np.ndarray:
    """Body to world: a right-handed rotation about the body's own axis, from level."""
    c, s = math.cos(angle), math.sin(angle)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def training_reads(world_from_body: np.ndarray, body_rate: np.ndarray, *, heading_steps: int = 1) -> np.ndarray:
    """The simulator's six normalised IMU inputs, from the training controller itself."""
    controller = NeuralController(NeuralParams(np.zeros((1, 8)), np.zeros(1), np.zeros((12, 1)), np.zeros(12), None))
    controller.reset()
    data = SimpleNamespace(
        xmat=[world_from_body.reshape(9)],
        cvel=[np.concatenate([world_from_body @ body_rate, np.zeros(3)])],
    )
    sim = SimpleNamespace(data=data, core_body=0)
    controller.observe(sim)
    return controller._sensors  # noqa: SLF001 - the simulator's convention is the point


def chip_reading(world_from_body: np.ndarray, body_rate: np.ndarray, mount: np.ndarray = IDENTITY) -> imu_module.ImuReading:
    """What a still body at this pose reads through the real conversion."""
    specific_force = world_from_body.T @ np.array([0.0, 0.0, 1.0])
    burst = encode_burst(mount.T @ body_rate, mount.T @ specific_force, SCALE)
    return ImuConverter(mount, SCALE).convert(burst)


def bridge_reads(world_from_body: np.ndarray, body_rate: np.ndarray, mount: np.ndarray = IDENTITY) -> np.ndarray:
    """The same six inputs through the bridge: gravity from the accelerometer at this pose."""
    reading = chip_reading(world_from_body, body_rate, mount)
    imu_filter = ImuFilter(zero_tilt=False)
    imu_filter.calibrate([reading])
    sensors = imu_filter.sensors(reading.gyro_rad_s)
    return np.clip(np.concatenate([np.asarray(sensors.gravity_xy) / TILT_SCALE, sensors.gyro / GYRO_SCALE,
                                   [sensors.heading / HEADING_SCALE]]), -1.0, 1.0)


POSES = [
    ("nose up", rotation("x", math.radians(1.5)), np.array([0.2, 0.0, 0.0])),
    ("nose down", rotation("x", math.radians(-1.5)), np.array([-0.2, 0.0, 0.0])),
    ("right side down", rotation("y", math.radians(1.5)), np.array([0.0, 0.2, 0.0])),
    ("left side down", rotation("y", math.radians(-1.5)), np.array([0.0, -0.2, 0.0])),
    ("turning left", np.eye(3), np.array([0.0, 0.0, 0.2])),
    ("turning right", np.eye(3), np.array([0.0, 0.0, -0.2])),
    ("mixed", rotation("x", 0.02) @ rotation("y", -0.015), np.array([0.1, -0.07, 0.15])),
]


@pytest.mark.parametrize(("label", "pose", "rate"), POSES)
@pytest.mark.parametrize("mount", [IDENTITY, MOUNT], ids=["identity", "turned"])
def test_every_input_has_the_simulators_sign_and_size(label: str, pose: np.ndarray, rate: np.ndarray, mount: np.ndarray) -> None:
    ours = bridge_reads(pose, rate, mount)
    theirs = training_reads(pose, rate)
    np.testing.assert_allclose(ours, theirs, atol=0.02, err_msg=label)
    assert np.all(np.sign(np.round(ours, 2)) == np.sign(np.round(theirs, 2)))
    # z is no input, but the gyro propagation runs on it
    imu_filter = ImuFilter(zero_tilt=False)
    imu_filter.calibrate([chip_reading(pose, rate, mount)])
    np.testing.assert_allclose(imu_filter.gravity, pose.T @ np.array([0.0, 0.0, -1.0]), atol=1e-3, err_msg=label)


def test_the_named_signs_directly() -> None:
    nose_up = bridge_reads(rotation("x", math.radians(1.5)), np.array([0.2, 0, 0]))
    assert nose_up[1] < 0, "nose up: gravity y negative"
    assert nose_up[2] > 0, "nose up: gyro x positive"
    right_down = bridge_reads(rotation("y", math.radians(1.5)), np.array([0, 0.2, 0]))
    assert right_down[0] > 0, "right side down: gravity x positive"
    assert right_down[3] > 0, "right side down: gyro y positive"
    left_turn = bridge_reads(np.eye(3), np.array([0, 0, 0.2]))
    assert left_turn[4] > 0, "left turn: gyro z positive"


def flipped_convert(kind: str, axis: int):  # noqa: ANN201
    """A sign error in the conversion of one axis, as the test of the test."""
    real = ImuConverter.convert

    def convert(self: ImuConverter, burst: bytes) -> imu_module.ImuReading:
        reading = real(self, burst)
        field = reading.gyro_rad_s if kind == "gyro" else reading.accel_g
        flipped = field.copy()
        flipped[axis] = -flipped[axis]
        return reading._replace(**{("gyro_rad_s" if kind == "gyro" else "accel_g"): flipped})

    return convert


@pytest.mark.parametrize(("kind", "axis"), [("gyro", 0), ("gyro", 1), ("gyro", 2), ("accel", 0), ("accel", 1), ("accel", 2)])
def test_a_flipped_sign_in_the_conversion_fails_the_pose_test(kind: str, axis: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ImuConverter, "convert", flipped_convert(kind, axis))
    failures = 0
    for label, pose, rate in POSES:
        try:
            test_every_input_has_the_simulators_sign_and_size(label, pose, rate, IDENTITY)
        except (AssertionError, ValueError):
            failures += 1
    assert failures > 0, f"nothing caught a flipped {kind} {axis}"


def test_a_mirrored_mount_cannot_be_configured() -> None:
    from bridge.mapping import ImuConfig, RobotFileError  # noqa: PLC0415

    with pytest.raises(RobotFileError):
        ImuConfig(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))).matrix()


# --- the filter --------------------------------------------------------------------- #

def still(pose: np.ndarray, rate: np.ndarray | None = None) -> imu_module.ImuReading:
    return chip_reading(pose, np.zeros(3) if rate is None else rate)


def test_gyro_integration_follows_a_pitch_with_the_accelerometer_blocked() -> None:
    """Gravity must rotate the right way from the gyro alone: no accel trust at 1.5 g."""
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    angle = 0.0
    rate = 0.5
    for _ in range(50):
        angle += rate * DT
        reading = still(rotation("x", angle), np.array([rate, 0.0, 0.0]))
        reading = reading._replace(accel_g=reading.accel_g * 1.5)
        sensors = imu_filter.update(reading, DT)
    assert sensors.gravity_xy[1] == pytest.approx(-math.sin(angle), abs=0.01)
    assert sensors.gravity_xy[0] == pytest.approx(0.0, abs=1e-6)


def test_filter_settles_on_a_real_tilt_by_the_accelerometer() -> None:
    imu_filter = ImuFilter(time_constant=1.0, zero_tilt=False)
    imu_filter.calibrate([still(np.eye(3))])
    tilted = rotation("y", 0.2)
    for _ in range(500):
        sensors = imu_filter.update(still(tilted), DT)
    assert sensors.gravity_xy[0] == pytest.approx(math.sin(0.2), abs=0.001)


def test_walking_accelerations_do_not_become_tilt() -> None:
    """The reason for a fused tilt. A 2 m/s^2 sideways shake at 1.5 Hz is 0.2 g = 4 x
    TILT_SCALE on a raw accelerometer; level body, no rotation."""
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    worst = 0.0
    for k in range(1000):
        shake = 0.2 * math.sin(2 * math.pi * 1.5 * k * DT)
        reading = still(np.eye(3))._replace(accel_g=np.array([shake, 0.0, 1.0]))
        sensors = imu_filter.update(reading, DT)
        worst = max(worst, abs(float(sensors.gravity_xy[0])))
    assert worst < 0.3 * TILT_SCALE
    assert 0.2 > 3 * TILT_SCALE


def test_rest_average_removes_gyro_bias_and_zeroes_the_heading() -> None:
    bias = np.array([0.1, -0.05, 0.17])
    rest = [still(np.eye(3), bias) for _ in range(20)]
    imu_filter = ImuFilter()
    imu_filter.calibrate(rest)
    assert imu_filter.heading == 0.0
    for _ in range(500):
        sensors = imu_filter.update(still(np.eye(3), bias), DT)
    assert abs(sensors.heading) < 1e-3
    assert np.abs(sensors.gyro).max() < 2e-3


def test_heading_integrates_left_positive() -> None:
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    sensors = imu_filter.update(still(np.eye(3), np.array([0.0, 0.0, 0.5])), 0.0)  # the loop's first tick
    assert sensors.heading == 0.0
    for _ in range(100):
        sensors = imu_filter.update(still(np.eye(3), np.array([0.0, 0.0, 0.5])), DT)
    assert sensors.heading == pytest.approx(1.0, abs=0.002)


def test_the_start_pose_reads_level_with_zero_tilt() -> None:
    tilted = rotation("y", 0.03)
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(tilted)])
    np.testing.assert_allclose(imu_filter.sensors(np.zeros(3)).gravity_xy, 0.0, atol=1e-12)
    assert imu_filter.gravity[0] == pytest.approx(math.sin(0.03), abs=1e-3)  # the tilt stop still sees it


def test_a_failed_read_holds_the_state() -> None:
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    for _ in range(50):
        imu_filter.update(still(np.eye(3), np.array([0.0, 0.0, 0.5])), DT)
    before = imu_filter.heading
    sensors = imu_filter.update(None, DT)
    assert sensors.heading == before
    assert (sensors.gyro == 0).all()


def test_calibrate_refuses_nonsense() -> None:
    imu_filter = ImuFilter()
    with pytest.raises(ValueError, match="no rest"):
        imu_filter.calibrate([])
    reading = still(np.eye(3))._replace(accel_g=np.array([0.0, 0.0, 0.1]))
    with pytest.raises(ValueError, match="not about 1 g"):
        imu_filter.calibrate([reading])
    upside_down = still(np.eye(3))._replace(accel_g=np.array([0.0, 0.0, -1.0]))
    with pytest.raises(ValueError, match="not up"):
        imu_filter.calibrate([upside_down])


def test_rest_detection() -> None:
    quiet = [still(np.eye(3))._replace(accel_counts=np.array([0.0, 0.0, 2049.0 + k % 2])) for k in range(10)]
    assert is_at_rest(quiet)
    assert not is_at_rest([still(np.eye(3), np.array([0.0, 0.0, 1.0])) for _ in range(10)])
    assert not is_at_rest([r._replace(accel_g=r.accel_g * 2) for r in quiet])
    shaken = [still(rotation("x", 0.2 * (k % 2))) for k in range(10)]
    assert not is_at_rest(shaken)


@pytest.mark.parametrize("mount", [IDENTITY, MOUNT], ids=["identity", "turned"])
def test_estimate_mount_recovers_the_rotation(mount: np.ndarray) -> None:
    rest = mount.T @ np.array([0.0, 0.0, 1.0])
    lifted = mount.T @ rotation("x", math.radians(20)).T @ np.array([0.0, 0.0, 1.0])
    np.testing.assert_allclose(estimate_mount(rest, lifted), mount, atol=1e-9)
    with pytest.raises(ValueError, match="differ by only"):
        estimate_mount(rest, rest)


# --- specific force from the simulator -------------------------------------------------- #

def standing_sim() -> HexapodSim:
    gait = load_gait(CPG)
    spec = dryrun.source_spec(gait)
    return HexapodSim(spec.morphology, TERRAINS["flat"], dryrun.sim_config(gait))


def test_cacc_reads_zero_until_asked_and_the_specific_force_is_plus_one_g_up() -> None:
    sim = standing_sim()
    mujoco.mj_resetData(sim.model, sim.data)
    for _ in range(1500):
        mujoco.mj_step(sim.model, sim.data)
    assert (sim.data.cacc == 0).all(), "the review's accelerometer test read this: zero"
    accel, gyro = dryrun.body_specific_force_and_rate(sim)
    np.testing.assert_allclose(accel, [0.0, 0.0, 1.0], atol=2e-3)
    np.testing.assert_allclose(gyro, 0.0, atol=1e-3)
    assert (sim.data.cacc != 0).any()


def test_specific_force_equals_the_finite_difference_of_the_velocity() -> None:
    """Independent of MuJoCo's acceleration API: dv/dt of the core minus gravity, while
    walking. ``xmat`` and ``cvel`` after mj_step belong to the start of that step, and so
    does the reading, so the difference runs forward from it."""
    sim = standing_sim()
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    gait = load_gait(CPG)
    rows = []
    previous = None
    for k in range(2000):
        data.ctrl[sim._actuators] = sim.servo_signs * gait.step(k * sim.control_dt) * min(1.0, k / 200.0)  # noqa: SLF001
        mujoco.mj_step(model, data)
        accel, _ = dryrun.body_specific_force_and_rate(sim)
        rotation_now = data.xmat[sim.core_body].reshape(3, 3).copy()
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, sim.core_body, velocity, 0)
        if previous is not None and k > 500:
            rows.append((accel, rotation_now, velocity[3:] - previous))
        previous = velocity[3:].copy()
    errors = []
    dt = model.opt.timestep
    for now, later in zip(rows, rows[1:], strict=False):
        finite = (later[2] / dt - model.opt.gravity) / abs(model.opt.gravity[2])
        errors.append(now[1] @ now[0] - finite)
    errors = np.array(errors)
    assert np.median(np.abs(errors)) < 0.02, "world-frame g"
    assert np.percentile(np.abs(errors), 90) < 0.2


def test_asking_for_it_does_not_touch_the_physics() -> None:
    """RAW's specific force sits in the rollout: the result must stay bit-identical."""
    gait = load_gait(CPG)

    class Reader(dryrun.SimSensorSource):
        def read(self, sim: HexapodSim):  # noqa: ANN202
            dryrun.body_specific_force_and_rate(sim)
            return super().read(sim)

    plain = dryrun.dry_run(gait, "race", duration=15.0)
    spec = dryrun.source_spec(gait)
    reference = dryrun.training_controller_from_source(gait)
    adapter = dryrun.RuntimeController(gait, Reader(gait), reference)
    sim = HexapodSim(spec.morphology, dryrun._terrain(spec, "race"), dryrun.sim_config(gait))  # noqa: SLF001
    again = sim.rollout(adapter, 15.0, measure_legs=True, measure_lane=True)
    assert repr(plain.result) == repr(again)


# --- RAW on the race course --------------------------------------------------------------- #

def assert_sensors_match(report: dryrun.RawRun) -> None:
    """The errors of the correct conversion, with their margins (measured 31 Oct: tilt rms
    about 0.01, gyro 0.0002 rad/s, heading within 0.02 rad over 15-30 s)."""
    assert report.gyro_rms < 0.001
    assert report.gyro_max < 0.002
    assert report.tilt_rms < 0.02
    assert report.tilt_max < 0.06
    assert report.heading_max_error < 0.06


def test_raw_is_close_to_exact_on_the_network() -> None:
    report = dryrun.raw_run(NETWORK, "race", duration=20.0)
    assert_sensors_match(report)
    assert not report.result.failed
    assert report.result.time_to_3m == pytest.approx(report.exact.time_to_3m, abs=0.5)


def test_raw_steers_the_cpg_from_the_filters_heading() -> None:
    report = dryrun.raw_run(CPG, "race", duration=20.0)
    assert_sensors_match(report)
    assert report.result.time_to_3m == pytest.approx(report.exact.time_to_3m, abs=0.3)


def test_raw_with_a_turned_mount_is_the_same_motion() -> None:
    plain = dryrun.raw_run(NETWORK, "race", duration=15.0)
    turned = dryrun.raw_run(NETWORK, "race", duration=15.0, body_from_chip=MOUNT)
    assert_sensors_match(turned)
    assert turned.result.time_to_3m == pytest.approx(plain.result.time_to_3m, abs=0.3)


# accel x is not here: measured 31 Oct, its flip stays within the correct conversion's errors
# on this walk (tilt rms 0.008, max 0.029; the correct one 0.0125, 0.029), because the roll
# stays near zero. The pose tests and `lab imu`'s static right-side-down step catch it.
@pytest.mark.parametrize(("kind", "axis"), [("gyro", 0), ("gyro", 1), ("gyro", 2), ("accel", 1), ("accel", 2)])
def test_a_flipped_sign_fails_on_the_race_course(kind: str, axis: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ImuConverter, "convert", flipped_convert(kind, axis))
    with pytest.raises((AssertionError, ValueError)):
        report = dryrun.raw_run(NETWORK, "race", duration=15.0)
        assert_sensors_match(report)


def test_a_flipped_gyro_z_loses_the_race_in_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the whole conversion path, z only. Measured 31 Oct: 3 m in 4.0 s against 3.08 s,
    in a lane of 20 m (review lever 6's 7/7 DNF flipped the gyro in its own, wider test)."""
    good = dryrun.raw_run(NETWORK, "race", duration=15.0)
    monkeypatch.setattr(ImuConverter, "convert", flipped_convert("gyro", 2))
    bad = dryrun.raw_run(NETWORK, "race", duration=15.0)
    assert good.result.time_to_3m is not None
    assert bad.result.time_to_3m is None or bad.result.time_to_3m > good.result.time_to_3m + 1.0 or bad.result.lane > good.result.lane + 0.5


def test_raw_survives_datasheet_bias_and_noise_on_the_cpg_and_reports_it() -> None:
    report = dryrun.raw_run(CPG, "race", duration=15.0, errors=dryrun.DATASHEET_IMU_ERRORS)
    assert not report.result.failed
    assert report.result.time_to_3m is not None


def test_a_driver_read_goes_through_the_fake_registers() -> None:
    """RAW's path is the robot's driver, not a shortcut around it."""
    bus = FakeBus(5)
    bus.devices[0x6B] = FakeLsm6ds33(lambda: (np.array([0.1, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])))
    driver = Lsm6ds33(bus, sleep=lambda _s: None)
    scale = driver.init()
    reading = ImuConverter(IDENTITY, scale).convert(driver.read_burst())
    assert reading.gyro_rad_s[0] == pytest.approx(0.1, abs=scale.rad_s_per_lsb)
    source = dryrun.RawSensorSource(load_gait(NETWORK))
    assert isinstance(source.driver, Lsm6ds33)


# --- a failed read does not lose its time ------------------------------------------------ #

@pytest.mark.parametrize("every", [20, 10, 5, 2])
def test_failed_reads_do_not_lose_the_heading(every: int) -> None:
    """Constant 0.5 rad/s for 10 s, one read in ``every`` failing: nothing falls behind."""
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    turning = still(np.eye(3), np.array([0.0, 0.0, 0.5]))
    rate = float(turning.gyro_rad_s[2])  # after the 16-bit quantisation
    imu_filter.update(turning, 0.0)
    for k in range(1, 501):
        imu_filter.update(None if k % every == 0 and k != 500 else turning, DT)
    assert imu_filter.heading == pytest.approx(500 * DT * rate, abs=1e-9)


def test_a_failed_read_integrates_the_trapezoid_over_the_whole_gap() -> None:
    imu_filter = ImuFilter()
    imu_filter.calibrate([still(np.eye(3))])
    first, second = still(np.eye(3), np.array([0.0, 0.0, 0.2])), still(np.eye(3), np.array([0.0, 0.0, 0.6]))
    imu_filter.update(first, 0.0)
    imu_filter.update(None, DT)
    imu_filter.update(None, DT)
    imu_filter.update(second, DT)
    expected = 3 * DT * 0.5 * float(first.gyro_rad_s[2] + second.gyro_rad_s[2])
    assert imu_filter.heading == pytest.approx(expected, abs=1e-12)


def test_reset_forgets_the_time_of_failed_reads() -> None:
    imu_filter = ImuFilter()
    imu_filter.update(None, 1.0)
    imu_filter.reset()
    imu_filter.update(still(np.eye(3), np.array([0.0, 0.0, 1.0])), 0.0)
    assert imu_filter.heading == 0.0


# --- frozen, and the mount -------------------------------------------------------------- #

def test_a_frozen_window_is_not_rest() -> None:
    frozen = [still(np.eye(3)) for _ in range(10)]
    assert is_frozen(frozen)
    assert not is_at_rest(frozen)
    assert not is_frozen(frozen[:1]), "one sample says nothing"
    breathing = [r._replace(gyro_counts=r.gyro_counts + k % 2) for k, r in enumerate(frozen)]
    assert not is_frozen(breathing)
    assert is_at_rest(breathing)


def every_right_angle_mount() -> list[np.ndarray]:
    return [snap_mount(rotation("z", a) @ rotation("x", b) @ rotation("z", c))[0]
            for a in (0.0, 1.57, 3.14, -1.57) for b in (0.0, 1.57, 3.14, -1.57) for c in (0.0, 1.57, 3.14, -1.57)]


def test_snap_gives_exact_proper_rotations_and_all_24_of_them() -> None:
    mounts = every_right_angle_mount()
    assert len({m.tobytes() for m in mounts}) == 24
    for mount in mounts:
        np.testing.assert_array_equal(mount @ mount.T, np.eye(3))
        assert np.linalg.det(mount) == pytest.approx(1.0)
        assert snap_mount(mount)[1] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("sideways_deg", [0.0, 3.0, 7.0, 12.0])
@pytest.mark.parametrize("mount", [IDENTITY, MOUNT], ids=["identity", "turned"])
def test_a_sideways_lift_still_finds_the_right_angle_mount(mount: np.ndarray, sideways_deg: float) -> None:
    """20 deg of nose with this much sideways yaws the raw estimate by up to 30 deg."""
    rest = mount.T @ np.array([0.0, 0.0, 1.0])
    tilt = rotation("x", math.radians(20)) @ rotation("y", math.radians(sideways_deg))
    lifted = mount.T @ tilt.T @ np.array([0.0, 0.0, 1.0])
    snapped, off = snap_mount(estimate_mount(rest, lifted))
    np.testing.assert_array_equal(snapped, mount)
    assert off < 35.0


def test_every_snapped_suggestion_passes_the_files_own_rotation_check() -> None:
    """Rounded to 3 decimals, 76 of 2000 of these were refused as "a flipped axis"."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        pose = rotation("z", rng.uniform(-0.1, 0.1)) @ rotation("x", rng.uniform(-0.1, 0.1)) @ rotation("y", rng.uniform(-0.1, 0.1))
        rest = pose.T @ np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.002, 3)
        lifted = pose.T @ rotation("x", math.radians(20)).T @ np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.002, 3)
        mount, _ = snap_mount(estimate_mount(rest, lifted))
        np.testing.assert_array_equal(ImuConfig(tuple(map(tuple, mount.tolist()))).matrix(), np.eye(3))
