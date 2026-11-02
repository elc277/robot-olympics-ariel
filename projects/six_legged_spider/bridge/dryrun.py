"""Run a gait file in the simulator, through the code that runs on the Pi.

    uv run python -m bridge.dryrun gaits/x.json --terrain race flat
    uv run python -m bridge.dryrun gaits/x.json --terrain race --scenario 3
    uv run python -m bridge.dryrun gaits/x.json --terrain race --random-course 7

Runs on the Mac. EXACT: a thin adapter hands the runtime the simulator's own sensor
values through the normal ``observe(sim)`` / ``__call__(t)`` protocol, and the same
rollout runs once with the training controller alone. Every command must equal the
training controller to 0.0 rad, the runtime's ``CommandShaper`` must equal what the
simulator sent to the actuators (steering, clip and slew are the simulator's in
this rollout: the shaper runs beside it, as the robot would run it), and every
result field must be identical to the bit.

RAW (``--mode raw``): the simulator's true motion becomes LSM6DS33 register values (specific
force from ``mj_objectAcceleration`` after ``mj_rnePostConstraint``: ``data.cacc`` reads zero
in this project until that call), and the runtime reads them through the real driver,
decode and tilt filter. The runtime's own shaper does the steering. Compared with the
training controller on the true sensors, and with the true sensors in the same rollout.

LOOP (``--mode loop``): ``bridge.loop.ControlLoop.tick``, the robot's code, on the fake chips,
with ``HexapodSim`` as the plant: pulse widths from the fake PCA9685's registers are decoded
into joint targets through a servo table of their own, IMU registers come from the true
state, and the loop's filter is compared with the true sensors in the same rollout. It proves
the mapping and the loop end to end against the simulator.

The exit code is 0 only if every run agrees: EXACT to the bit, RAW and LOOP within
``RawRun.problems``' tolerances.

A clean dry run proves the code path, not the robot: no physical servo, IMU or body
is involved anywhere here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from bridge.fake_hw import FakeBus, FakeLsm6ds33, FakeRig
from bridge.gait import JOINT_NAMES, NUM_JOINTS, CommandShaper, Gait, GaitFileError, Sensors, load_gait
from bridge.hardware import Lsm6ds33, RobotHardware
from bridge.imu import TILT_TIME_CONSTANT_S, ImuConverter, ImuFilter, ImuReading
from bridge.loop import ControlLoop, GaitSource, ImmediateGo, LoopConfig
from bridge.mapping import ImuConfig, JointMap, RobotMap, pulse_us_to_angle, target_from_angle
from hexapod.controller import (
    GaitParams,
    NeuralParams,
    encoding_for,
    make_controller,
)
from hexapod.evolve import EvalSpec
from hexapod.replay import (
    RACE_SECONDS,
    bumped,
    check_scenario_surfaces,
    random_courses,
    scenario_label,
    terrain_for,
    validation_scenario,
)
from hexapod.simulation import (
    NOMINAL,
    HexapodSim,
    RolloutResult,
    Scenario,
    SimConfig,
)
from hexapod.terrain import Terrain

ROOT = Path(__file__).resolve().parents[1]
MODES = ("exact", "raw", "loop")


class SimSensorSource:
    """The sensors, in the training controller's own arithmetic: the seam for RAW.

    Anything with ``reset()`` and ``read(sim) -> Sensors`` can feed the runtime;
    ``RawSensorSource`` goes through simulated register values, decode, tilt filter and
    heading. A CPG's heading is ``_rollout``'s yaw (what the simulator steers on), a
    network's that of ``NeuralController.observe`` (what it reads): they differ in
    the last bits, because only the first normalises the forward vector.
    """

    def __init__(self, gait: Gait) -> None:
        self._steers = gait.offset is not None
        self._contacts = bool((gait.meta.get("variant") or {}).get("contacts"))
        self.reset()

    def reset(self) -> None:
        self._last_heading: float | None = None
        self._turned = 0.0

    def read(self, sim: HexapodSim) -> Sensors:
        data, body = sim.data, sim.core_body
        rotation = data.xmat[body].reshape(3, 3)
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        turning = rotation.T @ data.cvel[body][:3]
        if self._steers:
            forward, _ = sim._heading()  # noqa: SLF001 - the simulator's own yaw
            heading = math.atan2(forward[1], forward[0])
        else:
            forward = rotation[:2, 1]
            heading = float(np.arctan2(forward[1], forward[0]))
        if self._last_heading is None:
            self._last_heading = heading
        step = (heading - self._last_heading + np.pi) % (2 * np.pi) - np.pi
        self._turned += step
        self._last_heading = heading
        return Sensors(gravity[:2], turning, self._turned,
                       sim.foot_switches() if self._contacts else None)


def body_specific_force_and_rate(sim: HexapodSim) -> tuple[np.ndarray, np.ndarray]:
    """What an ideal IMU at the core's centre reads, in the body frame: specific force in g
    (+1 on z when level and still) and turning rate in rad/s. The centre is the core body's
    inertial position (``xipos``, ``body_ipos`` = (0, 0.1, 0)): the middle of its box, 0.1 m
    forward of the body origin (``xpos``); the frame is the body's (``ximat`` = ``xmat``).

    ``data.cacc`` stays zero in this project, because no model sensor makes MuJoCo fill it.
    ``mj_rnePostConstraint`` fills it (it writes only cacc, cfrc_int, cfrc_ext, which the next
    step does not read: a test pins that the physics stays identical), and
    ``mj_objectAcceleration`` with ``mjOBJ_BODY`` gives the classical acceleration of that
    inertial position with gravity as the world's upward acceleration: exactly what a model
    accelerometer there reports. Where the real chip sits relative to that centre is
    (assumption) until the lab; on race-ds-legs walking the origin (``mjOBJ_XBODY``) would read
    0.12, 0.01, 0.18 g rms differently on x, y, z, so the position matters.
    """
    model, data, body = sim.model, sim.data, sim.core_body
    mujoco.mj_rnePostConstraint(model, data)
    spatial = np.zeros(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, body, spatial, 1)
    rotation = data.xmat[body].reshape(3, 3)
    return spatial[3:] / abs(model.opt.gravity[2]), rotation.T @ data.cvel[body][:3]


@dataclass(frozen=True)
class ImuErrors:
    """Chip errors for a RAW run (default none: only the 16-bit quantisation). Bias numbers
    are the datasheet's typical zero levels (table 3: +-40 mg, +-10 dps); the noise is several
    times the density x sqrt(400 Hz), a stand-in for the walking robot's unmeasured
    vibration (assumption)."""

    seed: int = 1
    accel_bias_g: float = 0.0
    gyro_bias_rad_s: float = 0.0
    accel_noise_g: float = 0.0
    gyro_noise_rad_s: float = 0.0


DATASHEET_IMU_ERRORS = ImuErrors(1, 0.04, math.radians(10.0), 0.01, 0.015)


class SimulatedChip:
    """Chip-frame values for the fake LSM6DS33 from the true body-frame values."""

    def __init__(self, body_from_chip: np.ndarray, errors: ImuErrors | None = None) -> None:
        self.chip_from_body = np.asarray(body_from_chip, dtype=float).T
        self.errors = errors or ImuErrors()
        self.reset()

    def reset(self) -> None:
        errors = self.errors
        self.rng = np.random.default_rng(errors.seed)
        self.accel_bias = errors.accel_bias_g * self.rng.choice([-1.0, 1.0], 3)
        self.gyro_bias = errors.gyro_bias_rad_s * self.rng.choice([-1.0, 1.0], 3)
        self.body_values = (np.zeros(3), np.array([0.0, 0.0, 1.0]))

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        gyro, accel = self.body_values
        errors = self.errors
        return (self.chip_from_body @ gyro + self.gyro_bias + errors.gyro_noise_rad_s * self.rng.standard_normal(3),
                self.chip_from_body @ accel + self.accel_bias + errors.accel_noise_g * self.rng.standard_normal(3))


def sensor_error(sensors: Sensors, truth: Sensors) -> tuple[np.ndarray, np.ndarray, float]:
    """What the robot's filter says against the true sensors, this tick."""
    return sensors.gravity_xy - truth.gravity_xy, sensors.gyro - truth.gyro, sensors.heading - truth.heading


class RawSensorSource(SimSensorSource):
    """The sensors through the robot's code: true motion, chip registers on a fake bus,
    ``Lsm6ds33``, ``ImuConverter``, ``ImuFilter``. ``truth`` runs beside it for the errors."""

    REST_SAMPLES = 50

    def __init__(
        self, gait: Gait, body_from_chip: np.ndarray | None = None, errors: ImuErrors | None = None,
        time_constant: float = TILT_TIME_CONSTANT_S,
    ) -> None:
        self.body_from_chip = np.eye(3) if body_from_chip is None else np.asarray(body_from_chip, dtype=float)
        self.chip = SimulatedChip(self.body_from_chip, errors)
        self.bus = FakeBus(5)
        self.bus.devices[0x6B] = FakeLsm6ds33(self.chip.sample, dither=False)
        self.driver = Lsm6ds33(self.bus, sleep=lambda _seconds: None)
        self.control_dt = gait.control_dt
        self.filter = ImuFilter(time_constant)
        self.truth = SimSensorSource(gait)
        self.errors: list[tuple[np.ndarray, np.ndarray, float]] = []
        super().__init__(gait)

    def reset(self) -> None:
        super().reset()
        self.truth.reset()
        self.errors = []
        self.chip.reset()
        self.converter = ImuConverter(self.body_from_chip, self.driver.init())
        self.filter.calibrate([self.converter.convert(self.driver.read_burst()) for _ in range(self.REST_SAMPLES)])
        self._first = True

    def read(self, sim: HexapodSim) -> Sensors:
        accel, gyro = body_specific_force_and_rate(sim)
        self.chip.body_values = (gyro, accel)
        reading = self.converter.convert(self.driver.read_burst())
        sensors = self.filter.update(reading, 0.0 if self._first else self.control_dt)
        self._first = False
        truth = self.truth.read(sim)
        self.errors.append(sensor_error(sensors, truth))
        return sensors._replace(feet=truth.feet)


class RuntimeController:
    """The runtime behind the simulator's controller protocol.

    ``reference``, if given, is a training controller that runs beside it, reading
    the same state (it does not touch the physics; foot switches sample once per
    control step however many ask). ``targets`` collects the ``CommandShaper``'s
    output per control step, for the comparison with what reached the actuators.

    ``shape_here``: hand the simulator the shaper's output, not the gait's, for a rollout
    whose own steering and soft start are off (RAW).
    """

    def __init__(self, gait: Gait, source: SimSensorSource, reference=None, *, shape_here: bool = False) -> None:  # noqa: ANN001
        self.gait, self.source, self.reference = gait, source, reference
        self.shape_here = shape_here
        self.shaper = CommandShaper(gait)
        self.frequency = gait.frequency
        if gait.offset is not None:  # a CPG: _rollout steers and shifts on these
            self.params = SimpleNamespace(offset=gait.offset, frequency=gait.frequency)
        self.reset()

    def reset(self) -> None:
        self.gait.reset()
        self.source.reset()
        self.shaper.reset()
        if self.reference is not None:
            self.reference.reset()
        self._sensors: Sensors | None = None
        self._fresh = False
        self._control_dt = self.gait.control_dt
        self.targets: list[np.ndarray] = []
        self.command_diff = 0.0

    def observe(self, sim: HexapodSim) -> None:
        self._sensors = self.source.read(sim)
        self._fresh = True
        observe = getattr(self.reference, "observe", None)
        if observe is not None:
            observe(sim)

    def __call__(self, t: float) -> np.ndarray:
        wanted = self.gait.step(t, self._sensors)
        if self.reference is not None:
            theirs = np.asarray(self.reference(t), dtype=float)
            self.command_diff = max(self.command_diff, float(np.abs(wanted - theirs).max()))
        if self._fresh:  # a control step (a CPG's clock is also stepped ahead without one)
            self._fresh = False
            step_t = len(self.targets) * self._control_dt  # t without the clock offset
            self.targets.append(self.shaper.shape(step_t, wanted, self._sensors.heading))
            if self.shape_here:
                return self.targets[-1]
        return wanted


@dataclass(frozen=True)
class DryRun:
    """One gait on one terrain under one scenario."""

    terrain: str
    scenario: Scenario
    duration: float
    mode: str
    source_status: str  # verified / stale / absent, see ``source_state``
    result: RolloutResult
    ticks: int  # control steps compared
    command_diff: float = 0.0  # rad, runtime against training controller, worst tick
    target_diff: float = 0.0  # rad, CommandShaper against the actuators, worst tick
    ctrl_identical: bool = False  # the actuator commands of both rollouts, to the bit
    result_identical: bool = False  # every field of both results, and the command ranges

    @property
    def exact(self) -> bool:
        return (self.ticks > 0 and self.command_diff == 0.0 and self.target_diff == 0.0
                and self.ctrl_identical and self.result_identical)


def source_spec(gait: Gait) -> EvalSpec:
    return EvalSpec.from_dict(gait.meta["source"]["spec"])


def sim_config(gait: Gait) -> SimConfig:
    """The stored settings with the file's steering gain, as an experiment sets it."""
    return replace(source_spec(gait).sim, steering_gain=gait.meta["steering_gain"])


def _run_dir(gait: Gait) -> Path:
    run = Path(gait.meta["source"]["run"])
    return run if run.is_absolute() else ROOT / run


def source_state(gait: Gait) -> str:
    """``verified``: the run's best.json is the bytes this gait came from. ``stale``:
    it has changed since (a run still training). ``absent``: it is gone. Only with
    ``verified`` does a dry run check the file against the genome."""
    best = _run_dir(gait) / "best.json"
    if not best.exists():
        return "absent"
    digest = hashlib.sha256(best.read_bytes()).hexdigest()
    return "verified" if digest == gait.meta["source"]["best_json_sha256"] else "stale"


def training_controller_from_source(gait: Gait):  # noqa: ANN201
    """The training controller of the gait's run, decoded from its stored genome."""
    record = json.loads((_run_dir(gait) / "best.json").read_bytes())
    spec = EvalSpec.from_dict(record["spec"])
    params = encoding_for(spec.controller, spec.symmetry).decode(
        np.asarray(record["genome"], dtype=float))
    return make_controller(spec.controller, params, gait.control_dt)


def training_controller_from_file(gait: Gait):  # noqa: ANN201
    """The training controller on the parameters in the file: the arithmetic alone."""
    p = gait.meta["parameters"]
    if gait.offset is not None:
        params = GaitParams(float(p["frequency"]), float(p["duty"]), np.array(p["leg_phase"]),
                            np.array(p["knee_lag"]), np.array(p["amplitude"]), np.array(p["offset"]))
    else:
        params = NeuralParams(np.array(p["w_in"]), np.array(p["b_in"]), np.array(p["w_out"]),
                              np.array(p["b_out"]), p["frequency"], p["time_constant"])
    return make_controller(gait.controller, params, gait.control_dt)


def _check_file_against_source(gait: Gait) -> None:
    source = training_controller_from_source(gait)
    file = training_controller_from_file(gait)
    params = ("frequency", "duty", "leg_phase", "knee_lag", "amplitude", "offset")
    if gait.offset is None:
        params = ("frequency", "time_constant", "w_in", "b_in", "w_out", "b_out")
        source, file = source.neural_params, file.neural_params
    else:
        source, file = source.params, file.params
    for name in params:
        a, b = getattr(source, name), getattr(file, name)
        if a is None and b is None:
            continue
        if not np.array_equal(a, b):
            msg = (f"the file's {name} differ from the source run's genome: this gait is not "
                   f"what {gait.meta['source']['run']} trained")
            raise GaitFileError(msg)


def scenario_from_source(gait: Gait, index: int, terrains: tuple[str, ...]) -> Scenario:
    """Validation scenario ``index`` of the gait's run, refused on a course it does
    not index.

    Raises
    ------
    ValueError
        Source absent, no validation set, out of range, or the wrong course.
    """
    run = _run_dir(gait)
    if not (run / "best.json").exists():
        msg = f"--scenario needs the source run, {run} is gone"
        raise ValueError(msg)
    spec = source_spec(gait)
    scenario = validation_scenario(run, index)
    check_scenario_surfaces(spec, scenario, index, {name: _terrain(spec, name) for name in terrains})
    return scenario


def _terrain(spec: EvalSpec, name: str) -> Terrain:
    try:
        return terrain_for(spec, name)
    except KeyError as error:
        msg = f"unknown terrain {name!r}"
        raise ValueError(msg) from error


def compare(
    gait: Gait, reference, terrain_name: str, scenario: Scenario = NOMINAL,  # noqa: ANN001
    duration: float = RACE_SECONDS, source_status: str = "verified",
) -> DryRun:
    """The same rollout with ``reference`` alone and with the runtime beside it."""
    spec = source_spec(gait)
    config = sim_config(gait)
    terrain = bumped(_terrain(spec, terrain_name), scenario)
    options = {"scenario": scenario, "measure_legs": True, "measure_lane": True}

    sim = HexapodSim(spec.morphology, terrain, config)
    if sim.control_dt != gait.control_dt:
        msg = f"the file's control_dt {gait.control_dt!r} is not the simulator's {sim.control_dt!r}"
        raise GaitFileError(msg)
    alone: list[np.ndarray] = []
    training = sim.rollout(
        reference, duration, on_step=lambda s: alone.append(s.data.ctrl[s._actuators].copy()),  # noqa: SLF001
        **options,
    )
    training_range = sim.command_range

    sim = HexapodSim(spec.morphology, terrain, config)
    adapter = RuntimeController(gait, SimSensorSource(gait), reference)
    delay = round((config.control_delay + scenario.extra_delay) / sim.model.opt.timestep)
    delay_steps = delay // sim.substeps
    beside: list[np.ndarray] = []
    target_diff = [0.0]

    def check_target(s: HexapodSim) -> None:
        sent = s.data.ctrl[s._actuators].copy()  # noqa: SLF001
        k = len(beside) - delay_steps
        expected = adapter.targets[k] if k >= 0 else np.zeros(sent.shape)
        target_diff[0] = max(target_diff[0], float(np.abs(sent - s.servo_signs * expected).max()))
        beside.append(sent)

    result = sim.rollout(adapter, duration, on_step=check_target, **options)
    same_range = all(np.array_equal(a, b, equal_nan=True)
                     for a, b in zip(training_range, sim.command_range, strict=True))
    return DryRun(
        terrain=terrain_name, scenario=scenario, duration=duration, mode="exact",
        source_status=source_status, result=result, ticks=len(adapter.targets),
        command_diff=adapter.command_diff, target_diff=target_diff[0],
        ctrl_identical=np.array_equal(np.array(alone), np.array(beside)),
        result_identical=repr(asdict(training)) == repr(asdict(result)) and same_range,
    )


def _reference(gait: Gait):  # noqa: ANN202
    """The training controller, from the run if its best.json is still what was exported."""
    status = source_state(gait)
    if status == "verified":
        _check_file_against_source(gait)
        return training_controller_from_source(gait), status
    return training_controller_from_file(gait), status


def _rollout_options(scenario: Scenario) -> dict:
    return {"scenario": scenario, "measure_legs": True, "measure_lane": True}


def _runtime_shaped_config(gait: Gait) -> SimConfig:
    """Steering and soft start belong to the runtime's shaper here, on its own heading; the
    simulator's clip and slew then pass its targets through unchanged."""
    return replace(sim_config(gait), steering_gain=0.0, soft_start=0.0)


@dataclass(frozen=True)
class RawRun:
    """One gait with the sensors through the robot's code, beside the training rollout."""

    terrain: str
    scenario: Scenario
    duration: float
    mode: str
    source_status: str
    exact: RolloutResult
    result: RolloutResult
    tilt_rms: float = 0.0  # gravity x, y components against the truth, per tick
    tilt_max: float = 0.0
    gyro_rms: float = 0.0  # rad/s
    gyro_max: float = 0.0
    heading_end_error: float = 0.0  # rad, at the end of the rollout
    heading_max_error: float = 0.0

    def problems(self) -> list[str]:
        """Why this run must not count as agreeing with the training rollout; empty = it does.
        Tolerances from a table of 84 runs (4 gaits on `race`, nominal + 6 random courses; raw,
        raw with chip errors, loop; 31 Oct): largest time error 0.48 s or 14 %, forward 16 %,
        gravity rms 0.05, gyro rms 0.015 rad/s, heading 0.115 rad. Each limit is about 1.5-7 x that.
        The 28 loop runs, measured again with these sensor errors (31 Oct): gravity rms 0.051, gyro
        rms 0.0002 rad/s, heading 0.024 rad. Every gyro axis flipped alone exits 1, on all 4 gaits.
        An accelerometer x or y flipped alone does NOT: on a 15 s race the slow filter stays inside
        what a healthy run shows (gravity rms 0.01-0.05 either way), so no limit can tell them
        apart; only `lab imu` catches that one.
        The lane is not judged: it is the whole rollout's, far past the 3 m, and swings by metres
        between runs that agree (2.3 against 28 m on one course)."""
        found = []
        exact, result = self.exact, self.result
        if result.failed and not exact.failed:
            found.append("the rollout failed, the training rollout did not")
        if exact.time_to_3m is not None:
            if result.time_to_3m is None:
                found.append(f"did not reach 3 m, the training rollout did in {exact.time_to_3m:.2f} s")
            elif abs(result.time_to_3m - exact.time_to_3m) > max(MAX_TIME_ERROR_S, MAX_TIME_ERROR_SHARE * exact.time_to_3m):
                found.append(f"3 m in {result.time_to_3m:.2f} s against {exact.time_to_3m:.2f} s")
        if abs(result.forward - exact.forward) > MAX_FORWARD_ERROR_SHARE * max(abs(exact.forward), 1.0):
            found.append(f"forward {result.forward:.2f} m against {exact.forward:.2f} m")
        if self.tilt_rms > MAX_TILT_RMS:
            found.append(f"gravity error rms {self.tilt_rms:.3f}")
        if self.gyro_rms > MAX_GYRO_RMS_RAD_S:
            found.append(f"gyro error rms {self.gyro_rms:.3f} rad/s")
        if self.heading_max_error > MAX_HEADING_ERROR_RAD:
            found.append(f"heading error {self.heading_max_error:.3f} rad")
        return found


def _error_fields(errors: list[tuple[np.ndarray, np.ndarray, float]]) -> dict[str, float]:
    tilt = np.array([e[0] for e in errors])
    gyro = np.array([e[1] for e in errors])
    heading = np.array([e[2] for e in errors])
    return {"tilt_rms": float(np.sqrt((tilt ** 2).mean())), "tilt_max": float(np.abs(tilt).max()),
            "gyro_rms": float(np.sqrt((gyro ** 2).mean())), "gyro_max": float(np.abs(gyro).max()),
            "heading_end_error": float(heading[-1]), "heading_max_error": float(np.abs(heading).max())}


MAX_TIME_ERROR_S = 0.75
MAX_TIME_ERROR_SHARE = 0.25
MAX_FORWARD_ERROR_SHARE = 0.3
MAX_TILT_RMS = 0.15
MAX_GYRO_RMS_RAD_S = 0.1
MAX_HEADING_ERROR_RAD = 0.5


def raw_run(
    gait: Gait | str | Path, terrain_name: str, scenario: Scenario = NOMINAL, duration: float = RACE_SECONDS,
    *, errors: ImuErrors | None = None, body_from_chip: np.ndarray | None = None,
    time_constant: float = TILT_TIME_CONSTANT_S,
) -> RawRun:
    """The RAW mode; see the module docstring."""
    gait = gait if isinstance(gait, Gait) else load_gait(gait)
    spec = source_spec(gait)
    reference, status = _reference(gait)
    terrain = bumped(_terrain(spec, terrain_name), scenario)
    options = _rollout_options(scenario)
    exact = HexapodSim(spec.morphology, terrain, sim_config(gait)).rollout(reference, duration, **options)
    source = RawSensorSource(gait, body_from_chip, errors, time_constant)
    adapter = RuntimeController(gait, source, shape_here=True)
    result = HexapodSim(spec.morphology, terrain, _runtime_shaped_config(gait)).rollout(adapter, duration, **options)
    return RawRun(terrain_name, scenario, duration, "raw", status, exact, result, **_error_fields(source.errors))


# --- the loop, with the simulator as the plant ---------------------------------- #
class VirtualClock:
    """The loop's clock when the simulator owns time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def plant_map(*, body_from_chip: np.ndarray | None = None, signs: np.ndarray | None = None,
              trims: np.ndarray | None = None) -> RobotMap:
    """A verified map for the plant: channels 0-11 of P3, with given signs and trims."""
    signs = np.ones(NUM_JOINTS, dtype=int) if signs is None else signs
    trims = np.zeros(NUM_JOINTS) if trims is None else trims
    joints = {name: JointMap(name, "P3", channel, int(signs[channel]), float(trims[channel]), verified=True)
              for channel, name in enumerate(JOINT_NAMES)}
    mount = np.eye(3) if body_from_chip is None else body_from_chip
    return RobotMap(joints, imu=ImuConfig(tuple(map(tuple, mount.tolist())), verified=True))


class _WatchedFilter(ImuFilter):
    """The robot's filter, unchanged, keeping what it last said for the comparison."""

    last: Sensors | None = None

    def update(self, reading: ImuReading | None, dt: float) -> Sensors:
        self.last = super().update(reading, dt)
        return self.last


class PlantController:
    """``ControlLoop.tick`` on fake chips as the simulator's controller. ``robot`` is the map
    the loop believes; ``physical`` is the servo table the plant applies to the pulses, and
    ``true_mount`` how the fake IMU really sits. All equal in a correct setup."""

    frequency = None  # a run starts at t = 0: _rollout must not shift a clock

    def __init__(self, gait: Gait, robot: RobotMap, physical: RobotMap | None = None,
                 true_mount: np.ndarray | None = None, log=None) -> None:  # noqa: ANN001
        self.gait, self.robot = gait, robot
        self.physical = physical or robot
        self.chip = SimulatedChip(robot.imu.matrix() if true_mount is None else true_mount)
        self.clock = VirtualClock()
        self.log = log
        self.loop: ControlLoop | None = None
        self.truth = SimSensorSource(gait)
        self.errors: list[tuple[np.ndarray, np.ndarray, float]] = []

    def reset(self) -> None:
        self.chip.reset()
        self.rig = FakeRig()
        self.rig.imu.source = self.chip.sample
        self.hardware = RobotHardware(self.robot, self.rig.buses, sleep=lambda _seconds: None)
        self.clock.now = 0.0
        self.loop = ControlLoop(GaitSource(self.gait), self.robot, self.hardware,
                                LoopConfig(stagger_s=0.0, rest_seconds=0.2), self.log, self.clock, _WatchedFilter())
        self.loop.start(ImmediateGo())
        self.clock.now = 0.0
        self.step = 0
        self.sent: list[np.ndarray] = []
        self.truth.reset()
        self.errors = []

    def observe(self, sim: HexapodSim) -> None:
        accel, gyro = body_specific_force_and_rate(sim)
        self.chip.body_values = (gyro, accel)
        self._true_sensors = self.truth.read(sim)

    def _plant_targets(self) -> np.ndarray:
        targets = np.zeros(NUM_JOINTS)
        for i, name in enumerate(JOINT_NAMES):
            wired, real = self.robot.joints[name], self.physical.joints[name]
            pulse = self.rig.pwm[wired.board].pulse_us(wired.channel)
            if pulse is None:
                msg = f"{name}: no pulse on {wired.board} channel {wired.channel}"
                raise RuntimeError(msg)
            targets[i] = target_from_angle(pulse_us_to_angle(pulse), real)
        return targets

    def __call__(self, t: float) -> np.ndarray:
        self.clock.now = t
        self.sent.append(self.loop.tick(self.step, t, t, 0.0))
        self.errors.append(sensor_error(self.loop.filter.last, self._true_sensors))
        self.step += 1
        return self._plant_targets()


def loop_run(
    gait: Gait | str | Path, terrain_name: str, scenario: Scenario = NOMINAL, duration: float = RACE_SECONDS,
    *, robot: RobotMap | None = None, physical: RobotMap | None = None,
    true_mount: np.ndarray | None = None, log=None,  # noqa: ANN001
) -> tuple[RawRun, PlantController]:
    """The LOOP mode. A run starts at t = 0 on the robot, so the scenario's phase is dropped
    on both sides."""
    gait = gait if isinstance(gait, Gait) else load_gait(gait)
    spec = source_spec(gait)
    scenario = replace(scenario, phase=0.0)
    reference, status = _reference(gait)
    terrain = bumped(_terrain(spec, terrain_name), scenario)
    options = _rollout_options(scenario)
    exact = HexapodSim(spec.morphology, terrain, sim_config(gait)).rollout(reference, duration, **options)
    plant = PlantController(gait, robot or plant_map(), physical, true_mount, log)
    result = HexapodSim(spec.morphology, terrain, _runtime_shaped_config(gait)).rollout(plant, duration, **options)
    return RawRun(terrain_name, scenario, duration, "loop", status, exact, result, **_error_fields(plant.errors)), plant


def dry_run(
    gait_or_path: Gait | str | Path, terrain_name: str, scenario: Scenario = NOMINAL,
    duration: float = RACE_SECONDS, mode: str = "exact",
) -> DryRun | RawRun:
    """Dry-run a gait; ``ValueError`` if it may not be run or cannot be set up."""
    gait = gait_or_path if isinstance(gait_or_path, Gait) else load_gait(gait_or_path)
    if mode not in MODES:
        msg = f"mode must be one of {MODES}, got {mode!r}"
        raise ValueError(msg)
    if mode == "raw":
        return raw_run(gait, terrain_name, scenario, duration)
    if mode == "loop":
        return loop_run(gait, terrain_name, scenario, duration)[0]
    status = source_state(gait)
    if status == "verified":
        _check_file_against_source(gait)
        reference = training_controller_from_source(gait)
    else:
        reference = training_controller_from_file(gait)
    return compare(gait, reference, terrain_name, scenario, duration, status)


SOURCE_NOTES = {
    "verified": "best.json unchanged since export; the file's parameters equal its genome",
    "stale": "best.json HAS CHANGED since export: compared against the file's own parameters only",
    "absent": "best.json is GONE: compared against the file's own parameters only",
}


def _race_time(result: RolloutResult) -> str:
    return "DNF" if result.time_to_3m is None else f"{result.time_to_3m:.2f} s"


def print_raw_report(report: RawRun, course: Terrain | None) -> None:
    e, r = report.exact, report.result
    print(f"\n{report.terrain}, scenario: {scenario_label(report.scenario, course)}, "
          f"{report.duration:g} simulated s, mode {report.mode}")
    print(f"  source             {report.source_status}: {SOURCE_NOTES[report.source_status]}")
    print(f"  {'':18} {'training (exact)':>18} {report.mode:>18}")
    print(f"  {'time to 3 m':18} {_race_time(e):>18} {_race_time(r):>18}")
    print(f"  {'forward m':18} {e.forward:>18.3f} {r.forward:>18.3f}")
    print(f"  {'lateral m':18} {e.lateral:>18.3f} {r.lateral:>18.3f}")
    print(f"  {'yaw rad':18} {e.yaw:>18.3f} {r.yaw:>18.3f}")
    print(f"  {'min clearance m':18} {e.min_clearance:>18.4f} {r.min_clearance:>18.4f}")
    print(f"  {'min leg gap m':18} {e.min_leg_gap:>18.4f} {r.min_leg_gap:>18.4f}")
    print(f"  {'lane m':18} {e.lane:>18.3f} {r.lane:>18.3f}")
    print(f"  {'failed':18} {e.failed!s:>18} {r.failed!s:>18}")
    print(f"  sensor error against the true values in the same rollout: gravity x, y rms "
          f"{report.tilt_rms:.4f} max {report.tilt_max:.4f}; gyro rms {report.gyro_rms:.4f} max "
          f"{report.gyro_max:.4f} rad/s; heading at end {report.heading_end_error:+.4f}, max "
          f"{report.heading_max_error:.4f} rad")
    problems = report.problems()
    print(f"  {'AGREES' if not problems else 'DOES NOT AGREE: ' + '; '.join(problems)}")


def print_report(report: DryRun | RawRun, course: Terrain | None) -> None:
    if isinstance(report, RawRun):
        print_raw_report(report, course)
        return
    r = report.result
    print(f"\n{report.terrain}, scenario: {scenario_label(report.scenario, course)}, "
          f"{report.duration:g} simulated s, mode {report.mode}")
    print(f"  source             {report.source_status}: {SOURCE_NOTES[report.source_status]}")
    print(f"  time to 3 m        {r.time_to_3m!r} s")
    print(f"  forward            {r.forward!r} m")
    print(f"  lateral, yaw       {r.lateral!r} m, {r.yaw!r} rad")
    print(f"  fitness            {r.fitness!r}")
    print(f"  min body clearance {r.min_clearance!r} m (too low {r.body_too_low!r} of steps)")
    print(f"  min leg gap        {r.min_leg_gap!r} m (too close {r.legs_too_close!r} of steps)")
    print(f"  lane               {r.lane!r} m")
    if r.rules_until_m is not None:
        print(f"  rules window       {r.window_seconds!r} s, clearance {r.window_min_clearance!r} m, "
              f"leg gap {r.window_min_leg_gap!r} m, too low {r.window_body_too_low!r}, "
              f"too close {r.window_legs_too_close!r}")
    notes = []
    if r.failed:
        notes.append("FAILED (fell over, left the terrain or diverged)")
    if r.judged_body_too_low > 0:
        notes.append("BODY TOO LOW")
    if r.judged_min_leg_gap is not None and r.judged_min_leg_gap <= 0:
        notes.append("LEGS TOUCH")
    elif r.judged_legs_too_close > 0:
        notes.append("LEGS TOO CLOSE")
    if r.lane is not None and r.lane > 1.5:
        notes.append("LANE OVER 1.5 m")
    if notes:
        print(f"  rules              {'; '.join(notes)}")
    verdict = "EXACT" if report.exact else "NOT EXACT"
    print(f"  {verdict}: |runtime - training| {report.command_diff!r} rad and |shaper - actuators| "
          f"{report.target_diff!r} rad over {report.ticks} control steps; actuator commands "
          f"identical {report.ctrl_identical}; every result field identical {report.result_identical}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gait", type=Path, help="gaits/<name>.json")
    parser.add_argument("--terrain", nargs="+", default=["race"], help="floors to run on")
    parser.add_argument("--scenario", type=int, default=None,
                        help="validation scenario N of the source run's best.json")
    parser.add_argument("--random-course", type=int, default=None, metavar="SEED",
                        help="the random course SEED of each course's own block")
    parser.add_argument("--duration", type=float, default=RACE_SECONDS,
                        help="simulated seconds (at least 15)")
    parser.add_argument("--mode", choices=MODES, default="exact")
    parser.add_argument("--imu-errors", action="store_true",
                        help="RAW only: the chip's typical zero levels and a noise stand-in (assumption)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    reports = []
    try:
        if args.scenario is not None and args.random_course is not None:
            msg = "--scenario and --random-course exclude each other"
            raise ValueError(msg)  # noqa: TRY301
        gait = load_gait(args.gait)
        spec = source_spec(gait)
        terrains = {name: _terrain(spec, name) for name in args.terrain}
        if args.scenario is not None:
            scenarios = dict.fromkeys(
                terrains, scenario_from_source(gait, args.scenario, tuple(terrains)))
        elif args.random_course is not None:
            scenarios = random_courses(args.random_course, terrains)
        else:
            scenarios = dict.fromkeys(terrains, NOMINAL)
        for name in terrains:
            if args.imu_errors:
                if args.mode != "raw":
                    msg = "--imu-errors needs --mode raw"
                    raise ValueError(msg)  # noqa: TRY301
                reports.append(raw_run(gait, name, scenarios[name], args.duration, errors=DATASHEET_IMU_ERRORS))
            else:
                reports.append(dry_run(gait, name, scenarios[name], args.duration, args.mode))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    source = gait.meta["source"]
    print(f"{args.gait}: {gait.controller}, {source['run']}, {source['fitness_kind']} fitness "
          f"{source['fitness']:+.3f}, steering {gait.steering_gain:g}, servo kp "
          f"{gait.meta['servo']['kp']:g}")
    for warning in gait.meta["warnings"]:
        print(f"warning: {warning}")
    for report in reports:
        print_report(report, terrains[report.terrain] if terrains[report.terrain].is_course else None)
    print("\nSimulator only: this checks the code path, not the real robot.")
    agree = all(not report.problems() if isinstance(report, RawRun) else report.exact for report in reports)
    return 0 if agree else 1


if __name__ == "__main__":
    sys.exit(main())
