"""MuJoCo rollouts of the hexapod on an ARIEL world, and the walking fitness.

Every rollout lasts at least ``MIN_EVAL_SECONDS`` of simulated time; shorter
requests are rejected, so no evaluation, replay or video can undercut it.

The rollout steps MuJoCo explicitly instead of installing a global
``mujoco.set_mjcb_control`` callback: that keeps evaluations deterministic and
safe to run in parallel worker processes.
"""

from __future__ import annotations

import math
import numbers
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields

import mujoco
import numpy as np
from ariel.parameters.ariel_modules import ArielModulesConfig

from hexapod.controller import GaitController
from hexapod.morphology import (
    LEG_NAMES,
    NUM_JOINTS,
    HexapodConfig,
    build_hexapod,
    foot_geom_name,
    joint_names,
)
from hexapod.terrain import (
    COURSE_AHEAD_M,
    COURSE_BEHIND_M,
    COURSE_SLAB_M,
    COURSE_WIDTH_M,
    FLOOR_GEOM,
    RAMP_GEOMS,
    RAMP_TOP_GEOM,
    RUGGED_SIZE_M,
    TERRAIN_EDGE_MARGIN,
    TERRAINS,
    CourseLayout,
    Terrain,
    build_world,
    bump_body_id,
    bump_contact_params,
    bump_geom_ids,
    course_floor_height,
    course_layout,
    floor_geom_ids,
    floor_slot,
    layout_spawn_height,
    max_rollout_seconds,
    ramp_boxes,
    ramp_top_box,
    spawn_height,
    surface_rgba,
)

MIN_EVAL_SECONDS = 15.0
MAX_EVAL_SECONDS = 3600.0  # sanity cap: an hour of simulated walking
# Foot switches (surface_design.md 6): the limits of a Scenario's switch_* fields.
MAX_SWITCH_DELAY_STEPS = 50  # control steps between contact and reading (a second at 50 Hz)
MAX_SWITCH_THRESHOLD_N = 50.0  # N of normal force for "down": above the robot's weight
MAX_SWITCH_GAP_M = 0.02  # m the switch stands proud of the brick's edge
MAX_SWITCH_FLIP = 0.5  # per-sample flip probability; beyond it the switch is an inverter
MAX_SWITCH_DEBOUNCE = 10  # samples that must agree
JOINT_LIMIT = np.pi / 2  # ARIEL hinge ctrlrange
ROBOT_PREFIX = "robot1_"  # added by world.spawn to the first robot

# ARIEL lists the real servo (SER0019) as 0.18 s per 60 degrees but does not
# enforce it in simulation.
SERVO_MAX_SPEED = (np.pi / 3) / ArielModulesConfig().ACTUATOR.MAX_SPEED  # rad/s

# Fitness = forward - LATERAL_WEIGHT * |lateral| - YAW_WEIGHT * |yaw|
#           - (LOW_BODY_PENALTY + LOW_BODY_WEIGHT * body_too_low, if body_too_low > 0)
#           - (LEG_GAP_PENALTY + LEG_GAP_WEIGHT * legs_too_close, if legs_too_close > 0)
LATERAL_WEIGHT = 0.5  # metres of fitness per metre of sideways drift
YAW_WEIGHT = 0.2  # metres of fitness per radian of heading change
# The body (core + spine bricks) must not scrape the floor. Any control step
# with the body closer than SimConfig.min_body_clearance to the floor costs a
# fixed penalty plus a share proportional to how often it happens, so
# evolution removes low-body moments entirely rather than trading them off.
LOW_BODY_PENALTY = 0.5  # m
LOW_BODY_WEIGHT = 5.0  # m per unit fraction of control steps
# Legs on the same side must not hit each other (a robot that stumbles over
# its own legs): with SimConfig.min_leg_gap set, every control step after the
# stand-up second with two legs of one side closer than that costs the same
# way as a low body. Legs on opposite sides are kept apart by the body.
LEG_GAP_PENALTY = 0.5  # m
LEG_GAP_WEIGHT = 5.0  # m per unit fraction of control steps
LEG_GAP_RANGE = 0.1  # m: gaps are measured up to this distance
SAME_SIDE_LEG_PAIRS = (
    ("L1", "L2"), ("L2", "L3"), ("L1", "L3"), ("R1", "R2"), ("R2", "R3"), ("R1", "R3"),
)
# The robot starts lying on its belly (as ARIEL spawns it); clearance counts
# only after it has had this long to stand up.
STAND_UP_SECONDS = 1.0
# The rules window (SimConfig.rules_until_m): the body rule's first second is
# a third of a 3 s race, so with the window on it starts when the spawn drop is
# over instead. This is the time of the first judged state (control step k reads
# the state at (k + 1) dt, so step 12). On `race` under the stiff servo the first
# dip under 2 cm ends by 0.22 s on the 13 held-out courses, which vary the course
# only; under the score's own randomisation (servo, payload, delay, start phase)
# it runs to 0.38 s for one CPG gait, but no robot is flagged by the dip alone and
# standing never is (METHODOLOGY 9.18). Pinned by tests/test_rules_window.py:
# changing it rescores every run made with the window.
RULES_BODY_FROM_SECONDS = 0.26
# SimConfig.rules_penalty: what a breach costs in the window, as a multiple of
# the old LOW_BODY_* / LEG_GAP_* costs. At x4 one knock costs 2 m, so at the
# fastest run's 17 m it loses to a clean gait up to 12 % slower. x4 against x8 is a
# judgement call: the probe (METHODOLOGY 9.18, 2 seeds) does not separate them.
DEFAULT_RULES_PENALTY = 4.0
FAILURE_FITNESS = -1.0  # flipped over, left the terrain or numerically diverged
# The most the two rules can cost at x1. With a rules window a failed rollout
# scores FAILURE_FITNESS - rules_penalty * WORST_RULES_COST, so breaking the rules
# on every step never scores below falling over: the fixed -1 would rank a fall
# above any walker whose penalty exceeds its distance.
WORST_RULES_COST = LOW_BODY_PENALTY + LOW_BODY_WEIGHT + LEG_GAP_PENALTY + LEG_GAP_WEIGHT
# No joint turns faster than this (rad/s) and no body moves faster (m/s)
# unless the simulation has blown up.
MAX_PLAUSIBLE_QVEL = 1000.0

# A hinge rotation is rejected when less than this fraction of the foot's
# motion goes in the direction the joint is meant for (hip: fore/aft, knee: up).
MIN_JOINT_EFFECT = 0.2
# Commands during the first seconds ramp up from rest; command_range skips them.
COMMAND_RANGE_SETTLE_SECONDS = 2.0
RACE_DISTANCE = 3.0  # m, the Robot Olympics course
# Gyro steering never changes a side's stride by more than this fraction.
MAX_STEERING = 0.5
_INSTABILITY_WARNINGS = (
    mujoco.mjtWarning.mjWARN_BADQPOS,
    mujoco.mjtWarning.mjWARN_BADQVEL,
    mujoco.mjtWarning.mjWARN_BADQACC,
    mujoco.mjtWarning.mjWARN_BADCTRL,
)


@dataclass(frozen=True)
class SimConfig:
    """Simulation settings shared by evolution and replay.

    Attributes
    ----------
    control_hz
        Rate at which the controller updates the servo targets.
    max_joint_speed
        No-load speed of the real servo in rad/s. Slew-limits the commanded
        angle and, with a torque limit, ends the torque-speed line (see
        ``servo_torque_limit``). ``None`` disables both.
    foot_friction_scale
        Foot material: the sliding friction of foot/floor contacts is the
        terrain friction times this factor. 1.0 = same as the rest of the body.
        On a single floor the feet outrank the floor (priority 2) and carry
        the scaled value. On a course the scale is folded into every floor
        geom's sliding friction instead and the feet stay priority 0 (feet
        that outrank the floor would impose one friction and one condim on
        every section), so a body or leg brick scraping the floor there gets
        the pad value too; the clearance and leg rules penalise that anyway.
    min_body_clearance
        Gap in metres the body (core + spine bricks) must keep above the floor
        after the stand-up second. 0 = only forbid touching. Over the bumpy
        mat of a course the floor is the plane through the bump tops
        (surface_design.md 4.5): the rule is "2 cm above the bumps" there,
        conservative by up to a bump height over the base between them.
    min_leg_gap
        Gap in metres any two legs on the same side must keep between each
        other after the stand-up second (the robot must not stumble over its
        own legs). 0 = only forbid touching; ``None`` = not checked (runs made
        before the rule).
    leg_gap_from_start
        Check the leg gap from t = 0, so legs knocking together while the
        robot stands up count too. False (runs before 13 October): only after
        the stand-up second, like the body clearance.

    Servo model (defaults: ARIEL's hinge, kp = kv = 1 and no torque limit,
    which lags the command by about a second; fit these to the real servo):

    servo_kp, servo_kv
        Position gain (N m/rad) and damping (N m s/rad) of every hinge.
    servo_torque_limit
        Stall torque in N m (the SER0019 stalls at 1.32). ``None`` =
        unlimited. Like a DC motor, the servo only has its stall torque at
        standstill: pushing in the direction it already turns, the torque
        falls linearly to zero at ``max_joint_speed``, so joints cannot move
        much faster than the real servo. Braking keeps the full limit.
    servo_armature, servo_frictionloss
        Gearbox of a real servo, added to every hinge: reflected rotor
        inertia in kg m^2 (rotor inertia x gear ratio squared) and gear
        friction in N m. ARIEL's hinge has neither (0), which lets a stiff
        servo swing a light leg back and forth unrealistically fast.
    control_delay
        Seconds between the controller deciding a command and the servo
        receiving it (rounded to the 2 ms physics step).
    payload_mass
        Extra kg carried in the core (battery, electronics).

    Onboard behaviour:

    soft_start
        Seconds over which the gait amplitude ramps up from standing still.
        Cuts the heading kick of the first steps. 0 = off.
    steering_gain
        Gyroscope steering: each radian of heading error lengthens the stride
        of one side and shortens the other by this fraction (capped at
        ``MAX_STEERING``). 0 = open loop.
    measure_from
        Distance and drift count from where the robot is this many seconds
        into the rollout, so falling or lunging forward at the start earns
        nothing. Only the start point moves: the course direction and the
        heading reference stay those of t = 0, as for steering and the race.

    The rules window (a 15 s rollout dilutes a breach during a 3 s race five
    times over):

    rules_until_m
        ``None`` (default): the body and leg rules are judged over the whole
        rollout, as they always were. Set: the score judges them on the steps
        from each rule's start up to and including the first step the core is
        this far ahead along the t = 0 heading (the race clock's projection),
        or the whole rollout if it never gets there. Fractions are of that
        window. The body rule starts at ``RULES_BODY_FROM_SECONDS``, the leg
        rule follows ``leg_gap_from_start``. Rollouts still last the full
        duration and distance still pays over all of it.
    rules_penalty
        What a breach costs in the window, as a multiple of the old flat and
        fraction costs. Only with ``rules_until_m``.
    """

    control_hz: float = 50.0
    max_joint_speed: float | None = SERVO_MAX_SPEED
    foot_friction_scale: float = 1.0
    min_body_clearance: float = 0.02
    min_leg_gap: float | None = None
    leg_gap_from_start: bool = False
    servo_kp: float = 1.0
    servo_kv: float = 1.0
    servo_torque_limit: float | None = None
    servo_armature: float = 0.0
    servo_frictionloss: float = 0.0
    control_delay: float = 0.0
    payload_mass: float = 0.0
    soft_start: float = 0.0
    steering_gain: float = 0.0
    measure_from: float = 0.0
    rules_until_m: float | None = None
    rules_penalty: float = DEFAULT_RULES_PENALTY

    def __post_init__(self) -> None:
        if self.rules_until_m is not None:
            _require_positive("rules_until_m", self.rules_until_m)
            _require_range("rules_until_m", self.rules_until_m, 0, 100, "m")
        _require_positive("rules_penalty", self.rules_penalty)
        _require_range("rules_penalty", self.rules_penalty, 0, 100, "x the old costs")
        if self.rules_until_m is None and self.rules_penalty != DEFAULT_RULES_PENALTY:
            msg = f"rules_penalty {self.rules_penalty!r} does nothing without rules_until_m"
            raise ValueError(msg)
        _require_positive("control_hz", self.control_hz)
        _require_positive("foot_friction_scale", self.foot_friction_scale)
        _require_positive("servo_kp", self.servo_kp)
        if self.max_joint_speed is not None:
            _require_positive("max_joint_speed", self.max_joint_speed)
        if self.servo_torque_limit is not None:
            _require_positive("servo_torque_limit", self.servo_torque_limit)
        _require_range("min_body_clearance", self.min_body_clearance, 0, 0.2, "m")
        if self.min_leg_gap is not None:
            _require_range("min_leg_gap", self.min_leg_gap, 0, LEG_GAP_RANGE, "m")
        if not isinstance(self.leg_gap_from_start, bool):
            msg = f"leg_gap_from_start must be true or false, got {self.leg_gap_from_start!r}"
            raise ValueError(msg)
        _require_range("servo_kv", self.servo_kv, 0, 100, "N m s/rad")
        _require_range("servo_armature", self.servo_armature, 0, 0.1, "kg m^2")
        _require_range("servo_frictionloss", self.servo_frictionloss, 0, 5, "N m")
        _require_range("control_delay", self.control_delay, 0, 1, "s")
        _require_range("payload_mass", self.payload_mass, 0, 5, "kg")
        _require_range("soft_start", self.soft_start, 0, 10, "s")
        _require_range("steering_gain", self.steering_gain, 0, 100, "per rad")
        _require_range("measure_from", self.measure_from, 0, 10, "s")

    def to_dict(self) -> dict[str, float | None]:
        data = asdict(self)
        # Without a rules window a config stays what it always was, key for
        # key; with one the strength goes along, whatever the default is then.
        if data.get("rules_until_m") is None:
            data.pop("rules_until_m", None)
            data.pop("rules_penalty", None)
        return data


def _is_number(value: object) -> bool:
    """A real number, but not a bool (JSON true would otherwise pass as 1)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_)


def _require_positive(name: str, value: float) -> None:
    if (
        not _is_number(value)
        or not math.isfinite(value)
        or value <= 0
    ):
        msg = f"{name} must be a positive finite number, got {value}"
        raise ValueError(msg)


def _require_range(name: str, value: float, low: float, high: float, unit: str) -> None:
    if not (
        _is_number(value)
        and math.isfinite(value)
        and low <= value <= high
    ):
        msg = f"{name} must be in [{low:g}, {high:g}] {unit}, got {value!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class Scenario:
    """One perturbation of the nominal conditions (domain randomisation).

    Factors multiply the nominal value; extras are added to it.

    The course fields (course_design.md 3.2) only act on a course terrain
    and are ignored on single floors, so one draw serves ``--terrains
    course flat``. On a course the sliding friction of surface ``i`` is
    ``(course_friction[i] if given else nominal_i * friction_scale) *
    foot_friction_scale``: an absolute band replaces the scale there while
    the scale still applies to the plain floors of the same run. Torsional
    friction comes from ``course_torsional`` or the section; condim,
    rolling friction and the step height always from the section. The ramp
    fields override the terrain's nominal ramp (``ramp_angle_deg`` 0.0 =
    no ramp; ``None`` = the terrain's value).

    The surface fields (surface_design.md 3.2, 4.4, 4.6) likewise act on a
    course only: ``ramp_offset`` (m from the start of its section's slot to
    the foot of a tied ramp) and ``ramp_top`` (plateau length, on a course
    built with one) override the terrain's; ``bump_shift`` = ``(u, v,
    flip)`` moves the bumpy mat's body by ``u`` / ``v`` pitches along /
    across the course and turns it half round when ``flip``; ``bump_softness``
    is mm of bump-apex penetration under a 12 N brick corner beyond the
    rigid build's own, mapped to the bump hulls' solref / solimp
    (``terrain.bump_contact_params``; 0 / None = rigid). A course without a
    mat accepts them and writes nothing. ``section_heights`` (S14; course
    only) gives the walking base per surface index, in m, with ``None``
    entries (or ``None`` for the field) nominal, checked in
    ``terrain.course_layout``; written to disk only when set, so old
    records keep their keys.

    The switch fields (surface_design.md 6) make the foot switches a
    ``-contact`` network reads (``HexapodSim.foot_switches``) as real as
    the lab's: a reading delay in control steps, a normal-force threshold
    in N (0 = any contact), a mounting offset in m (``switch_gap`` goes into
    ``geom_gap`` of the six feet, margin 0: MuJoCo lists the contacts inside
    the gap for the switch but keeps them out of the solver, so the physics
    is bit-identical), random flips per sample (bounce or dropout; they
    need ``switch_seed``) and a debounce (samples that must agree). The
    defaults are the ideal switch of ``foot_contacts()``: every stored
    ``-contact`` record and validation set reads as before. They act on any
    terrain and are checked here (``ValueError`` naming the field).

    Every field has a plain default (never a ``default_factory``): an
    instance unpickled from the six-field definition reads the class
    attributes and compares equal to a fresh one.
    """

    friction_scale: float = 1.0
    servo_scale: float = 1.0
    extra_delay: float = 0.0
    extra_payload: float = 0.0
    phase: float = 0.0  # where in its cycle the gait starts, as a fraction
    bump_seed: int | None = None  # another bump layout for rugged terrains
    course_order: tuple[int, ...] = ()  # slot k holds surface course_order[k]; () = as built
    course_friction: tuple[float, ...] = ()  # sliding friction per surface index; () = nominal
    course_torsional: tuple[float, ...] = ()  # likewise
    ramp_angle_deg: float | None = None  # None = the terrain's ramp; 0.0 = no ramp
    ramp_run: float | None = None
    ramp_at: float | None = None
    ramp_offset: float | None = None  # a tied ramp's foot offset in its section; None = nominal
    ramp_top: float | None = None  # plateau length; None = nominal
    bump_shift: tuple[float, ...] = ()  # (u, v, flip) of the mat body; () = as built
    bump_softness: float | None = None  # mm of apex penetration under 12 N beyond rigid; None = rigid
    switch_delay_steps: int = 0  # control steps between contact and reading
    switch_threshold: float = 0.0  # N of summed normal force for "down"; 0 = any contact
    switch_gap: float = 0.0  # m written into geom_gap of the six feet (margin 0)
    switch_flip: float = 0.0  # per-sample flip probability (bounce / dropout); needs switch_seed
    switch_debounce: int = 1  # samples that must agree
    switch_seed: int | None = None  # the flips' generator seed
    section_heights: tuple[float | None, ...] | None = None  # m per surface index; None = nominal

    def __post_init__(self) -> None:
        # Lists (JSON, numpy) become tuples, so equality and hashing do not
        # depend on how a scenario was built; the course values are checked
        # where they are used (terrain.course_layout), the switch fields here.
        for name in _SCENARIO_TUPLE_FIELDS:
            value = getattr(self, name)
            if isinstance(value, tuple):
                continue
            try:
                value = tuple(value)
            except TypeError:
                msg = f"scenario {name} must be a sequence, got {value!r}"
                raise ValueError(msg) from None
            object.__setattr__(self, name, value)
        heights = self.section_heights
        if heights is not None and not isinstance(heights, tuple):
            try:
                object.__setattr__(self, "section_heights", tuple(heights))
            except TypeError:
                msg = f"scenario section_heights must be a sequence or null, got {heights!r}"
                raise ValueError(msg) from None
        _check_switch_fields(self)

    def to_dict(self) -> dict[str, float | int | tuple | None]:
        data = asdict(self)
        if data["section_heights"] is None:  # S14: old records keep their keys
            del data["section_heights"]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        """Inverse of ``to_dict`` after a JSON round trip (lists -> tuples);
        missing keys take their defaults, unknown keys raise ``ValueError``."""
        unknown = sorted(set(data) - {field.name for field in fields(cls)})
        if unknown:
            msg = f"unknown scenario key(s): {', '.join(unknown)}"
            raise ValueError(msg)
        return cls(**data)


_SCENARIO_TUPLE_FIELDS = ("course_order", "course_friction", "course_torsional", "bump_shift")


def _is_integer(value: object) -> bool:
    """A whole number, but not a bool (JSON true would otherwise pass as 1)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool | np.bool_)


def _check_switch_fields(scenario: Scenario) -> None:
    """The switch fields of a scenario (surface_design.md 6), each within its
    limit, the counts whole numbers, and flips only with a seed."""
    delay, debounce = scenario.switch_delay_steps, scenario.switch_debounce
    if not _is_integer(delay) or not 0 <= delay <= MAX_SWITCH_DELAY_STEPS:
        msg = (f"scenario switch_delay_steps must be a whole number of control steps in "
               f"[0, {MAX_SWITCH_DELAY_STEPS}], got {delay!r}")
        raise ValueError(msg)
    _require_range("scenario switch_threshold", scenario.switch_threshold, 0.0,
                   MAX_SWITCH_THRESHOLD_N, "N")
    _require_range("scenario switch_gap", scenario.switch_gap, 0.0, MAX_SWITCH_GAP_M, "m")
    _require_range("scenario switch_flip", scenario.switch_flip, 0.0, MAX_SWITCH_FLIP,
                   "per sample")
    if not _is_integer(debounce) or not 1 <= debounce <= MAX_SWITCH_DEBOUNCE:
        msg = (f"scenario switch_debounce must be a whole number of samples in "
               f"[1, {MAX_SWITCH_DEBOUNCE}], got {debounce!r}")
        raise ValueError(msg)
    seed = scenario.switch_seed
    if seed is not None and (not _is_integer(seed) or not 0 <= seed < 2**32):
        msg = f"scenario switch_seed must be null or an integer in [0, 2**32), got {seed!r}"
        raise ValueError(msg)
    if scenario.switch_flip > 0 and seed is None:
        msg = (f"scenario switch_flip ({scenario.switch_flip!r}) needs switch_seed, the seed "
               f"of the flips")
        raise ValueError(msg)


NOMINAL = Scenario()


class FootSwitches:
    """The foot switches of one rollout under a scenario's switch fields
    (surface_design.md 6): raw contact in, the sensor's reading out, one
    sample per control step.

    The pipeline per sample is the sensor's: the threshold (applied by the
    caller, who reads the forces), then flips (each foot's sample inverted
    with probability ``switch_flip``, from the scenario's own generator so a
    rollout repeats in any process), then the debounce (the reported state
    changes only once the last ``switch_debounce`` samples agree; it starts
    "up"), then the delay (a ring buffer of ``switch_delay_steps`` readings,
    "up" until the first sample comes through). ``ideal`` says the pipeline
    is the identity, so the simulator can skip it (``switch_gap`` acts on
    the model, not here). ``read`` keeps the reading of the step it was
    last asked for, so asking twice in one control step samples once.
    """

    def __init__(self, scenario: Scenario, feet: int = len(LEG_NAMES)) -> None:
        self.ideal = (
            scenario.switch_delay_steps == 0 and scenario.switch_threshold == 0.0
            and scenario.switch_flip == 0.0 and scenario.switch_debounce == 1
        )
        self.threshold = float(scenario.switch_threshold)
        self._flip = float(scenario.switch_flip)
        self._rng = np.random.default_rng(scenario.switch_seed) if self._flip > 0 else None
        self._agree: deque[np.ndarray] = deque(maxlen=scenario.switch_debounce)
        self._state = np.zeros(feet, dtype=bool)
        self._delayed: deque[np.ndarray] = deque(
            np.zeros(feet, dtype=bool) for _ in range(scenario.switch_delay_steps)
        )
        self._step: int | None = None
        self._reading = np.zeros(feet, dtype=bool)

    def read(self, step: int, raw: np.ndarray) -> np.ndarray:
        """The switches' reading at control step ``step`` given the raw
        (thresholded) contact of each foot now; a fresh boolean array."""
        if step == self._step:
            return self._reading.copy()
        sample = np.asarray(raw, dtype=bool)
        if self._rng is not None:
            sample = sample ^ (self._rng.uniform(size=sample.shape) < self._flip)
        self._agree.append(sample)
        if len(self._agree) == self._agree.maxlen:
            stack = np.array(self._agree)
            agreed = (stack == stack[0]).all(axis=0)
            self._state = np.where(agreed, stack[0], self._state)
        self._delayed.append(self._state.copy())
        self._reading = self._delayed.popleft()
        self._step = step
        return self._reading.copy()


def check_duration(duration: float, terrains: tuple[Terrain, ...] = ()) -> None:
    """Reject rollouts shorter than ``MIN_EVAL_SECONDS``, absurdly long ones,
    and ones long enough to walk off a finite terrain in ``terrains``."""
    if not math.isfinite(duration) or duration < MIN_EVAL_SECONDS:
        msg = (
            f"Rollouts must last at least {MIN_EVAL_SECONDS:g} s of "
            f"simulated time, got {duration:g} s"
        )
        raise ValueError(msg)
    if duration > MAX_EVAL_SECONDS:
        msg = f"Rollouts may last at most {MAX_EVAL_SECONDS:g} s, got {duration:g} s"
        raise ValueError(msg)
    for terrain in terrains:
        if duration > max_rollout_seconds(terrain):
            msg = (
                f"{terrain.name} supports rollouts of at most "
                f"{max_rollout_seconds(terrain):g} s, got {duration:g} s"
            )
            raise ValueError(msg)


_WINDOW_RESULT_FIELDS = (
    "rules_until_m", "rules_penalty", "window_reached", "window_seconds",
    "window_min_clearance", "window_body_too_low", "window_min_leg_gap", "window_legs_too_close",
)


@dataclass(frozen=True)
class RolloutResult:
    """Outcome of one rollout, measured on the core along its heading at t = 0
    (from where it was at ``measured_from``, see ``SimConfig.measure_from``)."""

    duration: float  # simulated seconds
    forward: float  # m along the initial heading
    lateral: float  # m to the left of the initial heading
    yaw: float  # rad, accumulated heading change since t = 0 (counter-clockwise > 0)
    mean_height: float  # m, time-average height of the core origin
    # After the stand-up second: lowest gap between body (core + spine) and
    # floor in metres (< 0 = pressed into it), and the fraction of control
    # steps with the body closer than the required clearance.
    min_clearance: float
    body_too_low: float
    upright: bool
    diverged: bool
    off_terrain: bool = False  # walked off the edge of a finite floor (heightfield, course)
    # Seconds until the core first got RACE_DISTANCE ahead of where it
    # started (the race clock), or None if it never did.
    time_to_3m: float | None = None
    measured_from: float = 0.0  # s: forward and lateral count from here
    # After the stand-up second: smallest gap between two legs of one side in
    # metres (< 0 = overlapping; capped at LEG_GAP_RANGE; None = not
    # measured) and the fraction of control steps closer than min_leg_gap.
    min_leg_gap: float | None = None
    legs_too_close: float = 0.0
    # Width in metres of the narrowest lane, centred on the start line and
    # aligned with the t = 0 heading, that held every corner of every robot
    # box over the whole rollout (the real course is a 1.5 m lane). None =
    # not measured (``rollout(measure_lane=True)``: replay, report, heldout).
    lane: float | None = None
    # The rules window (SimConfig.rules_until_m; None: no window, the fields
    # below stay at their defaults and out of to_dict). min_clearance,
    # body_too_low, min_leg_gap and legs_too_close above always cover the whole
    # rollout; these cover the window: from each rule's start up to the first
    # step the core was rules_until_m ahead (window_reached), or the whole
    # rollout. window_seconds is when the window ended; a minimum is None if
    # its window held no step. The score reads these (the judged_* properties
    # say the same for the tables).
    rules_until_m: float | None = None
    rules_penalty: float = DEFAULT_RULES_PENALTY
    window_reached: bool = False
    window_seconds: float | None = None
    window_min_clearance: float | None = None
    window_body_too_low: float = 0.0
    window_min_leg_gap: float | None = None
    window_legs_too_close: float = 0.0

    @property
    def failed(self) -> bool:
        return self.diverged or self.off_terrain or not self.upright

    @property
    def judged_min_clearance(self) -> float | None:
        """The lowest body gap the score judges: the window's, or the whole rollout's."""
        return self.min_clearance if self.rules_until_m is None else self.window_min_clearance

    @property
    def judged_body_too_low(self) -> float:
        return self.body_too_low if self.rules_until_m is None else self.window_body_too_low

    @property
    def judged_min_leg_gap(self) -> float | None:
        return self.min_leg_gap if self.rules_until_m is None else self.window_min_leg_gap

    @property
    def judged_legs_too_close(self) -> float:
        return self.legs_too_close if self.rules_until_m is None else self.window_legs_too_close

    @property
    def fitness(self) -> float:
        if self.failed:
            if self.rules_until_m is not None:
                return FAILURE_FITNESS - self.rules_penalty * WORST_RULES_COST
            return FAILURE_FITNESS
        if self.rules_until_m is not None:
            return (
                self.forward
                - LATERAL_WEIGHT * abs(self.lateral)
                - YAW_WEIGHT * abs(self.yaw)
                - self.rules_penalty * (
                    (LOW_BODY_PENALTY + LOW_BODY_WEIGHT * self.window_body_too_low
                     if self.window_body_too_low > 0 else 0.0)
                    + (LEG_GAP_PENALTY + LEG_GAP_WEIGHT * self.window_legs_too_close
                       if self.window_legs_too_close > 0 else 0.0)
                )
            )
        low_body = (
            LOW_BODY_PENALTY + LOW_BODY_WEIGHT * self.body_too_low
            if self.body_too_low > 0
            else 0.0
        )
        close_legs = (
            LEG_GAP_PENALTY + LEG_GAP_WEIGHT * self.legs_too_close
            if self.legs_too_close > 0
            else 0.0
        )
        return (
            self.forward
            - LATERAL_WEIGHT * abs(self.lateral)
            - YAW_WEIGHT * abs(self.yaw)
            - low_body
            - close_legs
        )

    @property
    def speed(self) -> float:
        """Average forward speed in m/s over the measured part of the rollout."""
        measured = self.duration - self.measured_from
        return self.forward / measured if measured > 0 else 0.0

    def to_dict(self) -> dict[str, float | bool]:
        data = asdict(self)
        if data.get("rules_until_m") is None:  # the records of every other run keep their keys
            for name in _WINDOW_RESULT_FIELDS:
                data.pop(name, None)
        return {**data, "fitness": self.fitness, "speed": self.speed}


def _box_surface_points(half_size: np.ndarray, spacing: float = 0.025) -> np.ndarray:
    """Points covering the surface of a box, in the box frame."""
    axes = [np.linspace(-h, h, max(2, math.ceil(2 * h / spacing) + 1)) for h in half_size]
    points = []
    for fixed in range(3):
        a, b = (axis for axis in range(3) if axis != fixed)
        for side in (-half_size[fixed], half_size[fixed]):
            grid_a, grid_b = np.meshgrid(axes[a], axes[b], indexing="ij")
            face = np.empty((grid_a.size, 3))
            face[:, fixed] = side
            face[:, a] = grid_a.ravel()
            face[:, b] = grid_b.ravel()
            points.append(face)
    return np.unique(np.concatenate(points), axis=0)


def _floor_height_function(
    model: mujoco.MjModel, floor: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """Floor height under (N, 2) world xy points, for a plane or a heightfield.

    Heightfields are interpolated bilinearly between their grid points, which
    differs from MuJoCo's triangulated surface by well under a millimetre at
    the 5 cm cells used here.
    """
    base = float(model.geom_pos[floor][2])
    if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_HFIELD:
        return lambda xy: np.full(len(xy), base)

    field = model.geom_dataid[floor]
    nrow, ncol = int(model.hfield_nrow[field]), int(model.hfield_ncol[field])
    radius_x, radius_y, top = model.hfield_size[field][:3]
    start = model.hfield_adr[field]
    heights = model.hfield_data[start : start + nrow * ncol].reshape(nrow, ncol) * top
    origin = model.geom_pos[floor][:2]

    def height(xy: np.ndarray) -> np.ndarray:
        col = np.clip((xy[:, 0] - origin[0] + radius_x) / (2 * radius_x) * (ncol - 1), 0, ncol - 1)
        row = np.clip((xy[:, 1] - origin[1] + radius_y) / (2 * radius_y) * (nrow - 1), 0, nrow - 1)
        c0 = np.minimum(col.astype(int), ncol - 2)
        r0 = np.minimum(row.astype(int), nrow - 2)
        tc, tr = col - c0, row - r0
        low = heights[r0, c0] * (1 - tc) + heights[r0, c0 + 1] * tc
        high = heights[r0 + 1, c0] * (1 - tc) + heights[r0 + 1, c0 + 1] * tc
        return base + low * (1 - tr) + high * tr

    return height


def _course_height_function(layout: CourseLayout) -> Callable[[np.ndarray], np.ndarray]:
    """Floor height under (N, 2) world xy points on a course: the exact
    profile ``terrain.course_floor_height`` of ``layout`` (the upper envelope
    of the box top faces: the periodic section heights and the ramp tent).

    It runs on every belly point of every control step; the pure function
    costs 4-10 us per call on the ~1000 points, no more than a tabulation
    (which could also read another slot than the profile at a border float
    when ``k * L`` and ``floor(y / L)`` round differently).
    """
    return lambda xy: course_floor_height(layout, xy)


class HexapodSim:
    """One compiled ``(morphology, terrain)`` model, reusable across rollouts."""

    def __init__(
        self,
        morphology: HexapodConfig | None = None,
        terrain: Terrain | None = None,
        config: SimConfig | None = None,
    ) -> None:
        self.morphology = morphology or HexapodConfig()
        self.terrain = terrain or TERRAINS["flat"]
        self.config = config or SimConfig()

        # A callback left behind by other ARIEL code would override data.ctrl.
        mujoco.set_mjcb_control(None)

        world = build_world(self.terrain)
        world.spawn(
            build_hexapod(self.morphology).spec,
            position=(0.0, 0.0, spawn_height(world, terrain=self.terrain)),
        )
        self.model: mujoco.MjModel = world.spec.compile()
        self.data = mujoco.MjData(self.model)

        substeps = round(1.0 / (self.config.control_hz * self.model.opt.timestep))
        self.substeps = max(1, substeps)
        self.control_dt = self.substeps * self.model.opt.timestep

        def geom(name: str) -> int:
            return self.model.geom(ROBOT_PREFIX + name).id

        self.core_body = self.model.body(f"{ROBOT_PREFIX}core").id
        # Every floor geom (one on a single floor; the back pad, the section
        # boxes in slot order, the two ramp boxes and, with a nominal
        # plateau, the ramp_top box on a course), the first of which is
        # ARIEL's ``floor``.
        self._floors = floor_geom_ids(self.model)
        self._floor = int(self._floors[0])
        # The bumpy mat of a course (surface_design.md 4.1): every strip box
        # and bump hull of the one static body ``bumpmat`` (empty elsewhere),
        # the hulls alone (their contact softness is a scenario's), and the
        # section it models. A foot on a bump or a strip is on the floor.
        self._mat = bump_geom_ids(self.model)
        self._mat_body = bump_body_id(self.model)
        self._bumps = self._mat[self.model.geom_type[self._mat] == mujoco.mjtGeom.mjGEOM_MESH]
        self._mat_section = next(
            (i for i, section in enumerate(self.terrain.sections) if section.bumps), None,
        )
        self._is_floor = np.zeros(self.model.ngeom, dtype=bool)
        self._is_floor[self._floors] = True
        self._is_floor[self._mat] = True
        # Finite floors have an edge rule (_left_the_terrain); planes do not.
        self._finite = self.model.nhfield > 0 or self.terrain.is_course
        # A course's ramp boxes are rotated per scenario at runtime: MuJoCo
        # applies a geom's own quaternion only while geom_sameframe is 0
        # (course_design.md 0), and mj_setConst (in set_payload) recomputes
        # it from the current pose, so set_payload zeroes it again. Empty on
        # a single floor (nothing is written).
        floor_names = {int(g): self.model.geom(int(g)).name for g in self._floors}
        self._ramps = np.array([
            g for g, name in floor_names.items() if name in (*RAMP_GEOMS, RAMP_TOP_GEOM)
        ], dtype=int)
        self.model.geom_sameframe[self._ramps] = 0
        # The ramp boxes by name (``None`` for a plateau box the course does
        # not have) and the slabs: the back pad (slot 0) and ``floor_k``
        # (slot k), resolved by name so a third ramp box changes nothing
        # (surface_design.md 3.4).
        self._ramp_geoms = {
            name: next((g for g, n in floor_names.items() if n == name), None)
            for name in (*RAMP_GEOMS, RAMP_TOP_GEOM)
        }
        self._slabs = np.array([
            g for g, name in floor_names.items() if floor_slot(name) is not None
        ], dtype=int)
        self._feet = [geom(foot_geom_name(leg, self.morphology)) for leg in LEG_NAMES]
        # The foot switches (surface_design.md 6): which geom is which foot,
        # the feet's gap as built (restored after a rollout with a
        # ``switch_gap``), and the pipeline of the running rollout (``None``
        # outside one or at the ideal defaults: ``foot_switches`` is then
        # ``foot_contacts``).
        self._foot_index = np.full(self.model.ngeom, -1, dtype=int)
        self._foot_index[self._feet] = np.arange(len(self._feet))
        self._foot_gap = self.model.geom_gap[self._feet].copy()
        self._switches: FootSwitches | None = None
        self._control_step = -1
        self._belly = np.array([
            g
            for g in range(self.model.ngeom)
            if self.model.geom(g).name == f"{ROBOT_PREFIX}core"
            or self.model.geom(g).name.startswith(f"{ROBOT_PREFIX}spine_")
        ])
        self._body_points = [(g, _box_surface_points(self.model.geom_size[g])) for g in self._belly]
        # Every geom pair between two legs of one side, except the two hip
        # stators, which are both bolted to the body and never move.
        leg_geoms = {
            leg: [
                g for g in range(self.model.ngeom)
                if self.model.geom(g).name.startswith(f"{ROBOT_PREFIX}{leg}_")
            ]
            for leg in LEG_NAMES
        }
        stators = {
            g for g in range(self.model.ngeom)
            if self.model.geom(g).name.endswith("_hip_stator")
        }
        pairs = np.array([
            (ga, gb)
            for a, b in SAME_SIDE_LEG_PAIRS
            for ga in leg_geoms[a]
            for gb in leg_geoms[b]
            if not (ga in stators and gb in stators)
        ])
        self._leg_pair_a, self._leg_pair_b = pairs[:, 0], pairs[:, 1]
        # Bounding-sphere radii: a pair whose spheres are further apart than
        # the closest pair found so far cannot be closer.
        self._leg_pair_reach = (
            self.model.geom_rbound[self._leg_pair_a] + self.model.geom_rbound[self._leg_pair_b]
        )
        self._fromto = np.zeros(6)
        # Every robot geom is a box: the corners of its bounding box (exact)
        # give the lane the robot needs (``RolloutResult.lane``).
        self._robot_geoms = np.array([
            g for g in range(self.model.ngeom)
            if self.model.geom(g).name.startswith(ROBOT_PREFIX)
        ])
        signs = np.array(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0])).T.reshape(-1, 3)
        aabb = self.model.geom_aabb[self._robot_geoms]
        self._corner_offsets = aabb[:, None, :3] + aabb[:, None, 3:] * signs[None, :, :]
        # Course: the layout written into the model right now (its floor
        # heights, surfaces and ramp), the nominal one and the compiled
        # spawn height, which a raised slot 0 shifts (course_design.md 4.3).
        self._course_layout: CourseLayout | None = None
        self._nominal_layout: CourseLayout | None = None
        self._qpos0_z = float(self.model.qpos0[2])
        # The nominal profile's maximum within 1 m of the start line, which
        # the compiled spawn clears; a scenario's spawn follows its own
        # (surface_design.md 3.3).
        self._nominal_spawn = 0.0
        # set_friction on a course: the uniform value every section takes
        # instead of its nominal friction (replay --friction); None = nominal.
        self._course_friction: float | None = None
        if self.terrain.is_course:
            self._nominal_layout = course_layout(
                self.terrain, foot_scale=self.config.foot_friction_scale,
            )
            self._nominal_spawn = layout_spawn_height(self._nominal_layout)
            # Back pad = slot 0, floor_k = slot k mod n (slabs are in slot order).
            self._floor_slots = np.array([
                floor_slot(self.model.geom(int(g)).name) % self._nominal_layout.sections
                for g in self._slabs
            ])
            # The section boxes take the colour of the surface in their slot
            # (the back pad keeps ARIEL's floor look; videos only).
            self._coloured = np.array([
                self.model.geom(int(g)).name != FLOOR_GEOM for g in self._slabs
            ], dtype=bool)
        else:
            self._floor_height = _floor_height_function(self.model, self._floor)
        self._actuators = np.array([
            self.model.actuator(f"{ROBOT_PREFIX}{joint}_servo").id
            for joint in joint_names()
        ])
        # Velocity of the hinge each servo drives (gear 1), for the
        # torque-speed line.
        self._servo_dofs = np.array([
            self.model.jnt_dofadr[self.model.actuator_trnid[actuator, 0]]
            for actuator in self._actuators
        ])
        self._stall_torque: float | None = None
        # The servo's gearbox comes on top of whatever ARIEL gives the joint.
        self.model.dof_armature[self._servo_dofs] += self.config.servo_armature
        self.model.dof_frictionloss[self._servo_dofs] += self.config.servo_frictionloss
        self.servo_signs = self._calibrate_servo_signs()
        if self._nominal_layout is None:
            self.set_friction(self.terrain.friction)
        else:
            self._apply_course(NOMINAL)
        self._core_mass = float(self.model.body_mass[self.core_body])
        self._core_inertia = self.model.body_inertia[self.core_body].copy()
        self.set_servo_strength(1.0)
        self.set_payload(0.0)
        # Per-joint (min, max) of the targets actually sent in the last
        # rollout after the start-up ramp, i.e. after the range clip and the
        # slew limit. NaN if the rollout ended before the ramp was over.
        self.command_range = (np.full(NUM_JOINTS, np.nan), np.full(NUM_JOINTS, np.nan))

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    def _heading(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit forward and left vectors of the core, projected on the floor."""
        forward = self.data.xmat[self.core_body].reshape(3, 3)[:2, 1].copy()
        forward /= np.linalg.norm(forward)
        return forward, np.array([-forward[1], forward[0]])

    def _calibrate_servo_signs(self) -> np.ndarray:
        """Find, per servo, the sign that matches the normalised convention.

        Hip > 0 must move the foot forward and knee > 0 must lift it. The
        hinges are mirrored between the two sides, so this is measured on the
        model instead of assumed.

        Raises
        ------
        ValueError
            If a hinge rotation leaves a hip unable to swing its foot fore/aft
            or a knee unable to lift it.
        """
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        forward, _ = self._heading()
        directions = (np.array([*forward, 0.0]), np.array([0.0, 0.0, 1.0]))
        rest = data.geom_xpos[self._feet].copy()

        signs = np.ones(NUM_JOINTS)
        for i, joint in enumerate(joint_names()):
            qpos = model.joint(f"{ROBOT_PREFIX}{joint}_servo").qposadr[0]
            mujoco.mj_resetData(model, data)
            data.qpos[qpos] = 0.1
            mujoco.mj_forward(model, data)
            moved = data.geom_xpos[self._feet[i // 2]] - rest[i // 2]
            effect = moved @ directions[i % 2]
            if abs(effect) < MIN_JOINT_EFFECT * np.linalg.norm(moved):
                purpose = "swing the foot fore/aft" if i % 2 == 0 else "lift the foot"
                msg = (
                    f"{joint} cannot {purpose} with hip_rotation_deg="
                    f"{self.morphology.hip_rotation_deg}, knee_rotation_deg="
                    f"{self.morphology.knee_rotation_deg}"
                )
                raise ValueError(msg)
            signs[i] = 1.0 if effect > 0 else -1.0
        mujoco.mj_resetData(model, data)
        return signs

    def set_friction(self, friction: float) -> None:
        """Set the sliding friction of robot/floor contacts (no recompile).

        On a course the value replaces every section's nominal sliding
        friction (replay ``--friction``) and the nominal layout is written
        again; a scenario's ``course_friction`` band still replaces it for
        that rollout and ``friction_scale`` / ``foot_friction_scale`` still
        multiply it.

        Raises
        ------
        ValueError
            If ``friction`` is not positive.
        """
        _require_positive("friction", friction)
        if self._nominal_layout is not None:
            self._course_friction = friction
            self._apply_course(NOMINAL)
            return
        self.model.geom_friction[self._floor, 0] = friction
        self.model.geom_priority[self._floor] = 1
        if self.config.foot_friction_scale != 1.0:
            # The feet outrank the floor, so they must carry everything the
            # floor defines: torsional/rolling coefficients and the condim.
            for foot in self._feet:
                self.model.geom_friction[foot] = self.model.geom_friction[self._floor]
                self.model.geom_friction[foot, 0] = (
                    friction * self.config.foot_friction_scale
                )
                self.model.geom_condim[foot] = self.model.geom_condim[self._floor]
                self.model.geom_priority[foot] = 2

    def _apply_course(self, scenario: Scenario) -> None:
        """Write the course ``scenario`` describes into the compiled model in
        place (no recompile; course_design.md 4.3): the scenario's section
        order, bands and ramp over the terrain's nominal course, the uniform
        ``set_friction`` override and the foot material folded in, and the
        mat's contact softness (``bump_softness``). Pure until the layout
        and the contact rows are resolved, so a bad scenario raises
        ``ValueError`` before a float is written. ``NOMINAL`` restores the
        nominal course.
        """
        layout = course_layout(
            self.terrain, scenario, friction_override=self._course_friction,
            foot_scale=self.config.foot_friction_scale,
        )
        softness = getattr(scenario, "bump_softness", None)
        self._write_course(layout, bump_contact_params(softness))

    def _write_course(
        self,
        layout: CourseLayout,
        bump_contact: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    ) -> None:
        """Write a resolved course layout into the model arrays.

        Per floor box (slot s, surface ``layout.order[s]``): the friction
        triple, the condim and the top height (``geom_pos`` z: the slab top,
        ``Surface.slab_height``, which is the section height except under
        the mat's strips), and on the section boxes the surface's colour
        (``geom_rgba``, no physics); for the ramp boxes (``ramp_up``,
        ``ramp_down`` and ``ramp_top`` when the course has a plateau, by name): pose,
        size, the bounding data MuJoCo reads for a resized geom
        (``geom_rbound``, ``geom_aabb``) and the surface they carry
        (``layout.ramp_surface``, else the slot under the ramp foot); for
        the bumpy mat (surface_design.md 4.4-4.6): the pose of its one body
        (``body_pos`` at the first patch window's start, or at the last
        window's end turned half round when the shift flips it), the mat's
        friction triple and condim on every strip and hull and
        ``bump_contact`` = (solref, solimp) on the hulls (``None`` = rigid);
        ``qpos0`` z so the spawn follows the maximum of the applied profile
        within 1 m of the start line, as the compiled spawn follows the
        nominal one (surface_design.md 3.3: the same float as the old slot-0
        rule for every stored course run). ``geom_priority`` stays 1 from
        the build and ``geom_sameframe`` is zeroed in ``__init__`` /
        ``set_payload``. Writing the same layout twice writes the same
        floats, so applying the nominal layout after a scenario restores
        every array exactly.
        """
        model = self.model
        half_slab = COURSE_SLAB_M / 2
        if layout.ramp_top > 0 and self._ramp_geoms[RAMP_TOP_GEOM] is None:
            msg = (f"terrain {self.terrain.name!r} has no plateau box: a ramp_top of "
                   f"{layout.ramp_top:g} m needs a course whose nominal ramp_top > 0")
            raise ValueError(msg)
        slabs = self._slabs
        surfaces = np.array([(s.friction, s.torsional, s.rolling) for s in layout.surfaces])
        condims = np.array([s.condim for s in layout.surfaces])
        heights = np.array([s.slab_height for s in layout.surfaces])
        index = np.asarray(layout.order)[self._floor_slots]
        model.geom_friction[slabs] = surfaces[index]
        model.geom_condim[slabs] = condims[index]
        model.geom_pos[slabs, 2] = heights[index] - half_slab
        colours = np.array([surface_rgba(i) for i in range(len(layout.surfaces))])
        model.geom_rgba[slabs[self._coloured]] = colours[index[self._coloured]]

        at = self.terrain.ramp_at if layout.ramp is None else layout.ramp[2]
        foot = layout.ramp_surface or layout.slot_surface(int(layout.slot(at)))
        if layout.ramp is None:
            boxes = ramp_boxes(0.0, self.terrain.ramp_run, at, layout.base_height)
        else:
            boxes = ramp_boxes(*layout.ramp, layout.base_height, layout.ramp_top)
        ramp_geoms = [self._ramp_geoms[name] for name in RAMP_GEOMS]
        if self._ramp_geoms[RAMP_TOP_GEOM] is not None:
            ramp_geoms.append(self._ramp_geoms[RAMP_TOP_GEOM])
            if layout.ramp is None:
                boxes = (*boxes, ramp_top_box(0.0, self.terrain.ramp_run, at, 0.0, 0.0))
            else:
                boxes = (*boxes, ramp_top_box(*layout.ramp, layout.base_height, layout.ramp_top))
        for geom, box in zip(ramp_geoms, boxes):
            model.geom_pos[geom] = box.pos
            model.geom_quat[geom] = box.quat
            model.geom_size[geom] = box.size
            model.geom_rbound[geom] = float(np.linalg.norm(box.size))
            model.geom_aabb[geom] = (0.0, 0.0, 0.0, *box.size)
            model.geom_friction[geom] = (foot.friction, foot.torsional, foot.rolling)
            model.geom_condim[geom] = foot.condim

        if self._mat_body >= 0 and layout.bump_windows:
            mat = layout.surfaces[self._mat_section]
            _, _, flip = layout.bump_shift
            origin_y = layout.bump_windows[-1][1] if flip else layout.bump_windows[0][0]
            model.body_pos[self._mat_body] = (layout.bump_x[0], origin_y, mat.slab_height)
            quat = (0.0, 0.0, 0.0, 1.0) if flip else (1.0, 0.0, 0.0, 0.0)  # a half turn about z
            model.body_quat[self._mat_body] = quat
            model.geom_friction[self._mat] = (mat.friction, mat.torsional, mat.rolling)
            model.geom_condim[self._mat] = mat.condim
            solref, solimp = bump_contact_params(None) if bump_contact is None else bump_contact
            model.geom_solref[self._bumps] = solref
            model.geom_solimp[self._bumps] = solimp

        model.qpos0[2] = self._qpos0_z + (layout_spawn_height(layout) - self._nominal_spawn)
        self._course_layout = layout
        self._floor_height = _course_height_function(layout)

    def floor_height(self, xy: np.ndarray) -> np.ndarray:
        """Height of the floor under world (N, 2) xy points: the plane, the
        bilinear heightfield, or the exact course profile currently applied
        (sections, step and ramp)."""
        return self._floor_height(np.asarray(xy, dtype=float).reshape(-1, 2))

    def set_servo_strength(self, scale: float) -> None:
        """Apply the configured servo model, with gains and torque limit
        multiplied by ``scale`` (1 = as configured)."""
        _require_positive("servo scale", scale)
        kp, kv = self.config.servo_kp * scale, self.config.servo_kv * scale
        limit = self.config.servo_torque_limit
        self._stall_torque = None if limit is None else limit * scale
        for actuator in self._actuators:
            self.model.actuator_gainprm[actuator, 0] = kp
            self.model.actuator_biasprm[actuator, 1] = -kp
            self.model.actuator_biasprm[actuator, 2] = -kv
            self.model.actuator_forcelimited[actuator] = limit is not None
            if limit is not None:
                self.model.actuator_forcerange[actuator] = (-limit * scale, limit * scale)

    def _limit_torque_by_speed(self) -> None:
        """Apply the servo's torque-speed line for the next physics step.

        Towards the direction a hinge already turns, the servo can push with
        its stall torque only at standstill, falling linearly to zero at the
        no-load speed. Against the motion (braking) it keeps the full limit.
        """
        stall = self._stall_torque
        turning = self.data.qvel[self._servo_dofs]
        push = stall * np.clip(1 - np.abs(turning) / self.config.max_joint_speed, 0.0, 1.0)
        self.model.actuator_forcerange[self._actuators, 0] = np.where(turning < 0, -push, -stall)
        self.model.actuator_forcerange[self._actuators, 1] = np.where(turning > 0, push, stall)

    def _advance(self, segments: list[tuple[np.ndarray, int]]) -> None:
        """Step the physics, sending each servo command for its number of
        physics steps (a delay can switch commands within a control step)."""
        model, data = self.model, self.data
        speed_limited = self._stall_torque is not None and self.config.max_joint_speed is not None
        for command, physics_steps in segments:
            data.ctrl[self._actuators] = self.servo_signs * command
            if not speed_limited:
                mujoco.mj_step(model, data, nstep=physics_steps)
                continue
            for _ in range(physics_steps):
                self._limit_torque_by_speed()
                mujoco.mj_step(model, data)

    def set_payload(self, extra: float) -> None:
        """Carry ``payload_mass + extra`` kg in the core, spread like the core."""
        mass = self._core_mass + self.config.payload_mass + extra
        self.model.body_mass[self.core_body] = mass
        self.model.body_inertia[self.core_body] = self._core_inertia * mass / self._core_mass
        mujoco.mj_setConst(self.model, self.data)
        self.model.geom_sameframe[self._ramps] = 0  # see __init__; no-op on single floors

    # ------------------------------------------------------------------ #
    # Rollout
    # ------------------------------------------------------------------ #
    def body_clearance(self) -> float:
        """Smallest vertical gap between the body (core + spine) and the floor.

        Measured on points spread over the surface of each body box, against
        the local floor height, so bumps under the belly count. Negative when
        the body is pressed into the floor. Reads positions only; the physics
        is untouched.
        """
        if self._course_layout is not None:
            return self._course_clearance()
        gap = np.inf
        for geom, local in self._body_points:
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            points = self.data.geom_xpos[geom] + local @ rotation.T
            gap = min(gap, float(np.min(points[:, 2] - self._floor_height(points[:, :2]))))
        return gap

    def _course_clearance(self) -> float:
        """``body_clearance`` on a course: the same points and the same
        vertical gap, with one floor-height lookup for all of them (the
        course profile costs more per call than the plane's constant)."""
        xpos, xmat = self.data.geom_xpos, self.data.geom_xmat
        points = np.concatenate([
            xpos[geom] + local @ xmat[geom].reshape(3, 3).T for geom, local in self._body_points
        ])
        return float(np.min(points[:, 2] - self._floor_height(points[:, :2])))

    def leg_gap(self) -> float:
        """Smallest distance between two legs on the same side.

        Negative when they overlap, capped at ``LEG_GAP_RANGE``. Reads
        positions only; the physics is untouched.
        """
        model, data, fromto = self.model, self.data, self._fromto
        a, b = self._leg_pair_a, self._leg_pair_b
        centres = data.geom_xpos
        lower = np.linalg.norm(centres[a] - centres[b], axis=1) - self._leg_pair_reach
        best = LEG_GAP_RANGE
        for k in np.argsort(lower):
            if lower[k] >= best:
                break
            best = min(best, mujoco.mj_geomDistance(model, data, a[k], b[k], LEG_GAP_RANGE, fromto))
        return float(best)

    def foot_contacts(self) -> np.ndarray:
        """Which feet touch the floor, in ``LEG_NAMES`` order: what a switch
        under each foot would report. A foot is its leg's most distal geom
        (``foot_geom_name``); the floor is every floor geom and, on a course
        with the bumpy mat, every strip and bump of it (a foot on a bump is
        down). Reads the contact list only; the physics is untouched.

        Idealised: any touch counts (no force threshold, debounce, delay or
        noise). With the 45 degree knee the foot brick lands on the corner
        where its end face meets its lower edge, so the matching real sensor
        is a pad over that corner (the last ~2.5 cm), not a button in the
        middle of the end face, which is never pressed."""
        n = self.data.ncon
        if n == 0:
            return np.zeros(len(self._feet), dtype=bool)
        contact = self.data.contact
        g1, g2 = contact.geom1[:n], contact.geom2[:n]
        touching = np.concatenate([g2[self._is_floor[g1]], g1[self._is_floor[g2]]])
        return np.isin(self._feet, touching)

    def foot_forces(self) -> np.ndarray:
        """The normal force the floor puts on each foot, in N, in
        ``LEG_NAMES`` order: the sum of ``mj_contactForce``'s normal
        component over the foot's active floor contacts (a contact inside a
        ``switch_gap`` carries none). Reads the contact list only."""
        forces = np.zeros(len(self._feet))
        n = self.data.ncon
        if n == 0:
            return forces
        contact = self.data.contact
        g1, g2 = contact.geom1[:n], contact.geom2[:n]
        foot_of = np.where(self._is_floor[g1], self._foot_index[g2], -1)
        foot_of = np.where(self._is_floor[g2], self._foot_index[g1], foot_of)
        wrench = np.zeros(6)
        exclude = contact.exclude[:n]
        for k in np.flatnonzero((foot_of >= 0) & (exclude == 0)):
            mujoco.mj_contactForce(self.model, self.data, int(k), wrench)
            forces[foot_of[k]] += wrench[0]
        return forces

    def foot_switches(self) -> np.ndarray:
        """What the foot switches read now (surface_design.md 6): the ideal
        ``foot_contacts()`` outside a rollout or at a scenario's default
        switch fields, else the rollout's ``FootSwitches`` pipeline fed
        with the contacts (or, with a ``switch_threshold``, with
        ``foot_forces() >= threshold``), one sample per control step. The
        sensor a ``-contact`` network reads (``PerLegController.observe``)."""
        switches = self._switches
        if switches is None:
            return self.foot_contacts()
        if switches.threshold > 0:
            raw = self.foot_forces() >= switches.threshold
        else:
            raw = self.foot_contacts()
        return switches.read(self._control_step, raw)

    def _left_the_terrain(self) -> bool:
        """True once the core nears the edge of a finite floor (a heightfield
        or the course's boxes).

        The flat floors are MuJoCo planes, which collide as infinite. The
        rugged floor and the course are sized so that this only trips for
        implausibly fast (i.e. broken) motion.
        """
        if not self._finite:
            return False
        if self.terrain.is_course:
            x, y = self.data.xpos[self.core_body][:2]
            s = self.terrain.start_offset  # the boxes span y in [-(50 + s), 50 - s]
            return bool(
                y < -(COURSE_BEHIND_M + s - TERRAIN_EDGE_MARGIN)
                or y > COURSE_AHEAD_M - s - TERRAIN_EDGE_MARGIN
                or abs(x) > COURSE_WIDTH_M / 2 - TERRAIN_EDGE_MARGIN
            )
        limit = RUGGED_SIZE_M / 2 - TERRAIN_EDGE_MARGIN
        return bool(np.any(np.abs(self.data.xpos[self.core_body][:2]) > limit))

    def _lateral_extent(self, origin: np.ndarray, left: np.ndarray) -> float:
        """Largest sideways distance from the start line of any corner of any
        robot box, in metres (half the lane the robot needs right now)."""
        xpos = self.data.geom_xpos[self._robot_geoms, :2]
        xmat = self.data.geom_xmat[self._robot_geoms].reshape(-1, 3, 3)[:, :2, :]
        corners = xpos[:, None, :] + np.einsum("gij,gcj->gci", xmat, self._corner_offsets)
        return float(np.abs((corners.reshape(-1, 2) - origin) @ left).max())

    def front_reach(self) -> float:
        """How far ahead of the start line the robot reaches in its spawn
        pose: the largest forward coordinate (along the t = 0 heading, from
        the origin the core spawns at) of any corner of any robot box, in
        metres. A ramp whose foot is nearer than this to the start line
        starts under the robot (surface_design.md 3.3). Resets the
        simulation to the spawn pose."""
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        forward, _ = self._heading()
        xpos = data.geom_xpos[self._robot_geoms, :2]
        xmat = data.geom_xmat[self._robot_geoms].reshape(-1, 3, 3)[:, :2, :]
        corners = xpos[:, None, :] + np.einsum("gij,gcj->gci", xmat, self._corner_offsets)
        return float((corners.reshape(-1, 2) @ forward).max())

    def rollout(
        self,
        controller: GaitController,
        duration: float = MIN_EVAL_SECONDS,
        on_step: Callable[[HexapodSim], None] | None = None,
        scenario: Scenario = NOMINAL,
        *,
        measure_legs: bool = False,
        measure_lane: bool = False,
    ) -> RolloutResult:
        """Run the controller for ``duration`` simulated seconds from rest.

        The gap between neighbouring legs is measured when
        ``SimConfig.min_leg_gap`` is set or ``measure_legs`` asks for it (to
        report it for runs made before the rule, without a penalty).
        ``measure_lane`` reports the lane the robot needed
        (``RolloutResult.lane``); training rollouts skip it.

        ``scenario`` perturbs friction, servo strength, delay, payload and the
        gait's start phase for this rollout only (``bump_seed`` is handled by
        the caller, which needs a different terrain for it). On a course its
        course fields (section order, per-surface bands, ramp, the mat's
        shift and softness) are written into the model for the rollout and
        the nominal course is written back afterwards, bit-exactly
        (``_apply_course``); single floors ignore them. Its switch fields
        set up the foot switches of the rollout (``foot_switches``);
        ``switch_gap`` goes into ``geom_gap`` of the six feet and is taken
        out again afterwards (the physics is unchanged either way).

        A rollout fails (``FAILURE_FITNESS``, with a rules window below any
        breach, ``WORST_RULES_COST``) and stops early if the
        simulation or the controller output goes non-finite, or the robot
        walks off a finite floor (a heightfield or the course's boxes).

        Raises
        ------
        ValueError
            If ``duration`` is shorter than ``MIN_EVAL_SECONDS``, longer than
            ``MAX_EVAL_SECONDS``, or long enough to reach the edge of a
            finite terrain; on a course, if the scenario's course fields do
            not fit it (``terrain.course_layout``), before anything is
            written.
        """
        check_duration(duration, (self.terrain,))
        on_course = self._nominal_layout is not None
        nominal_friction = float(self.model.geom_friction[self._floor, 0])
        if scenario != NOMINAL:
            if on_course:
                self._apply_course(scenario)
            else:
                self.set_friction(nominal_friction * scenario.friction_scale)
            self.set_servo_strength(scenario.servo_scale)
            self.set_payload(scenario.extra_payload)
            if scenario.switch_gap:  # a switch proud of the edge: contacts listed, not solved
                self.model.geom_gap[self._feet] = scenario.switch_gap
        try:
            return self._rollout(
                controller, duration, on_step, scenario, measure_legs, measure_lane,
            )
        finally:
            self._switches = None
            if self._stall_torque is not None:  # undo the torque-speed line
                stall = self._stall_torque
                self.model.actuator_forcerange[self._actuators] = (-stall, stall)
            if scenario != NOMINAL:
                if on_course:
                    self._apply_course(NOMINAL)
                else:
                    self.set_friction(nominal_friction)
                self.set_servo_strength(1.0)
                self.set_payload(0.0)
                if scenario.switch_gap:
                    self.model.geom_gap[self._feet] = self._foot_gap

    def _rollout(  # noqa: C901, PLR0912, PLR0915 - one pass over the control loop
        self,
        controller: GaitController,
        duration: float,
        on_step: Callable[[HexapodSim], None] | None,
        scenario: Scenario,
        measure_legs: bool,
        measure_lane: bool,
    ) -> RolloutResult:
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        controller.reset()
        # The foot switches of this rollout; None at the ideal defaults, so
        # foot_switches() is foot_contacts() and old -contact records replay
        # bit for bit (the gap is in the model already).
        switches = FootSwitches(scenario, len(self._feet))
        self._switches = None if switches.ideal else switches
        self._control_step = -1

        # Start the gait clock part-way through its cycle. Stateful
        # controllers (the NA-CPG network) are stepped forward instead, at
        # the frequency they really run (NaCPG caps the gene).
        params = getattr(controller, "params", None)
        clock_offset = 0.0
        if scenario.phase and params is not None:
            clock_offset = scenario.phase / getattr(controller, "frequency", params.frequency)
            for k in range(round(clock_offset / self.control_dt)):
                controller(k * self.control_dt)
        elif scenario.phase and hasattr(controller, "observe"):
            # A clocked network just reads a shifted clock; stepping it ahead
            # would feed it sensors it has not read yet. Without a clock
            # there is no phase to shift.
            if controller.frequency is not None:
                clock_offset = scenario.phase / controller.frequency
        centre = None if params is None else params.offset.reshape(NUM_JOINTS)
        if (self.config.soft_start or self.config.steering_gain) and centre is None:
            msg = "soft_start and steering need a controller with gait params"
            raise ValueError(msg)
        left_hips = np.array([leg.startswith("L") for leg in LEG_NAMES for _ in range(2)])
        is_hip = np.tile([True, False], len(LEG_NAMES))

        # The course runs along the heading at t = 0. Distance counts from
        # `start`, which measure_from moves; the race always counts from t = 0.
        race_start = data.xpos[self.core_body][:2].copy()
        time_to_3m = None
        start = data.xpos[self.core_body].copy()
        forward, left = self._heading()
        heading = math.atan2(forward[1], forward[0])
        yaw = 0.0  # since t = 0, as the gyro sees it
        measure_steps = round(self.config.measure_from / self.control_dt)

        steps = math.ceil(duration / self.control_dt - 1e-9)
        # A delay of whole control steps plus `late` physics steps: each new
        # command reaches the servo `late` physics steps into a control step.
        delay = round((self.config.control_delay + scenario.extra_delay) / model.opt.timestep)
        delay_steps, late = divmod(delay, self.substeps)
        in_flight = deque([np.zeros(NUM_JOINTS)] * (delay_steps + (late > 0)))
        max_delta = (
            np.inf
            if self.config.max_joint_speed is None
            else self.config.max_joint_speed * self.control_dt
        )
        target = np.zeros(NUM_JOINTS)
        lowest = np.full(NUM_JOINTS, np.inf)
        highest = np.full(NUM_JOINTS, -np.inf)
        settle_steps = round(COMMAND_RANGE_SETTLE_SECONDS / self.control_dt)
        stand_up_steps = round(STAND_UP_SECONDS / self.control_dt)
        height_sum = 0.0
        low_steps = 0
        leg_rule = self.config.min_leg_gap
        measure_legs = measure_legs or leg_rule is not None
        leg_steps_from = 0 if self.config.leg_gap_from_start else stand_up_steps
        close_steps = 0
        min_leg_gap = np.inf
        min_clearance = np.inf
        # The rules window: it reads the same numbers, never the physics.
        rules_until = self.config.rules_until_m
        window_open = rules_until is not None
        window_reached = False
        window_end = steps
        body_from = round(RULES_BODY_FROM_SECONDS / self.control_dt) - 1  # state at (k + 1) dt
        window_low = window_close = 0
        window_clearance = window_gap = np.inf
        lane_half = self._lateral_extent(race_start, left) if measure_lane else 0.0
        elapsed = 0.0  # MuJoCo's auto-reset rewinds data.time, so count here
        diverged = off_terrain = False

        for step in range(steps):
            t = step * self.control_dt
            self._control_step = step  # one switch sample per control step
            if step == measure_steps and step > 0:
                start = data.xpos[self.core_body].copy()
            observe = getattr(controller, "observe", None)
            if observe is not None:  # sensor-driven controllers read the robot first
                observe(self)
            wanted = np.asarray(controller(t + clock_offset), dtype=float)
            if not np.all(np.isfinite(wanted)):
                diverged = True
                break
            if self.config.soft_start and t < self.config.soft_start:
                ramp = 0.5 * (1 - math.cos(math.pi * t / self.config.soft_start))
                wanted = centre + ramp * (wanted - centre)
            if self.config.steering_gain:
                # Turned left (yaw > 0): longer strides on the left side.
                turn = float(np.clip(self.config.steering_gain * yaw,
                                     -MAX_STEERING, MAX_STEERING))
                stride = np.where(left_hips, 1 + turn, 1 - turn)
                wanted = np.where(is_hip, centre + stride * (wanted - centre), wanted)
            wanted = np.clip(wanted, -JOINT_LIMIT, JOINT_LIMIT)
            target = np.clip(wanted, target - max_delta, target + max_delta)
            if step >= settle_steps:
                lowest, highest = np.minimum(lowest, target), np.maximum(highest, target)
            in_flight.append(target)
            if late:
                previous = in_flight.popleft()
                self._advance([(previous, late), (in_flight[0], self.substeps - late)])
            else:
                self._advance([(in_flight.popleft(), self.substeps)])
            elapsed = (step + 1) * self.control_dt

            # MuJoCo resets the state on these warnings, so qpos alone can
            # look healthy again after an explosion.
            # A blow-up MuJoCo does not warn about (e.g. an explicit
            # integrator at too coarse a step) still shows as absurd speed.
            if not np.all(np.isfinite(data.qpos)) or np.abs(data.qvel).max() > MAX_PLAUSIBLE_QVEL or any(
                data.warning[warning].number > 0 for warning in _INSTABILITY_WARNINGS
            ):
                diverged = True
                break
            if self._left_the_terrain():
                off_terrain = True
                break

            now_forward, _ = self._heading()
            now = math.atan2(now_forward[1], now_forward[0])
            turned = (now - heading + math.pi) % (2 * math.pi) - math.pi
            yaw += turned
            heading = now
            if time_to_3m is None and (
                (data.xpos[self.core_body][:2] - race_start) @ forward >= RACE_DISTANCE
            ):
                time_to_3m = elapsed
            height_sum += data.xpos[self.core_body][2]
            if step >= stand_up_steps:
                clearance = self.body_clearance()
                min_clearance = min(min_clearance, clearance)
                low_steps += clearance < self.config.min_body_clearance
            if window_open and step >= body_from:
                clearance = self.body_clearance() if step < stand_up_steps else clearance
                window_clearance = min(window_clearance, clearance)
                window_low += clearance < self.config.min_body_clearance
            if measure_legs and step >= leg_steps_from:
                gap = self.leg_gap()
                min_leg_gap = min(min_leg_gap, gap)
                close_steps += leg_rule is not None and gap < leg_rule
                if window_open:
                    window_gap = min(window_gap, gap)
                    window_close += leg_rule is not None and gap < leg_rule
            if window_open and (
                (data.xpos[self.core_body][:2] - race_start) @ forward >= rules_until
            ):
                window_open = False
                window_reached = True
                window_end = step + 1
            if measure_lane:
                lane_half = max(lane_half, self._lateral_extent(race_start, left))
            if on_step is not None:
                on_step(self)

        window = {}
        if rules_until is not None:
            # A failed rollout's window ends where the rollout did.
            done = round(elapsed / self.control_dt)
            window_end = min(window_end, done)
            window = {
                "rules_until_m": rules_until,
                "rules_penalty": self.config.rules_penalty,
                "window_reached": window_reached,
                "window_seconds": window_end * self.control_dt,
                "window_min_clearance": (
                    float(window_clearance) if np.isfinite(window_clearance) else None
                ),
                "window_body_too_low": window_low / max(window_end - body_from, 1),
                "window_min_leg_gap": (
                    float(window_gap) if measure_legs and np.isfinite(window_gap) else None
                ),
                "window_legs_too_close": window_close / max(window_end - leg_steps_from, 1),
            }
        seen = np.isfinite(lowest)
        self.command_range = (
            np.where(seen, lowest, np.nan),
            np.where(seen, highest, np.nan),
        )
        if diverged or off_terrain:
            return RolloutResult(
                duration=elapsed,
                forward=0.0,
                lateral=0.0,
                yaw=0.0,
                mean_height=0.0,
                min_clearance=0.0,
                body_too_low=1.0,
                upright=False,
                diverged=diverged,
                off_terrain=off_terrain,
                # A robot that walks off the end of the floor after crossing
                # the line did finish the race; a diverged one proves nothing.
                time_to_3m=None if diverged else time_to_3m,
                lane=2 * lane_half if measure_lane else None,
                **window,
            )

        moved = data.xpos[self.core_body][:2] - start[:2]
        up_z = data.xmat[self.core_body].reshape(3, 3)[2, 2]
        return RolloutResult(
            duration=float(data.time),
            forward=float(moved @ forward),
            lateral=float(moved @ left),
            yaw=yaw,
            mean_height=float(height_sum / steps),
            min_clearance=float(min_clearance),
            body_too_low=low_steps / (steps - stand_up_steps),
            min_leg_gap=float(min_leg_gap) if measure_legs else None,
            legs_too_close=close_steps / (steps - leg_steps_from),
            upright=bool(up_z > 0.5),
            diverged=False,
            time_to_3m=time_to_3m,
            measured_from=measure_steps * self.control_dt if measure_steps < steps else 0.0,
            lane=2 * lane_half if measure_lane else None,
            **window,
        )
