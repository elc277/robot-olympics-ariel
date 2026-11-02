"""The gait runtime: what runs on the robot's Raspberry Pi.

Standard library and numpy only (Python 3.11, assumption: Pi OS Bookworm). No
mujoco, ariel, torch or hexapod: ``tests/test_bridge.py`` proves it by importing
this file with those modules blocked. The tables below are local copies; the
same tests hold them equal to ``hexapod.morphology`` and ``hexapod.controller``.

``load_gait(path)`` reads a file written by ``bridge.export`` and returns an object
with ``reset()`` and ``step(t, sensors)``. ``step`` gives the 12 normalised joint
commands in canonical order (hip > 0 = foot forward, knee > 0 = foot up, on both
sides), exactly what the training controller's ``__call__`` computes.

``CommandShaper`` is the rest of the path to the servo, the part ``HexapodSim._rollout``
does in simulation, in its order: soft start, steering, clip to the hinge range, slew
limit. The simulator's control delay has no counterpart here: on the robot the delay
is physical. Nor does the scenario's clock offset: a run starts at t = 0.

Tested in the simulator only, on this Mac's numpy and BLAS. Nothing here has run on
a Pi: "exact" in the tests does not say that floats match to the bit there, and it
says nothing about the robot.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

SCHEMA_VERSION = 1

LEG_NAMES = ("L1", "L2", "L3", "R1", "R2", "R3")
JOINTS_PER_LEG = ("hip", "knee")
JOINT_NAMES = tuple(f"{leg}_{joint}" for leg in LEG_NAMES for joint in JOINTS_PER_LEG)
NUM_LEGS = len(LEG_NAMES)
NUM_JOINTS = len(JOINT_NAMES)
TRIPOD_A = ("L1", "R2", "L3")
TRIPOD_PHASE = np.array([0.0 if leg in TRIPOD_A else np.pi for leg in LEG_NAMES])
ALTERNATE_PHASE = np.array([0.0 if leg.startswith("L") else np.pi for leg in LEG_NAMES])

JOINT_LIMIT = np.pi / 2  # rad, the hinge range the commands are clipped to
MAX_STEERING = 0.5  # gyro steering never changes a side's stride by more than this

# Sensor scales: what a sensor reads while walking spans about +-1.
TILT_SCALE = 0.05
GYRO_SCALE = 0.5  # rad/s
HEADING_SCALE = 0.25  # rad
# Mirroring the IMU across the body's midplane (tilt x, gyro y, gyro z and heading flip).
IMU_MIRROR = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
# IMU (6), own command (2), front, rear and opposite commands (6), row (3).
BASE_LEG_INPUTS = 17

OSCILLATOR = "oscillator"
# The shared per-leg networks: (clock, side input, foot switches, leaky commands).
LEG_NETWORKS = {
    "neural-legs": ("tripod", False, False, False),
    "neural-legs-alternate": ("alternate", False, False, False),
    "neural-legs-sync": ("sync", True, False, False),
    "neural-legs-noclock": (None, True, False, False),
    "neural-legs-leaky": (None, True, False, True),
    "neural-legs-contact": (None, True, True, False),
}


class GaitFileError(ValueError):
    """A gait file that must not be run: unreadable, corrupted or not a known gait."""


class Sensors(NamedTuple):
    """What a sensor-driven gait reads, in the simulator's conventions (body x =
    right, y = forward, z = up; a left turn is positive).

    gravity_xy: x, y of the unit gravity direction in the body frame, (0, 0) when
    level. Fused, not the raw accelerometer: see ``NeuralController.observe``.
    gyro: turning rate in the body frame, rad/s. heading: rad turned since the
    start. feet: per leg in ``LEG_NAMES`` order, True = on the floor (only read
    by the contact networks).
    """

    gravity_xy: np.ndarray
    gyro: np.ndarray
    heading: float
    feet: np.ndarray | None = None


def canonical_checksum(data: dict) -> str:
    """Sha256 of a gait's content without its ``checksum`` key, in one spelling."""
    body = {key: value for key, value in data.items() if key != "checksum"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _array(parameters: dict, name: str, shape: tuple[int, ...]) -> np.ndarray:
    try:
        raw = np.asarray(parameters[name])
    except (KeyError, ValueError) as error:
        msg = f"parameter {name} is missing or malformed ({error!r})"
        raise GaitFileError(msg) from error
    if raw.dtype.kind not in "fi" or raw.shape != shape or not np.all(np.isfinite(raw)):
        msg = f"parameter {name} must be finite numbers of shape {shape}, got {raw.dtype} {raw.shape}"
        raise GaitFileError(msg)
    return raw.astype(float)


def _number(data: dict, name: str, low: float = -math.inf, *, optional: bool = False) -> float | None:
    """A finite number >= ``low``; ``None`` passes when ``optional``."""
    value = data.get(name)
    if value is None and optional:
        return None
    if (
        not isinstance(value, int | float) or isinstance(value, bool)
        or not math.isfinite(value) or value < low
    ):
        msg = f"{name} must be a finite number >= {low:g}, got {value!r}"
        raise GaitFileError(msg)
    return float(value)


def _positive(data: dict, name: str, *, optional: bool = False) -> float | None:
    value = _number(data, name, 0.0, optional=optional)
    if value is not None and value <= 0:
        msg = f"{name} must be positive, got {value!r}"
        raise GaitFileError(msg)
    return value


class Gait:
    """What every gait carries from its file; subclasses add ``step``."""

    offset: np.ndarray | None = None  # (6, 2): the centre of a CPG's swing; None for a network
    frequency: float | None = None  # Hz of the clock; None = no clock

    def __init__(self, data: dict) -> None:
        self.meta = data
        self.controller = data["controller"]
        self.control_dt = _positive(data, "control_dt")
        self.max_joint_speed = _positive(data, "max_joint_speed", optional=True)
        self.steering_gain = _number(data, "steering_gain", 0.0)
        self.soft_start = _number(data, "soft_start", 0.0)

    def reset(self) -> None:
        """Back to the state at the start of a run."""

    def step(self, t: float, sensors: Sensors | None = None) -> np.ndarray:
        """The 12 joint commands at time ``t`` (rad, normalised, before the shaper)."""
        raise NotImplementedError


def stance_swing_warp(theta: np.ndarray, duty: float) -> np.ndarray:
    """Stretch a uniform clock so stance takes ``duty`` of the cycle."""
    theta = np.mod(theta, 2 * np.pi)
    split = 2 * np.pi * duty
    stance = theta / (2 * duty)
    swing = np.pi + (theta - split) / (2 * (1 - duty))
    return np.where(theta < split, stance, swing)


class OscillatorGait(Gait):
    """``OscillatorController``: stateless, the output depends on ``t`` alone."""

    def __init__(self, data: dict) -> None:
        super().__init__(data)
        parameters = data.get("parameters")
        if not isinstance(parameters, dict):
            msg = "parameters must be an object"
            raise GaitFileError(msg)
        self.frequency = _positive(parameters, "frequency")
        self.duty = _positive(parameters, "duty")
        if self.duty >= 1:
            msg = f"duty must be below 1, got {self.duty!r}"
            raise GaitFileError(msg)
        self.leg_phase = _array(parameters, "leg_phase", (NUM_LEGS,))
        self.knee_lag = _array(parameters, "knee_lag", (NUM_LEGS,))
        self.amplitude = _array(parameters, "amplitude", (NUM_LEGS, 2))
        self.offset = _array(parameters, "offset", (NUM_LEGS, 2))

    def step(self, t: float, sensors: Sensors | None = None) -> np.ndarray:  # noqa: ARG002
        psi = stance_swing_warp(2 * np.pi * self.frequency * t + self.leg_phase, self.duty)
        wave = np.stack([np.cos(psi), np.sin(psi + self.knee_lag)], axis=1)
        return (self.offset + self.amplitude * wave).reshape(NUM_JOINTS)


def _leg_index(side: str, row: int) -> int:
    return LEG_NAMES.index(f"{side}{row}") if 1 <= row <= 3 else -1


class LegNetworkGait(Gait):
    """``ModularNeuralController``: one network shared by all six legs, with the
    previous commands, the IMU and the variant's clock, side and foot inputs."""

    def __init__(self, data: dict) -> None:
        super().__init__(data)
        if self.steering_gain or self.soft_start:
            msg = (f"steering_gain {self.steering_gain!r} and soft_start {self.soft_start!r}: "
                   f"steering and a soft start shape a CPG's swing, a network has none")
            raise GaitFileError(msg)
        variant, parameters = data.get("variant"), data.get("parameters")
        clock, side, contacts, leaky = LEG_NETWORKS[self.controller]
        if variant != {"clock": clock, "side": side, "contacts": contacts, "leaky": leaky}:
            msg = f"variant {variant!r} is not what {self.controller} reads"
            raise GaitFileError(msg)
        if not isinstance(parameters, dict):
            msg = "parameters must be an object"
            raise GaitFileError(msg)
        self._clock_mode, self._contacts = clock, contacts
        self.frequency = _positive(parameters, "frequency", optional=True)
        if (clock is None) != (self.frequency is None):
            msg = f"variant clock {clock!r} does not fit parameter frequency {self.frequency!r}"
            raise GaitFileError(msg)
        time_constant = _positive(parameters, "time_constant", optional=True)
        if leaky != (time_constant is not None):
            msg = f"variant leaky {leaky!r} does not fit parameter time_constant {time_constant!r}"
            raise GaitFileError(msg)
        self._follow = 1.0 if not leaky else min(1.0, self.control_dt / time_constant)

        inputs = BASE_LEG_INPUTS + side + 4 * contacts + (0 if clock is None else 2)
        weights = parameters.get("b_in")
        if not isinstance(weights, list) or not weights:
            msg = f"parameter b_in must be a list of weights, got {weights!r}"
            raise GaitFileError(msg)
        hidden = (len(weights),)
        self.w_in = _array(parameters, "w_in", (hidden[0], inputs))
        self.b_in = _array(parameters, "b_in", hidden)
        self.w_out = _array(parameters, "w_out", (2, hidden[0]))
        self.b_out = _array(parameters, "b_out", (2,))

        right = np.array([leg.startswith("R") for leg in LEG_NAMES])
        self._mirror = np.where(right[:, None], IMU_MIRROR, 1.0)
        self._side = np.where(right, -1.0, 1.0)[:, None] if side else None
        self._leg_phase = {"tripod": TRIPOD_PHASE, "alternate": ALTERNATE_PHASE}.get(
            clock, np.zeros(NUM_LEGS))
        rows = [int(leg[1]) for leg in LEG_NAMES]
        sides = [leg[0] for leg in LEG_NAMES]
        other = {"L": "R", "R": "L"}
        self._front = np.array([_leg_index(s, r - 1) for s, r in zip(sides, rows, strict=True)])
        self._rear = np.array([_leg_index(s, r + 1) for s, r in zip(sides, rows, strict=True)])
        self._opposite = np.array([_leg_index(other[s], r) for s, r in zip(sides, rows, strict=True)])
        self._rows = np.eye(3)[np.array(rows) - 1]
        self.reset()

    def reset(self) -> None:
        self._command = np.zeros(NUM_JOINTS)
        self._imu = np.zeros(6)
        self._feet = np.zeros(NUM_LEGS)
        self._landed = False

    def _read(self, sensors: Sensors | None) -> None:
        if sensors is None:
            msg = "this gait is a network: step() needs its sensors"
            raise ValueError(msg)
        self._imu = np.clip(np.concatenate([
            np.asarray(sensors.gravity_xy) / TILT_SCALE,
            np.asarray(sensors.gyro) / GYRO_SCALE,
            [sensors.heading / HEADING_SCALE],
        ]), -1.0, 1.0)
        if self._contacts:
            if sensors.feet is None:
                msg = "this gait reads foot switches: step() needs sensors.feet"
                raise ValueError(msg)
            touching = np.asarray(sensors.feet, dtype=bool)
            # The switches read "down" until the first foot touches: the
            # simulated robot is dropped onto the floor, the training saw this.
            self._landed = self._landed or bool(touching.any())
            self._feet = np.where(touching | (not self._landed), 1.0, -1.0)

    def _leg_inputs(self, t: float) -> np.ndarray:
        command = self._command.reshape(NUM_LEGS, 2) / (np.pi / 2)

        def of(legs: np.ndarray, values: np.ndarray) -> np.ndarray:
            return np.where(legs[:, None] >= 0, values[np.maximum(legs, 0)], 0.0)

        parts = [self._mirror * self._imu, command, of(self._front, command),
                 of(self._rear, command), of(self._opposite, command), self._rows]
        if self._side is not None:
            parts.append(self._side)
        if self._contacts:
            feet = self._feet[:, None]
            parts += [feet, of(self._front, feet), of(self._rear, feet), of(self._opposite, feet)]
        if self._clock_mode is not None:
            angle = 2 * np.pi * self.frequency * t + self._leg_phase
            parts += [np.sin(angle)[:, None], np.cos(angle)[:, None]]
        return np.concatenate(parts, axis=1)

    def step(self, t: float, sensors: Sensors | None = None) -> np.ndarray:
        self._read(sensors)
        inputs = self._leg_inputs(t)
        hidden = np.tanh(inputs @ self.w_in.T + self.b_in)
        output = (np.pi / 2) * np.tanh(hidden @ self.w_out.T + self.b_out).reshape(NUM_JOINTS)
        if self._follow == 1.0:
            self._command = output
        else:
            self._command = self._command + self._follow * (output - self._command)
        return self._command.copy()


class CommandShaper:
    """From a gait's commands to the servo target, as ``HexapodSim._rollout`` does:
    soft start, steering, clip to the hinge range, slew limit. Starts at the zero
    pose, like the simulator: the robot must be holding it when the clock starts."""

    def __init__(self, gait: Gait) -> None:
        self.gait = gait
        self._centre = None if gait.offset is None else gait.offset.reshape(NUM_JOINTS)
        speed = gait.max_joint_speed
        self._max_delta = np.inf if speed is None else speed * gait.control_dt
        self._left_hips = np.array([leg.startswith("L") for leg in LEG_NAMES for _ in range(2)])
        self._is_hip = np.tile([True, False], NUM_LEGS)
        self.reset()

    def reset(self) -> None:
        self._target = np.zeros(NUM_JOINTS)

    def shape(self, t: float, wanted: np.ndarray, yaw: float = 0.0) -> np.ndarray:
        """The target (rad, normalised) for a gait's output ``wanted`` at time ``t``,
        with ``yaw`` rad turned since the start (left > 0).

        Raises
        ------
        ValueError
            On a non-finite command, which must stop the robot, not reach it.
        """
        gait = self.gait
        wanted = np.asarray(wanted, dtype=float)
        if not np.all(np.isfinite(wanted)):
            msg = f"non-finite joint command at t = {t!r}: {wanted!r}"
            raise ValueError(msg)
        if gait.soft_start and t < gait.soft_start:
            ramp = 0.5 * (1 - math.cos(math.pi * t / gait.soft_start))
            wanted = self._centre + ramp * (wanted - self._centre)
        if gait.steering_gain:
            # Turned left (yaw > 0): longer strides on the left side.
            turn = float(np.clip(gait.steering_gain * yaw, -MAX_STEERING, MAX_STEERING))
            stride = np.where(self._left_hips, 1 + turn, 1 - turn)
            wanted = np.where(self._is_hip, self._centre + stride * (wanted - self._centre), wanted)
        wanted = np.clip(wanted, -JOINT_LIMIT, JOINT_LIMIT)
        self._target = np.clip(wanted, self._target - self._max_delta, self._target + self._max_delta)
        return self._target.copy()


def parse_gait(data: object) -> Gait:
    """The gait a parsed file describes.

    Raises
    ------
    GaitFileError
        If the content fails its checksum or is not a gait this runtime knows.
    """
    if not isinstance(data, dict):
        msg = "a gait file holds one JSON object"
        raise GaitFileError(msg)
    try:
        expected = canonical_checksum(data)
    except ValueError as error:  # NaN or Infinity in the file
        msg = f"checksum cannot be computed ({error})"
        raise GaitFileError(msg) from error
    if data.get("checksum") != expected:
        msg = f"checksum mismatch: the file says {data.get('checksum')!r}, its content is {expected!r}"
        raise GaitFileError(msg)
    if data.get("schema_version") != SCHEMA_VERSION:
        msg = (f"schema version {data.get('schema_version')!r}, this runtime reads "
               f"{SCHEMA_VERSION}: export the gait again")
        raise GaitFileError(msg)
    if data.get("joint_order") != list(JOINT_NAMES):
        msg = f"joint order {data.get('joint_order')!r} is not {list(JOINT_NAMES)!r}"
        raise GaitFileError(msg)
    if data.get("controller") == OSCILLATOR:
        return OscillatorGait(data)
    if isinstance(data.get("controller"), str) and data["controller"] in LEG_NETWORKS:
        return LegNetworkGait(data)
    msg = f"controller {data.get('controller')!r} is not one this runtime can run"
    raise GaitFileError(msg)


def load_gait(path: str | Path) -> Gait:
    """Read a gait written by ``bridge.export``.

    Raises
    ------
    GaitFileError
        If the file cannot be read, is not JSON, fails its checksum or does not
        describe a gait this runtime knows. Nothing is run from such a file.
    """
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError) as error:
        msg = f"cannot read {path} ({error})"
        raise GaitFileError(msg) from error
    try:
        data = json.loads(text)
    except ValueError as error:
        msg = f"{path} is not valid JSON ({error})"
        raise GaitFileError(msg) from error
    try:
        return parse_gait(data)
    except GaitFileError as error:
        msg = f"{path}: {error}"
        raise GaitFileError(msg) from error
