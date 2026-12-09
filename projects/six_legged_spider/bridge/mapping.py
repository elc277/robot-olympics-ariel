"""From normalised joint targets to servo pulses: the robot's own wiring.

    angle_deg = 90 + sign x degrees(target) + trim, clipped to the joint's mechanical
    limits and to 0-180, BEFORE any driver call
    pulse_us = 500 + 2000 x angle_deg / 180

robohatlib's ``ServoBoard.set_servo_multiple_angles`` drops the whole list on one angle
outside 0-180, so nothing out of range may get as far as a driver.

``HexapodSim.servo_signs`` describes the simulated model, not the robot: the real signs
come from the bench (``bridge.lab identify``). Every value in ``robot.example.json`` is a
guess and marked ``verified: false``; a walking run refuses to start while any joint is
unverified (``RobotMap.require_verified``).

Runs on the Pi: standard library and numpy only.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bridge.gait import JOINT_NAMES, NUM_JOINTS

CENTRE_DEG = 90.0
RANGE_DEG = 180.0
# The size of every joint swing rests on these two numbers and on the PCA9685's nominal clock
# (hardware.OSCILLATOR_HZ): that the DSS-M15 really moves 180 deg over 500-2500 us is
# (assumption). Trim fixes the centre, not this scale. `bridge.lab scale` measures it.
PULSE_MIN_US = 500.0
PULSE_MAX_US = 2500.0
CHANNELS_PER_BOARD = 16
MAX_TRIM_DEG = 45.0
I2C_ADDRESSES = range(0x08, 0x78)  # what `hardware.i2c_scan` covers


class RobotFileError(ValueError):
    """A robot file that must not be used: unreadable, malformed or self-contradictory."""


class UnverifiedRobot(RuntimeError):
    """A walking run was asked of a robot whose map is still partly a guess."""


def _whole_number(owner: str, label: str, value: object, allowed: range) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value not in allowed:
        msg = f"{owner}: {label} must be a whole number in {allowed.start}-{allowed.stop - 1}, got {value!r}"
        raise RobotFileError(msg)


def _flag(owner: str, label: str, value: object) -> None:
    """The JSON string "false" is truthy: only true and false may open a gate."""
    if not isinstance(value, bool):
        msg = f"{owner}: {label} must be true or false, got {value!r}"
        raise RobotFileError(msg)


@dataclass(frozen=True)
class BoardConfig:
    """One servo assembly board. Addresses follow its DIP switches (library default: P3 =
    switches 0, P4 = switches 1; (assumption) until the lab reads them). In a robot file an
    entry holds only what differs from that board's default, and ``null`` takes a default board
    out: nothing talks to it, and a stop does not reach it either."""

    name: str
    i2c_bus: int = 1
    pwm_address: int = 0x40
    expander_address: int = 0x20
    spi_bus: int = 0
    spi_cs: int = 0

    def __post_init__(self) -> None:
        owner = f"board {self.name}"
        _whole_number(owner, "i2c_bus", self.i2c_bus, range(256))
        _whole_number(owner, "pwm_address", self.pwm_address, I2C_ADDRESSES)
        _whole_number(owner, "expander_address", self.expander_address, I2C_ADDRESSES)
        _whole_number(owner, "spi_bus", self.spi_bus, range(256))
        _whole_number(owner, "spi_cs", self.spi_cs, range(256))


DEFAULT_BOARDS = {
    "P3": BoardConfig("P3", pwm_address=0x40, expander_address=0x20, spi_cs=0),
    "P4": BoardConfig("P4", pwm_address=0x41, expander_address=0x21, spi_cs=1),
}


@dataclass(frozen=True)
class JointMap:
    """One joint's wiring. ``verified`` = a person checked all of it on the robot."""

    name: str
    board: str
    channel: int
    sign: int
    trim_deg: float = 0.0
    min_deg: float = 0.0
    max_deg: float = RANGE_DEG
    verified: bool = False
    pot_per_volt: float | None = None  # deg per volt of this servo's potentiometer
    pot_offset: float | None = None  # deg at 0 V

    def __post_init__(self) -> None:
        if self.name not in JOINT_NAMES:
            msg = f"unknown joint {self.name!r}"
            raise RobotFileError(msg)
        if not isinstance(self.board, str):
            msg = f"{self.name}: board must be a name, got {self.board!r}"
            raise RobotFileError(msg)
        if isinstance(self.channel, bool) or not isinstance(self.channel, int) or not 0 <= self.channel < CHANNELS_PER_BOARD:
            msg = f"{self.name}: channel must be 0-{CHANNELS_PER_BOARD - 1}, got {self.channel!r}"
            raise RobotFileError(msg)
        if self.sign not in (1, -1) or isinstance(self.sign, bool):
            msg = f"{self.name}: sign must be +1 or -1, got {self.sign!r}"
            raise RobotFileError(msg)
        for label, value in (("trim_deg", self.trim_deg), ("min_deg", self.min_deg), ("max_deg", self.max_deg)):
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                msg = f"{self.name}: {label} must be a finite number, got {value!r}"
                raise RobotFileError(msg)
        if abs(self.trim_deg) > MAX_TRIM_DEG:
            msg = f"{self.name}: trim {self.trim_deg!r} deg is over {MAX_TRIM_DEG:g}: re-seat the horn instead"
            raise RobotFileError(msg)
        if not 0.0 <= self.min_deg < self.max_deg <= RANGE_DEG:
            msg = f"{self.name}: limits must satisfy 0 <= min < max <= 180, got {self.min_deg!r}, {self.max_deg!r}"
            raise RobotFileError(msg)
        if not self.min_deg <= CENTRE_DEG + self.trim_deg <= self.max_deg:
            msg = (f"{self.name}: the zero pose ({CENTRE_DEG + self.trim_deg:g} deg with its trim) is "
                   f"outside its limits {self.min_deg:g}-{self.max_deg:g}")
            raise RobotFileError(msg)
        _flag(self.name, "verified", self.verified)
        for label, value in (("pot_per_volt", self.pot_per_volt), ("pot_offset", self.pot_offset)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)
                                      or not math.isfinite(value)):
                msg = f"{self.name}: {label} must be a finite number or null, got {value!r}"
                raise RobotFileError(msg)


class Outputs(NamedTuple):
    """What one tick sends. Arrays are in canonical joint order; a joint without a map
    entry (a partial map in the lab) is NaN and not clipped."""

    angles_deg: np.ndarray
    clipped: np.ndarray
    pulses_us: dict[str, dict[int, float]]  # board -> channel -> microseconds


def angle_to_pulse_us(angle_deg: float) -> float:
    """The library's default ``ServoData.convert_angle_to_time``: 500-2500 us over 180 deg."""
    return PULSE_MIN_US + (PULSE_MAX_US - PULSE_MIN_US) * angle_deg / RANGE_DEG


def pulse_us_to_angle(pulse_us: float) -> float:
    return (pulse_us - PULSE_MIN_US) * RANGE_DEG / (PULSE_MAX_US - PULSE_MIN_US)


def _rotation(value: object) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        msg = f"imu.body_from_chip must be a 3 x 3 matrix ({error})"
        raise RobotFileError(msg) from error
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        msg = f"imu.body_from_chip must be a 3 x 3 matrix, got {value!r}"
        raise RobotFileError(msg)
    if not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-3) or np.linalg.det(matrix) < 0:
        msg = f"imu.body_from_chip must be a proper rotation (a flipped axis is not one), got {value!r}"
        raise RobotFileError(msg)
    return matrix


@dataclass(frozen=True)
class ImuConfig:
    """How the IMU sits in the core. ``v_body = body_from_chip @ v_chip``, with body x =
    right, y = forward, z = up (the simulator's). Unverified until the lab's sign tests:
    the Pololu board's position and orientation in the head unit are unknown."""

    body_from_chip: tuple[tuple[float, ...], ...] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    verified: bool = False
    i2c_bus: int = 5
    address: int = 0x6B

    def __post_init__(self) -> None:
        _flag("imu", "verified", self.verified)
        _whole_number("imu", "i2c_bus", self.i2c_bus, range(256))
        _whole_number("imu", "address", self.address, I2C_ADDRESSES)

    def matrix(self) -> np.ndarray:
        return _rotation(self.body_from_chip)


class RobotMap:
    """The wiring of the whole robot; may be partial while the lab fills it in."""

    def __init__(
        self, joints: dict[str, JointMap], boards: dict[str, BoardConfig] | None = None,
        imu: ImuConfig | None = None, battery_min_volts: float | None = None,
        expander_init: bool = False, pots: bool = False, notes: tuple[str, ...] = (),
    ) -> None:
        self.joints = dict(joints)
        self.boards = dict(DEFAULT_BOARDS if boards is None else boards)
        if not self.boards:
            msg = "a robot needs at least one board: a stop would have nothing to write to"
            raise RobotFileError(msg)
        self.imu = imu or ImuConfig()
        self.imu.matrix()
        self.battery_min_volts = battery_min_volts
        self.expander_init = expander_init
        self.pots = pots
        self.notes = tuple(notes)
        self._check_addresses()
        seen: dict[tuple[str, int], str] = {}
        for name, joint in self.joints.items():
            if name != joint.name:
                msg = f"entry {name!r} describes joint {joint.name!r}"
                raise RobotFileError(msg)
            if joint.board not in self.boards:
                msg = f"{name}: unknown board {joint.board!r}, known: {sorted(self.boards)}"
                raise RobotFileError(msg)
            place = (joint.board, joint.channel)
            if place in seen:
                msg = f"{name} and {seen[place]} are both on {joint.board} channel {joint.channel}"
                raise RobotFileError(msg)
            seen[place] = name
        self._order = [(i, self.joints.get(name)) for i, name in enumerate(JOINT_NAMES)]
        self._mapped = [(i, joint) for i, joint in self._order if joint is not None]

    def _check_addresses(self) -> None:
        """Two boards on one address would be one physical pin per channel, which the check
        by (board name, channel) below cannot see."""
        taken = {(self.imu.i2c_bus, self.imu.address): ("the IMU", None)}
        for name, board in self.boards.items():
            for label, address in (("PWM", board.pwm_address), ("expander", board.expander_address)):
                place = (board.i2c_bus, address)
                if place in taken:
                    holder, other = taken[place]
                    msg = f"{name}'s {label} chip and {holder} are both at {address:#04x} on I2C bus {board.i2c_bus}"
                    if other not in (None, name):
                        msg += (f". Give one its own address (JSON has no hex: {address:#04x} is {address}), or, if the "
                                f'robot has only one of them, take the other out under boards: "{name}": null or "{other}": null')
                    raise RobotFileError(msg)
                taken[place] = (f"{name}'s {label} chip", name)

    # --- reading the file ------------------------------------------------------ #
    @classmethod
    def from_dict(cls, data: object) -> RobotMap:
        if not isinstance(data, dict):
            msg = "a robot file holds one JSON object"
            raise RobotFileError(msg)
        joints_data = data.get("joints", {})
        if not isinstance(joints_data, dict):
            msg = "joints must be an object"
            raise RobotFileError(msg)
        allowed = {"board", "channel", "sign", "trim_deg", "min_deg", "max_deg", "verified",
                   "pot_per_volt", "pot_offset"}
        joints = {}
        for name, entry in joints_data.items():
            if not isinstance(entry, dict) or set(entry) - allowed or not {"board", "channel", "sign"} <= set(entry):
                msg = f"joint {name!r}: needs board, channel, sign; may have {sorted(allowed)}; got {entry!r}"
                raise RobotFileError(msg)
            joints[name] = JointMap(name=name, **entry)
        boards = dict(DEFAULT_BOARDS)
        boards_data = data.get("boards", {})
        if not isinstance(boards_data, dict):
            msg = "boards must be an object"
            raise RobotFileError(msg)
        for name, entry in boards_data.items():
            default = DEFAULT_BOARDS.get(name)
            if entry is None:  # the robot has no such board
                if default is None:
                    msg = f'board {name!r}: null takes out a default board, and there is no default {name!r}: {sorted(DEFAULT_BOARDS)}'
                    raise RobotFileError(msg)
                del boards[name]
                continue
            if not isinstance(entry, dict):
                msg = f"board {name!r} must be an object or null, got {entry!r}"
                raise RobotFileError(msg)
            inherited = {} if default is None else {k: v for k, v in asdict(default).items() if k != "name"}
            try:
                boards[name] = BoardConfig(name=name, **(inherited | entry))
            except TypeError as error:
                msg = f"board {name!r}: {error}"
                raise RobotFileError(msg) from error
        imu_data = data.get("imu", {})
        if not isinstance(imu_data, dict):
            msg = "imu must be an object"
            raise RobotFileError(msg)
        try:
            imu = ImuConfig(**{key: (tuple(map(tuple, value)) if key == "body_from_chip" else value)
                               for key, value in imu_data.items()})
        except TypeError as error:
            msg = f"imu: {error}"
            raise RobotFileError(msg) from error
        battery = data.get("battery_min_volts")
        if battery is not None and (isinstance(battery, bool) or not isinstance(battery, int | float)
                                    or not math.isfinite(battery)):
            msg = f"battery_min_volts must be a number or null, got {battery!r}"
            raise RobotFileError(msg)
        expander_init, pots = data.get("expander_init", False), data.get("pots", False)
        _flag("robot file", "expander_init", expander_init)
        _flag("robot file", "pots", pots)
        notes = data.get("notes", ())
        if not isinstance(notes, list | tuple) or not all(isinstance(note, str) for note in notes):
            msg = f"notes must be a list of strings, got {notes!r}"
            raise RobotFileError(msg)
        return cls(joints, boards, imu, battery, expander_init, pots, tuple(notes))

    @classmethod
    def load(cls, path: str | Path) -> RobotMap:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError) as error:
            msg = f"cannot read robot file {path} ({error})"
            raise RobotFileError(msg) from error
        try:
            return cls.from_dict(data)
        except RobotFileError as error:
            msg = f"{path}: {error}"
            raise RobotFileError(msg) from error

    def to_dict(self) -> dict:
        joints = {}
        for name in JOINT_NAMES:
            joint = self.joints.get(name)
            if joint is None:
                continue
            entry = {"board": joint.board, "channel": joint.channel, "sign": joint.sign,
                     "trim_deg": joint.trim_deg, "min_deg": joint.min_deg, "max_deg": joint.max_deg,
                     "verified": joint.verified}
            if joint.pot_per_volt is not None:
                entry |= {"pot_per_volt": joint.pot_per_volt, "pot_offset": joint.pot_offset}
            joints[name] = entry
        return {
            "notes": list(self.notes), "joints": joints,
            "boards": {**{name: {"i2c_bus": b.i2c_bus, "pwm_address": b.pwm_address,
                                 "expander_address": b.expander_address, "spi_bus": b.spi_bus,
                                 "spi_cs": b.spi_cs} for name, b in self.boards.items()},
                       # A default board taken out stays out: from_dict starts from the defaults.
                       **{name: None for name in DEFAULT_BOARDS if name not in self.boards}},
            "imu": {"body_from_chip": [list(row) for row in self.imu.body_from_chip],
                    "verified": self.imu.verified, "i2c_bus": self.imu.i2c_bus, "address": self.imu.address},
            "battery_min_volts": self.battery_min_volts, "expander_init": self.expander_init, "pots": self.pots,
        }

    def save(self, path: str | Path) -> None:
        """Atomically, so a dropped connection never leaves half a robot file."""
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        os.replace(temporary, path)

    # --- questions ------------------------------------------------------------- #
    def missing(self, names: tuple[str, ...] = JOINT_NAMES) -> list[str]:
        return [name for name in names if name not in self.joints]

    def unverified(self) -> list[str]:
        """The joints with no entry or an entry nobody has checked."""
        return [name for name in JOINT_NAMES
                if name not in self.joints or not self.joints[name].verified]

    def require_entries(self, names: tuple[str, ...]) -> None:
        """Motion commands refuse a joint they have no map entry for."""
        absent = self.missing(names)
        if absent:
            msg = f"no servo map entry for {', '.join(absent)}: run `bridge.lab identify` first"
            raise UnverifiedRobot(msg)

    def require_verified(self) -> None:
        """A walking run refuses every guess."""
        unverified = self.unverified()
        if unverified:
            msg = (f"refusing to walk: {len(unverified)} of {NUM_JOINTS} joints are unverified "
                   f"({', '.join(unverified)}). Check them with `bridge.lab identify`.")
            raise UnverifiedRobot(msg)

    def used_boards(self) -> list[str]:
        return sorted({joint.board for _, joint in self._mapped})

    def subset(self, names: tuple[str, ...]) -> RobotMap:
        """The same robot driving only these joints: the others get no pulses at all."""
        self.require_entries(names)
        return RobotMap({name: self.joints[name] for name in names}, self.boards, self.imu,
                        self.battery_min_volts, self.expander_init, self.pots, self.notes)

    def on_channel(self, board: str, channel: int) -> JointMap | None:
        """The joint the map has on this output, if any."""
        for joint in self.joints.values():
            if (joint.board, joint.channel) == (board, channel):
                return joint
        return None

    def with_joint(self, joint: JointMap) -> RobotMap:
        """``joint`` added or replaced. An unverified entry on the same channel goes: it is a
        guess that the bench has just contradicted (the example file guesses every channel).
        A verified one stays and the clash raises ``RobotFileError``."""
        joints = {**self.joints, joint.name: joint}
        other = self.on_channel(joint.board, joint.channel)
        if other is not None and other.name != joint.name and not other.verified:
            del joints[other.name]
        return RobotMap(joints, self.boards, self.imu,
                        self.battery_min_volts, self.expander_init, self.pots, self.notes)

    def with_imu(self, **changes: object) -> RobotMap:
        return RobotMap(self.joints, self.boards, replace(self.imu, **changes),
                        self.battery_min_volts, self.expander_init, self.pots, self.notes)

    # --- the mapping ------------------------------------------------------------ #
    def outputs(self, targets: np.ndarray) -> Outputs:
        """Angles and pulses for normalised targets (rad). Clipped before any driver call.

        Raises
        ------
        ValueError
            On a non-finite target: it must stop the robot, not reach it.
        """
        targets = np.asarray(targets, dtype=float)
        if targets.shape != (NUM_JOINTS,):
            msg = f"expected {NUM_JOINTS} targets, got shape {targets.shape}"
            raise ValueError(msg)
        angles = np.full(NUM_JOINTS, np.nan)
        clipped = np.zeros(NUM_JOINTS, dtype=bool)
        pulses: dict[str, dict[int, float]] = {}
        for i, joint in self._mapped:
            target = float(targets[i])
            if not math.isfinite(target):
                msg = f"non-finite target for {joint.name}: {target!r}"
                raise ValueError(msg)
            raw = CENTRE_DEG + joint.sign * math.degrees(target) + joint.trim_deg
            low = max(joint.min_deg, 0.0)
            high = min(joint.max_deg, RANGE_DEG)
            angle = min(max(raw, low), high)
            angles[i] = angle
            clipped[i] = angle != raw
            pulses.setdefault(joint.board, {})[joint.channel] = angle_to_pulse_us(angle)
        return Outputs(angles, clipped, pulses)

    def pot_targets(self, volts_by_joint: np.ndarray) -> np.ndarray:
        """Measured normalised joint angles from potentiometer voltages (NaN where no
        reading or no fit). Library default fit (assumption, per servo in practice)."""
        out = np.full(NUM_JOINTS, np.nan)
        for i, joint in self._mapped:
            volts = volts_by_joint[i]
            if not math.isfinite(volts) or volts < POT_DISCONNECTED_VOLTS:
                continue
            a = POT_PER_VOLT if joint.pot_per_volt is None else joint.pot_per_volt
            b = POT_OFFSET if joint.pot_offset is None else joint.pot_offset
            out[i] = joint.sign * math.radians(a * volts + b - CENTRE_DEG - joint.trim_deg)
        return out


# robohatlib testlib/TestConfig.py: a servo's voltage-to-angle line (y = a x + b). Its
# ServoBoard reads under 0.2 V as "not connected". Whether the wires exist: lab.
POT_PER_VOLT = 68.50117096018737
POT_OFFSET = -15.294412847106067
POT_DISCONNECTED_VOLTS = 0.2


def target_from_angle(angle_deg: float, joint: JointMap) -> float:
    """The normalised target (rad) an angle means for this joint: the map's inverse."""
    return joint.sign * math.radians(angle_deg - CENTRE_DEG - joint.trim_deg)


def power_group_clashes(robot: RobotMap) -> list[str]:
    """Knees sharing a DC/DC converter. robohatlib's two sources disagree on the groups:
    ``hardware.dox`` says channels {0, 4, 8, 12}, ... (channel % 4), ``PowerMonitorTimer``
    says 0-3, 4-7, ... (channel // 4). The doc gives 5 A per group; both are checked until
    the lab finds out which holds. (assumption: the doc's 5 A)."""
    groupings = {"channel % 4 (hardware.dox)": lambda c: c % 4,
                 "channel // 4 (PowerMonitorTimer)": lambda c: c // 4}
    notes = []
    for label, group_of in groupings.items():
        groups: dict[tuple[str, int], list[str]] = {}
        for joint in robot.joints.values():
            if joint.name.endswith("knee"):
                groups.setdefault((joint.board, group_of(joint.channel)), []).append(joint.name)
        notes += [f"{board} group {group} under {label}: {', '.join(names)}"
                  for (board, group), names in sorted(groups.items()) if len(names) > 2]
    return notes
