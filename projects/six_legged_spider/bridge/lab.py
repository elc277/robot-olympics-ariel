"""The lab tools, one per step, for the hour at the robot.

    python -m bridge.lab check                 no motion: versions, I2C, chips, 30 s of loop timing
    python -m bridge.lab identify              which channel drives which joint, signs, trims, limits
    python -m bridge.lab imu                   rest values, 1 g, tilt and turn signs and axes against the simulator's
    python -m bridge.lab scale                 one joint, by protractor: real degrees per commanded degree
    python -m bridge.lab sine                  the one-leg test against the predicted servo models
    python -m bridge.lab stand                 six legs, then a tripod, slowly
    python -m bridge.lab run gaits/x.json      the walk
    python -m bridge.lab stop                  all PWM off, chips asleep; only from the project folder
    python3 ~/bridge_run/bridge/stop.py        the same from any folder, in any fresh terminal: use this one

The review's order for the first visit (lever 8) has `sine` before `imu`; they do not depend
on each other. Rail voltage, pack and masses are by hand, see `check`'s output and README.md.

Every tool prints what to do and saves a CSV under --out. No motion unless stated: every
motion asks for a typed word first and refuses a joint with no entry in robot.json. Every tool
but `stop` refuses while another program has the robot's buses open. Add --fake to run any of
them on this machine's fake chips.

Nothing here has moved a real servo yet. Everything below the instructions is tested
against fake chips only.

Runs on the Pi: standard library and numpy only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import shlex
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from bridge.fake_hw import FakeRig, FakeScene, fake_robot_map
from bridge.gait import JOINT_NAMES, NUM_JOINTS, GaitFileError, load_gait
from bridge.hardware import (
    CHANNELS,
    ExpanderMonitor,
    HardwareError,
    RobotHardware,
    bus_numbers,
    i2c_clock_hz,
    i2c_scan,
    i2c_seconds,
    open_buses,
    open_pwm_buses,
    open_spi,
    other_bus_users,
)
from bridge.imu import (
    ONE_G_TOLERANCE,
    ImuConverter,
    ImuReading,
    estimate_mount,
    rest_quality,
    snap_mount,
)
from bridge.loop import ControlLoop, GaitSource, ImmediateGo, LoopConfig, RunResult, StdinGo, TickLog, TrajectorySource
from bridge.mapping import (
    CENTRE_DEG,
    DEFAULT_BOARDS,
    JointMap,
    RobotFileError,
    RobotMap,
    UnverifiedRobot,
    angle_to_pulse_us,
    power_group_clashes,
)
from bridge.safety import EXIT_STOP_FAILED, GuardClient, LoopFault, SafetyStop, StopRequested, stop_signals

CONFIRM_WORD = "MOVE"
GO_WORD = "GO"
DEFAULT_ROBOT = Path("robot.json")
DEFAULT_OUT = Path("lab_logs")
STOP_COMMAND = f"python3 {shlex.quote(str(Path(__file__).resolve().with_name('stop.py')))}"
POWER_CUT = ("Keep a hand on a physical power cut (the battery plug or an inline switch). The power board's "
             "button takes seconds, and if this program or the Pi dies the PWM chip keeps sending its last pulses. "
             f"From a second terminal: {STOP_COMMAND}")
# Hips of a stiff-servo gait reach -84 deg; the simulated hinge has no limit.
IDENTIFY_WIGGLE_DEG = 5.0
IDENTIFY_TRIM_STEP_DEG = 5.0  # one trim change is one unslewed pulse; a hip meets its neighbour at about 38 deg
NO_MOTION_HINT = ('Nothing moved on this board. Whatever `check` said about the power-good bits (they may float until '
                  'something sets the chip up), try "expander_init": true in robot.json: it repeats the library\'s '
                  "expander writes, which turn GP4-GP7 into outputs driven low (GP7's function is unknown).")

# Review lever 3, /phase4/e4_bench.json: robot pinned in the air, the simulator's command path.
# (gain, lag ms); knee step (t63 s, t90 s). Predictions from the simulator, none of them
# measured; "weak" and "geared" are assumed servos (experiments/*.json). Each pairs a command
# with the joint angle AFTER that tick's physics: see ``to_prediction_pairing``.
PREDICTED_SINE = {
    ("L2_hip", 0.8): {"soft": (0.208, 273.1), "datasheet": (1.029, 7.9), "geared": (1.04, 12.1), "weak": (1.04, 12.1)},
    ("L2_hip", 2.0): {"soft": (0.078, 125.3), "datasheet": (0.83, 138.3), "geared": (0.678, 154.3), "weak": (0.576, 153.0)},
    ("L2_knee", 0.8): {"soft": (0.206, 258.1), "datasheet": (0.997, 8.5), "geared": (1.005, 11.5), "weak": (1.005, 11.5)},
    ("L2_knee", 2.0): {"soft": (0.08, 109.2), "datasheet": (0.979, 9.2), "geared": (1.001, 20.5), "weak": (0.876, 48.2)},
}
PREDICTED_KNEE_STEP = {"soft": (1.08, 2.4), "datasheet": (0.14, 0.18), "geared": (0.16, 0.20), "weak": (0.20, 0.28)}
SCALE_TEST_DEG = 30.0
SCALE_RAMP_DEG_S = 30.0
SCALE_TOLERANCE = 0.03  # (assumption) a protractor by hand reads about +-1 deg of 60
SINE_AMPLITUDE = 0.5  # rad
SINE_HZ = (0.8, 2.0)
KNEE_STEP_RAD = math.radians(60.0)
STEP_AT = 1.0  # s into its window, as in the prediction

STAND_RAMP_RAD_S = 0.2
STAND_KNEES = (-0.45, -0.9)
TRIPOD_B = ("R1", "L2", "R3")
SWING_KNEE = 0.4  # as in review lever 4's pose
DEFAULT_MAX_TILT_DEG = 60.0


class Refused(RuntimeError):
    """The person said no, or typed something other than the word."""


@dataclass
class Console:
    """How a tool talks to the person; tests script it."""

    ask: Callable[[str], str] = input
    go: Callable[[], object] | None = None

    def confirm(self, what: str) -> None:
        """Raises ``Refused`` unless the exact word comes back."""
        answer = self.ask(f"{what}\nType {CONFIRM_WORD} to go on, anything else to stop: ").strip()
        if answer != CONFIRM_WORD:
            msg = "not confirmed: nothing moved"
            raise Refused(msg)

    def gate(self) -> object:
        return StdinGo(GO_WORD) if self.go is None else self.go()


@dataclass
class Rig:
    """Robot map and hardware, real or fake; everything else in this file is the same."""

    robot: RobotMap
    hardware: RobotHardware
    fake: FakeRig | None
    robot_path: Path | None
    out: Path

    def log_path(self, tool: str) -> Path:
        self.out.mkdir(parents=True, exist_ok=True)
        return self.out / f"{tool}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"

    def show(self, motion: str | None) -> None:
        """Under --fake, plays what the person is told to do. Nothing on the robot."""
        if self.fake is not None:
            self.fake.scene.play(motion)


def open_rig(args: argparse.Namespace, *, need_file: bool = True, empty_fake: bool = False) -> Rig:
    robot_path: Path | None = args.robot
    if args.fake:
        if robot_path is not None:
            robot = RobotMap.load(robot_path)
        else:
            robot = RobotMap({}) if empty_fake else fake_robot_map(pots=args.fake_pots)
        rig = FakeRig(FakeScene(), wire_hz=args.fake_wire_hz)
        if args.fake_flip:
            sign_table = {"gyro": rig.scene.gyro_signs, "accel": rig.scene.accel_signs}
            for flip in args.fake_flip:
                kind, axis = flip.split("_")
                sign_table[kind]["xyz".index(axis)] = -1.0
        spi = rig.spi_factory if robot.pots else None
        return Rig(robot, RobotHardware(robot, rig.buses, spi), rig, robot_path, args.out)
    robot_path = robot_path or DEFAULT_ROBOT
    if need_file or robot_path.exists():
        robot = RobotMap.load(robot_path)
    else:
        robot = RobotMap({})
    users = [] if args.ignore_bus_users else other_bus_users(bus_numbers(robot))
    if users:
        msg = ("another program is on the robot's buses and would fight this one: "
               + "; ".join(users) + ". Stop it first (--ignore-bus-users if you know it is harmless)")
        raise HardwareError(msg)
    return Rig(robot, RobotHardware(robot, open_buses(robot), open_spi if robot.pots else None),
               None, robot_path, args.out)


def _ask_number(console: Console, prompt: str) -> float:
    """A typo asks again: it must not end a session with a servo in the middle of a test."""
    while True:
        typed = console.ask(prompt).strip()
        try:
            value = float(typed)
        except ValueError:
            print(f"{typed!r} is not a number")
            continue
        if math.isfinite(value):
            return value
        print(f"{typed!r} is not a finite number")


def _save_rows(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _tool_stop_path(args: argparse.Namespace, hardware: RobotHardware) -> SafetyStop:
    """A tool's stop path, which ``main`` looks at however the tool ends: an exception after a
    failed stop is still a failed stop. (``run``, ``sine`` and ``stand`` go through
    ``ControlLoop``, which never raises, and ``_print_result``.)"""
    safety = SafetyStop(hardware.stop_outputs)
    vars(args).setdefault("stop_paths", []).append(safety)
    return safety


def _print_result(result: RunResult) -> int:
    report = result.report
    print(f"\nstopped: {result.reason}{' (' + result.detail + ')' if result.detail else ''}")
    print(f"ticks {result.ticks}, overruns {result.overruns}, skipped {result.skipped}, "
          f"ticks with a clipped joint {result.clipped_ticks}, failed IMU reads {result.imu_failures}, "
          f"IMU register glitches {result.imu_register_glitches}")
    for name, value in result.timing_summary().items():
        print(f"  {name:14} {value:8.2f}")
    if result.log_path is not None:
        print(f"log: {result.log_path}")
    if result.tracebacks:
        print(result.tracebacks)
    if report is None or not report.outputs_off:
        print("OUTPUTS MAY STILL BE ACTIVE: CUT THE POWER.")
        return EXIT_STOP_FAILED
    print("outputs off and chip asleep, as far as the chip acknowledged it: "
          "if a servo still holds, cut the power and report it.")
    return 0 if result.reason in ("complete", "run_cap") else 1


# --- check ---------------------------------------------------------------------- #
def _versions() -> list[list[object]]:
    rows: list[list[object]] = [["python", platform.python_version()], ["numpy", np.__version__]]
    for package in ("smbus2", "spidev", "robohatlib"):
        try:
            rows.append([package, importlib.metadata.version(package)])
        except importlib.metadata.PackageNotFoundError:
            rows.append([package, "not installed as a package"])
    for label, path in (("board", "/proc/device-tree/model"), ("os", "/etc/os-release")):
        try:
            text = Path(path).read_text(errors="replace").replace("\0", "")
        except OSError:
            continue
        rows.append([label, text.splitlines()[0].strip() if text else ""])
    return rows


def tool_check(args: argparse.Namespace, console: Console) -> int:  # noqa: ARG001
    print("CHECK: no servo moves. The PWM chips are put to sleep at the start and stay asleep, so "
          "any servo a lab program is holding goes limp now: support the robot.")
    rig = open_rig(args, need_file=False)
    rows: list[list[object]] = _versions()
    for label, value in rows:
        print(f"  {label:12} {value}")
    users = other_bus_users(bus_numbers(rig.robot))
    print(f"  other programs on the robot's buses: {users or 'none found'}")
    rows.append(["other_users", json.dumps(users)])

    for number, bus in rig.hardware.buses.items():
        found = i2c_scan(bus)
        clock = i2c_clock_hz(number)
        print(f"  I2C bus {number}: {[hex(a) for a in found]}, device tree clock {clock or 'unknown'} Hz")
        rows += [[f"i2c{number}_found", " ".join(hex(a) for a in found)], [f"i2c{number}_clock_hz", clock]]

    hw = rig.hardware
    for name, chip in hw.pwm.items():
        try:
            state = chip.read_state()
        except OSError as error:
            print(f"  {name}: no PCA9685 at {chip.address:#04x} ({error})")
            rows.append([f"{name}_pca9685", "absent"])
            continue
        print(f"  {name}: PCA9685 before our init: "
              + ", ".join(f"{key} {value:#04x}" for key, value in state.items()))
        rows += [[f"{name}_{key}", hex(value)] for key, value in state.items()]
        board = rig.robot.boards[name]
        try:
            expander = ExpanderMonitor(hw.buses[board.i2c_bus], board.expander_address).read()
        except OSError as error:
            print(f"  {name}: no expander at {board.expander_address:#04x} ({error})")
        else:
            good = expander["GPIO"] & 0x0F
            print(f"  {name}: expander {expander}; DC/DC power good bits {good:04b} "
                  "(1 = good, by robohatlib; all inputs and pull-ups only if a program set them up)")
            rows.append([f"{name}_power_good", f"{good:04b}"])
    for note in power_group_clashes(rig.robot):
        print(f"  warning: three knees on one DC/DC: {note}")

    safety = _tool_stop_path(args, hw)
    try:
        with stop_signals():
            scale = hw.init_imu()
            if scale is None:
                print(f"  IMU: not available: {hw.imu_error}")
                rows.append(["imu", hw.imu_error])
            else:
                print(f"  IMU: WHO_AM_I {hw.imu.who_am_i:#04x}, registers "
                      + ", ".join(f"{k} {v:#04x}" for k, v in hw.imu.registers.items())
                      + f"; {scale.g_per_lsb * 1000:.3f} mg/LSB, {math.degrees(scale.rad_s_per_lsb) * 1000:.2f} mdps/LSB")
                rows += [["imu_who_am_i", hex(hw.imu.who_am_i)], ["g_per_lsb", scale.g_per_lsb],
                         ["rad_s_per_lsb", scale.rad_s_per_lsb]]
            hw.init_optional()
            volts = hw.read_battery()
            print(f"  battery: {'unreadable' if volts is None else f'{volts:.2f} V'} (unverified scale; "
                  "robohatlib's 3S table would shut a Pi down under 11.24 V, this tool does not)")
            rows.append(["battery_v", volts])
            pots = hw.read_pots() if rig.robot.pots else None
            print(f"  potentiometers: {'off in robot.json' if not rig.robot.pots else pots}")
            result = _timing_loop(rig, args.seconds)
    finally:
        report = safety.stop("check")
    if not report.outputs_off:
        print(f"STOP FAILED: {report.failures}")
    summary = result.timing_summary()
    period_budget = 20.0
    print(f"  loop over {args.seconds:g} s, chip asleep, real bursts and IMU reads: "
          + ", ".join(f"{k} {v:.2f}" for k, v in summary.items()))
    print(f"  overruns {result.overruns}, skipped {result.skipped}; budget {period_budget:g} ms a tick")
    clock = i2c_clock_hz(next(iter(hw.buses))) or 100_000
    print(f"  on the wire at {clock / 1000:g} kHz: one 12-channel burst {i2c_seconds(50, clock) * 1000:.2f} ms "
          f"(the library's update {i2c_seconds(576, clock) * 1000:.1f} ms); compare with loop_ms above")
    rows += [[key, value] for key, value in summary.items()]
    rows += [["overruns", result.overruns], ["skipped", result.skipped]]
    path = rig.log_path("check")
    _save_rows(path, ["item", "value"], rows)
    print(f"saved {path}")
    print("BY HAND NOW: multimeter on a servo connector, idle and later with six knees loaded (rail voltage); "
          "which pack is on the robot and is it 3S; photograph which socket drives which servo; "
          "scale: core with battery and boards, one hinge with servo, one brick.")
    return 0 if report.outputs_off else EXIT_STOP_FAILED


def _timing_loop(rig: Rig, seconds: float) -> RunResult:
    """The real tick with the PWM asleep: real bursts and reads, no pulses anywhere."""
    robot = rig.robot if rig.robot.joints else _all_channels_scratch(rig.robot)
    hw = RobotHardware(robot, rig.hardware.buses, sleep=rig.hardware._sleep)  # noqa: SLF001
    hw.init_pwm()
    hw.imu, hw.battery, hw.pots = rig.hardware.imu, rig.hardware.battery, rig.hardware.pots
    source = TrajectorySource(lambda t: np.full(NUM_JOINTS, 0.3 * math.sin(t)), seconds, name="check")
    loop = ControlLoop(source, robot, hw, LoopConfig(cap_seconds=seconds + 1.0, max_consecutive_overruns=10 ** 9),
                       TickLog(rig.log_path("check-loop")))
    scale = hw.imu.scale if hw.imu is not None else None
    if scale is not None:
        loop.converter = ImuConverter(robot.imu.matrix(), scale)
    loop.begin()
    try:
        loop.result.reason = loop._ticks(loop.clock.monotonic())  # noqa: SLF001
    finally:
        loop.log.close()
    return loop.result


def _all_channels_scratch(robot: RobotMap) -> RobotMap:
    """check on a robot without a map: time the burst on the first board's channels 0-11."""
    board = next(iter(robot.boards))  # a robot file may have taken P3 out
    joints = {name: JointMap(name, board, channel, 1) for channel, name in enumerate(JOINT_NAMES)}
    return RobotMap(joints, robot.boards, robot.imu, pots=False)


# --- identify -------------------------------------------------------------------- #
def tool_identify(args: argparse.Namespace, console: Console) -> int:
    """Channel by channel. The one motion that has no joint entry to check: finding it out is
    the point. Each channel asks for its own typed word and moves only +-5 deg around 90, and
    then by trim steps of at most 5 deg that the person types."""
    print("IDENTIFY: one channel at a time. Robot on a box, every foot free. Its first pulse "
          f"jumps the servo to 90 deg at full speed. {POWER_CUT}")
    print("Zero pose: the pose of the simulated robot with all hinges at zero "
          "(`uv run python -m hexapod.replay` on the Mac).")
    rig = open_rig(args, need_file=False, empty_fake=True)
    hw = rig.hardware
    robot = rig.robot
    board = args.board
    if board not in robot.boards:
        print(f"error: unknown board {board}, known: {', '.join(sorted(robot.boards))}", file=sys.stderr)
        return 2
    rows: list[list[object]] = []
    safety = _tool_stop_path(args, hw)
    target = rig.robot_path or args.out / "robot.identified.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with stop_signals():
            hw.init_pwm()
            if board not in hw.present:
                print(f"error: no PCA9685 answers for board {board}", file=sys.stderr)
                return 2
            chip = hw.pwm[board]
            woke = False
            tried, moved = 0, 0
            for channel in args.channels:
                answer = console.ask(f"\n{board} channel {channel}: wiggle it? "
                                     f"(type {CONFIRM_WORD}, skip, or quit): ").strip()
                if answer == "quit":
                    break
                if answer != CONFIRM_WORD:
                    rows.append([board, channel, "skipped", "", "", "", "", ""])
                    continue
                if not woke:
                    chip.wake()
                    woke = True
                _wiggle(chip, channel)
                tried += 1
                name = console.ask(f"Which joint moved? One of {', '.join(JOINT_NAMES)}, or none: ").strip()
                if name not in JOINT_NAMES:
                    chip.clear_channel(channel)
                    rows.append([board, channel, "none", "", "", "", "", ""])
                    continue
                moved += 1
                other = robot.on_channel(board, channel)
                if other is not None and other.name != name:
                    if other.verified:
                        print(f"{board} channel {channel} is {other.name}, VERIFIED. Nothing changes: "
                              f"take that entry out of {target} by hand if the bench says otherwise.")
                        chip.clear_channel(channel)
                        rows.append([board, channel, f"clash with {other.name}", "", "", "", "", ""])
                        continue
                    print(f"{other.name}'s guess on this channel goes: {name} is what moved.")
                robot, row = _identify_joint(robot, name, board, channel, chip, console)
                rows.append(row)
                chip.clear_channel(channel)
                robot.save(target)
                print(f"saved {target}")
            if tried and not moved:
                print(NO_MOTION_HINT)
    finally:
        report = safety.stop("identify")
    path = rig.log_path("identify")
    _save_rows(path, ["board", "channel", "joint", "sign", "trim_deg", "min_deg", "max_deg", "verified"], rows)
    print(f"saved {path}")
    print(f"Still unverified: {robot.unverified() or 'nothing'}")
    print("After this stop, try each joint by hand: limp, holding or jumping? The lab must know.")
    return 0 if report.outputs_off else EXIT_STOP_FAILED


def _wiggle(chip, channel: int, hold_s: float = 0.6) -> None:  # noqa: ANN001
    for angle in (CENTRE_DEG, CENTRE_DEG + IDENTIFY_WIGGLE_DEG, CENTRE_DEG - IDENTIFY_WIGGLE_DEG, CENTRE_DEG):
        chip.set_pulses({channel: angle_to_pulse_us(angle)})
        chip._sleep(hold_s)  # noqa: SLF001


def _identify_joint(robot: RobotMap, name: str, board: str, channel: int, chip, console: Console):  # noqa: ANN001, ANN202
    meaning = "the FOOT go FORWARD" if name.endswith("hip") else "the FOOT go UP"
    print(f"Now the angle goes UP by {IDENTIFY_WIGGLE_DEG:g} deg and stays.")
    chip.set_pulses({channel: angle_to_pulse_us(CENTRE_DEG + IDENTIFY_WIGGLE_DEG)})
    answer = ""
    while answer not in ("y", "n"):
        answer = console.ask(f"Did {meaning}? y / n: ").strip().lower()
    chip.set_pulses({channel: angle_to_pulse_us(CENTRE_DEG)})
    sign = 1 if answer == "y" else -1

    trim = 0.0
    while True:
        chip.set_pulses({channel: angle_to_pulse_us(CENTRE_DEG + trim)})
        typed = console.ask(f"Holding {CENTRE_DEG + trim:g} deg. If the joint is at its zero pose press "
                            f"Enter; else type a change, at most {IDENTIFY_TRIM_STEP_DEG:g} deg at a time: ").strip()
        if not typed:
            break
        try:
            change = float(typed)
        except ValueError:
            print(f"{typed!r} is not a number: nothing moved")
            continue
        if not abs(change) <= IDENTIFY_TRIM_STEP_DEG:  # also a NaN
            print(f"{typed} deg in one go would jump the joint at full servo speed: nothing moved. "
                  f"Go in steps of at most {IDENTIFY_TRIM_STEP_DEG:g} deg.")
            continue
        if abs(trim + change) > 45.0:
            print("over 45 deg of trim: re-seat the horn instead")
            continue
        trim += change
    print("The servo is limp now: move the joint by hand to both ends. Read the angle off "
          "(a protractor; the zero pose is 90 + trim).")
    chip.clear_channel(channel)
    while True:
        low = console.ask("Lowest safe angle in degrees (Enter = not checked): ").strip()
        high = console.ask("Highest safe angle in degrees (Enter = not checked): ").strip()
        checked = bool(low) and bool(high)
        try:
            entry = JointMap(name, board, channel, sign, trim, float(low) if low else 0.0,
                             float(high) if high else 180.0, verified=checked)
        except ValueError as error:  # RobotFileError is one too
            print(f"{error}: again")
            continue
        break
    if not checked:
        print(f"{name}: the limits were not checked, so it stays unverified.")
    return robot.with_joint(entry), [board, channel, name, sign, trim, entry.min_deg, entry.max_deg, checked]


# --- imu ------------------------------------------------------------------------- #
# (motion, instruction, meaning, gyro axis, (gravity axis, its sign) or None, least gyro integral rad)
IMU_CHECKS = (
    ("nose_up", "Over the next few seconds lift the FRONT of the core by about 20 deg, the rear edge staying on "
     "the mat and square to the nose (a sideways share reads as a wrong mount), hold it there.",
     "nose up: gyro x > 0, gravity y < 0", 0, (1, -1.0), 0.1),
    ("right_down", "Level again. Now lower the RIGHT side by about 20 deg (lift the left side, the right edge staying "
     "on the mat and parallel to the nose) and hold it there.",
     "right side down: gyro y > 0, gravity x > 0", 1, (0, 1.0), 0.1),
    ("turn_left", "Level again. Now turn the core to its LEFT about 90 deg, seen from above, flat on the mat.",
     "left turn: gyro z > 0, heading > 0", 2, None, 0.5),
)
# Signs alone pass a mount 70 deg off. How much of a motion may land on the axes that should
# not see it, and how far from z the rest reading may be when the person says level. A clean
# lift then catches a mount from these angles up; a hand lift this far off asks to be redone.
# Both (assumption): chosen on fake chips, the lab prints the numbers.
MAX_OFF_AXIS_DEG = 15.0
REST_MAX_TILT_DEG = 10.0
MIN_GRAVITY_MOVE = 0.1  # sin of about 6 deg
MOUNT_SNAP_MAX_DEG = 35.0  # an estimate further than this from a right angle says the lift was not clean


def off_axis_deg(vector: np.ndarray, axis: int, sign: float = 1.0, axes: tuple[int, ...] = (0, 1, 2)) -> float:
    """The angle between ``vector`` (over ``axes``) and the direction ``sign`` x ``axis``: 0 =
    all of it on that axis, over 90 = the wrong sign."""
    off = math.sqrt(sum(float(vector[other]) ** 2 for other in axes if other != axis))
    return math.degrees(math.atan2(off, sign * float(vector[axis])))


def imu_motion_verdict(
    integral: np.ndarray, gravity_move: np.ndarray, gyro_axis: int, gravity: tuple[int, float] | None, least: float,
) -> tuple[bool, str]:
    """One guided motion: is it on the right axis, with the right sign, in gyro and gravity?
    Only x, y are compared for gravity: its z changes in any tilt."""
    gyro_off = off_axis_deg(integral, gyro_axis)
    ok = bool(integral[gyro_axis] > least and gyro_off <= MAX_OFF_AXIS_DEG)
    text = f"gyro {gyro_off:.1f} deg off its axis"
    if gravity is not None:
        axis, sign = gravity
        gravity_off = off_axis_deg(gravity_move, axis, sign, (0, 1))
        ok = bool(ok and sign * gravity_move[axis] > MIN_GRAVITY_MOVE and gravity_off <= MAX_OFF_AXIS_DEG)
        text += f", gravity {gravity_off:.1f} deg off its axis"
    return ok, f"{text} (limit {MAX_OFF_AXIS_DEG:g})"


def _capture(rig: Rig, converter: ImuConverter, seconds: float, dt: float = 0.02) -> list[ImuReading]:
    readings = []
    for _ in range(max(1, round(seconds / dt))):
        readings.append(converter.convert(rig.hardware.read_imu()))
        if rig.fake is None:
            time.sleep(dt)
    return readings


def tool_imu(args: argparse.Namespace, console: Console) -> int:
    """No servo moves; the person moves the core. Every sign and axis against the simulator's:
    the one gate before a gait that reads the IMU, so a mount that is merely on the right side
    of 90 degrees must fail here."""
    print("IMU: no servo moves. Stand the core on the mat, level, nose forward, hands off.")
    rig = open_rig(args, need_file=False)
    hw = rig.hardware
    safety = _tool_stop_path(args, hw)
    rows: list[list[object]] = []
    ok = True
    try:
        with stop_signals():
            hw.init_pwm()
            if hw.init_imu() is None:
                print(f"error: no IMU: {hw.imu_error}", file=sys.stderr)
                return 2
            print(f"registers: {hw.imu.registers} (WHO_AM_I {hw.imu.who_am_i:#04x})")
            converter = ImuConverter(rig.robot.imu.matrix(), hw.imu.scale)
            console.ask("Press Enter when it is level and nobody touches it: ")
            rest = _capture(rig, converter, args.rest_seconds)
            norm, accel_std, gyro_std = rest_quality(rest)
            one_g = abs(norm - 1.0) < ONE_G_TOLERANCE
            accel_mean = np.mean([r.accel_g for r in rest], axis=0)
            gyro_mean = np.mean([r.gyro_rad_s for r in rest], axis=0)
            print(f"rest: a = {np.round(accel_mean, 4).tolist()} g, |a| = {norm:.4f} g "
                  f"({'OK' if one_g else 'NOT ABOUT 1 g: wrong range?'}); a std {accel_std:.5f} g, "
                  f"gyro mean {np.round(gyro_mean, 5).tolist()} std {gyro_std:.5f} rad/s")
            rest_tilt = math.degrees(math.acos(float(np.clip(accel_mean[2] / max(norm, 1e-9), -1.0, 1.0))))
            up = rest_tilt <= REST_MAX_TILT_DEG
            print(f"body z up at rest: {rest_tilt:.1f} deg from z (limit {REST_MAX_TILT_DEG:g}): "
                  f"{'PASS' if up else 'FAIL: the mount is wrong or the core is not level'}")
            ok &= one_g and up
            rows += [["rest_z_up", rest_tilt, up], ["rest_norm_g", norm, one_g], ["accel_std_g", accel_std, ""], ["gyro_std_rad_s", gyro_std, ""],
                     *([f"rest_a{axis}_g", value, ""] for axis, value in zip("xyz", accel_mean.tolist(), strict=True)),
                     *([f"rest_g{axis}_rad_s", value, ""] for axis, value in zip("xyz", gyro_mean.tolist(), strict=True))]
            rest_chip = np.mean([r.accel_counts for r in rest], axis=0) * hw.imu.scale.g_per_lsb
            lifted_chip = None
            rest_gravity = -accel_mean / max(norm, 1e-9)
            for motion, instruction, meaning, gyro_axis, gravity, least in IMU_CHECKS:
                console.ask(f"\n{instruction} Press Enter, then start moving: ")
                rig.show(motion)
                readings = _capture(rig, converter, args.move_seconds)
                dt = args.move_dt
                integral = (np.sum([r.gyro_rad_s for r in readings], axis=0) - len(readings) * gyro_mean) * dt
                still = -np.mean([r.accel_g for r in readings[-10:]], axis=0)
                passed, detail = imu_motion_verdict(integral, still - rest_gravity, gyro_axis, gravity, least)
                print(f"{meaning}: gyro integral {np.round(integral, 3).tolist()} rad, gravity "
                      f"{np.round(still, 3).tolist()}; {detail}: {'PASS' if passed else 'FAIL'}")
                ok &= passed
                rows.append([motion, json.dumps({"gyro_integral": integral.tolist(), "gravity": still.tolist()}), passed])
                if motion == "nose_up":
                    lifted_chip = np.mean([r.accel_counts for r in readings[-10:]], axis=0) * hw.imu.scale.g_per_lsb
                rig.show(None)
                console.ask("Put it back level and press Enter: ")
    finally:
        report = safety.stop("imu")
    path = rig.log_path("imu")
    _save_rows(path, ["item", "value", "pass"], rows)
    print(f"saved {path}")
    target = rig.robot_path or args.out / "robot.identified.json"
    # With a failed stop the person has something else to do than answer a question.
    if lifted_chip is not None and not ok and report.outputs_off:
        _offer_mount(rig, console, rest_chip, lifted_chip, target)
    if ok and report.outputs_off and console.ask("All signs and axes pass. Mark imu verified in the robot file? y / n: ").strip().lower() == "y":
        rig.robot.with_imu(verified=True).save(target)
        print(f"saved {target}")
    print("ALL SIGNS AND AXES PASS" if ok else "AN IMU CHECK FAILED: fix body_from_chip, or redo a lift that was "
          "not clean, before any gait that reads the IMU")
    return (0 if ok else 1) if report.outputs_off else EXIT_STOP_FAILED


def _offer_mount(rig: Rig, console: Console, rest_chip: np.ndarray, lifted_chip: np.ndarray, target: Path) -> None:
    """A right-angle mount from the poses (assumption: the board sits at multiples of 90
    degrees; if not, write the matrix by hand and let the checks judge it)."""
    try:
        estimate = estimate_mount(rest_chip, lifted_chip)
    except ValueError as error:
        print(f"no mount suggestion: {error}")
        return
    mount, off = snap_mount(estimate)
    if off > MOUNT_SNAP_MAX_DEG:
        print(f"no mount suggestion: the poses are {off:.0f} deg from any right-angle mount. Lift straight "
              "along the nose, or measure the board and write body_from_chip by hand.")
        return
    if np.allclose(mount, rig.robot.imu.matrix(), atol=1e-6):
        print(f"The poses suggest the mount already in the file ({off:.1f} deg off it): redo the lifts more cleanly, "
              "and look at the rest angle.")
        return
    print(f"The poses suggest body_from_chip = {json.dumps(mount.tolist())} (the nearest right-angle mount, "
          f"{off:.1f} deg from the raw estimate; (assumption) the board sits at multiples of 90 deg)")
    if console.ask("Write that to the robot file (still unverified), then run imu again? y / n: ").strip().lower() == "y":
        rig.robot.with_imu(body_from_chip=tuple(map(tuple, mount.tolist())), verified=False).save(target)
        print(f"saved {target}")


# --- scale ----------------------------------------------------------------------- #
def tool_scale(args: argparse.Namespace, console: Console) -> int:
    """How many real degrees one commanded degree makes. Trim fixes the centre, not this: it
    rests on the chip's clock (25 MHz nominal, assumption) and on the servo moving 180 deg over
    500-2500 us (assumption), and the potentiometers cannot show it, because their line is a
    fit to the same commands. Nothing here corrects it; the number goes to the Mac."""
    name, degrees_each_way = args.joint, args.degrees
    print(f"SCALE: {name} to +{degrees_each_way:g} and -{degrees_each_way:g} deg around its zero pose, slowly, with a "
          f"protractor on the joint. Its first pulse jumps it to zero at full speed. {POWER_CUT}")
    rig = open_rig(args)
    rig.robot.require_entries((name,))
    if not rig.robot.joints[name].verified and not args.allow_unverified:
        print(f"error: {name} is unverified: its channel may be a guess. Run identify, or say --allow-unverified knowingly.",
              file=sys.stderr)
        return 2
    robot = rig.robot.subset((name,))
    joint, index = robot.joints[name], JOINT_NAMES.index(name)

    def outputs(deg: float):  # noqa: ANN202
        targets = np.zeros(NUM_JOINTS)
        targets[index] = math.radians(deg)
        return robot.outputs(targets)

    if outputs(degrees_each_way).clipped.any() or outputs(-degrees_each_way).clipped.any():
        print(f"error: +-{degrees_each_way:g} deg is outside {name}'s limits {joint.min_deg:g}-{joint.max_deg:g}: "
              "--degrees less.", file=sys.stderr)
        return 2
    console.confirm(f"{name} will move now, robot on a box and that leg free")
    hw = RobotHardware(robot, rig.hardware.buses, sleep=rig.hardware._sleep)  # noqa: SLF001
    safety = _tool_stop_path(args, hw)
    rows: list[list[object]] = []

    def go_to(chip, start: float, end: float) -> None:  # noqa: ANN001
        steps = max(1, round(abs(end - start) / (SCALE_RAMP_DEG_S * 0.02)))
        for step in range(1, steps + 1):
            chip.set_pulses(outputs(start + (end - start) * step / steps).pulses_us[joint.board])
            chip._sleep(0.02)  # noqa: SLF001

    try:
        with stop_signals():
            hw.init_pwm()
            chip = hw.pwm[joint.board]
            chip.wake()
            go_to(chip, 0.0, 0.0)
            position, read = 0.0, {}
            for commanded in (degrees_each_way, -degrees_each_way):
                go_to(chip, position, commanded)
                position = commanded
                pulse = outputs(commanded).pulses_us[joint.board][joint.channel]
                read[commanded] = _ask_number(console, f"Commanded {commanded:+g} deg ({pulse:.0f} us). Protractor reads, in degrees: ")
                rows.append([commanded, pulse, read[commanded]])
            go_to(chip, position, 0.0)
    finally:
        report = safety.stop("scale")
    scale = abs(read[degrees_each_way] - read[-degrees_each_way]) / (2.0 * degrees_each_way)
    path = rig.log_path("scale")
    _save_rows(path, ["commanded_deg", "pulse_us", "read_deg"], rows)
    print(f"saved {path}")
    good = abs(scale - 1.0) <= SCALE_TOLERANCE
    print(f"{scale:.3f} real degrees per commanded degree (limit +-{SCALE_TOLERANCE:.0%}): "
          f"{'PASS' if good else 'OFF: every joint swing of every gait is off by this much; tell the Mac'}. "
          "A scope on the signal line at 1500 us would say if the chip's clock is the part that is off.")
    return (0 if good else 1) if report.outputs_off else EXIT_STOP_FAILED


# --- sine ------------------------------------------------------------------------ #
def sine_gain_lag(times: np.ndarray, command: np.ndarray, measured: np.ndarray, hz: float) -> tuple[float, float]:
    """(gain, lag ms) of ``measured`` against ``command`` on the last half, the review's
    arithmetic but over whole cycles only. The review's 0.8 Hz predictions took 4.8 cycles,
    which reads a pure gain of 1.0 as about 1.03: compare with that in mind. Compare a robot log
    through ``to_prediction_pairing``, or its lag reads one tick high."""
    cycles = max(1, math.floor((times[-1] - times[0]) / 2 * hz))
    mask = times > max(times[-1] - cycles / hz, times[0] - 1.0)
    w = 2 * np.pi * hz
    basis = np.exp(-1j * w * times[mask])
    c = (command[mask] * basis).sum()
    q = ((measured[mask] - measured[mask].mean()) * basis).sum()
    return float(abs(q) / abs(c)), float(-np.angle(q / c) / w * 1000.0)


def to_prediction_pairing(times: np.ndarray, command: np.ndarray, measured: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The predictions pair a command with the joint angle after that tick's physics. The
    robot's log pairs it with a potentiometer read right after the send, before the servo can
    respond: that angle is the previous tick's. So the command of row k goes with the reading
    of row k + 1. Unshifted, a servo equal to the prediction reads 20 ms late at 50 Hz (138 ms
    as 158 ms at 2 Hz: nearer the geared and weak rows than its own). The gain does not change.
    The few ms from the send to the read itself stay in the number: (assumption) small."""
    return times[:-1], command[:-1], measured[1:]


def step_times(times: np.ndarray, measured: np.ndarray, size: float) -> tuple[float | None, float | None]:
    """(t63, t90) from the first sample of a step at ``times[0]``."""
    out = []
    for fraction in (0.63, 0.90):
        reached = np.nonzero(measured * np.sign(size) >= fraction * abs(size))[0]
        out.append(float(times[reached[0]] - times[0]) if reached.size else None)
    return out[0], out[1]


def sine_windows(segment_s: float) -> list[tuple[str, str, float, float, float]]:
    """(joint, kind, hz, start, end) of the whole sequence."""
    windows = []
    t = 0.0
    for joint in ("L2_hip", "L2_knee"):
        for hz in SINE_HZ:
            windows.append((joint, "sine", hz, t, t + segment_s))
            t += segment_s
    windows.append(("L2_knee", "step", 0.0, t, t + segment_s))
    return windows


def sine_trajectory(segment_s: float) -> tuple[Callable[[float], np.ndarray], float]:
    windows = sine_windows(segment_s)
    indices = {name: JOINT_NAMES.index(name) for name in ("L2_hip", "L2_knee")}

    def function(t: float) -> np.ndarray:
        target = np.zeros(NUM_JOINTS)
        for joint, kind, hz, start, end in windows:
            if start <= t < end:
                if kind == "sine":
                    target[indices[joint]] = SINE_AMPLITUDE * math.sin(2 * math.pi * hz * (t - start))
                elif t - start >= STEP_AT:
                    target[indices[joint]] = KNEE_STEP_RAD
        return target

    return function, windows[-1][4]


def tool_sine(args: argparse.Namespace, console: Console) -> int:
    print("SINE: one leg in the air (core on a box, L2 free), L2_hip then L2_knee at +-0.5 rad, 0.8 and 2 Hz, "
          f"then a 60 deg knee step. No big hip step: in the air it stops on its neighbour. {POWER_CUT}")
    rig = open_rig(args)
    names = ("L2_hip", "L2_knee")
    rig.robot.require_entries(names)
    robot = rig.robot.subset(names)
    guesses = [n for n in names if not robot.joints[n].verified]
    if guesses and not args.allow_unverified:
        print(f"error: unverified: {', '.join(guesses)}. The channel itself may be a guess, so this would drive whatever "
              "is plugged in there through +-28.6 deg and a 60 deg step at full servo speed, and a hip meets its "
              "neighbour at about 38 deg. Run identify, or say --allow-unverified knowingly.", file=sys.stderr)
        return 2
    if guesses:
        print(f"warning: {', '.join(guesses)} unverified: the joint itself and the step's direction may be wrong")
    print(f"Duration {sine_windows(args.segment_seconds)[-1][4]:g} s. No potentiometers? Film at 240 fps.")
    console.confirm("L2 will move now")
    function, duration = sine_trajectory(args.segment_seconds)
    hw = RobotHardware(robot, rig.hardware.buses, rig.hardware._spi_factory, sleep=rig.hardware._sleep)  # noqa: SLF001
    log = TickLog(rig.log_path("sine"))
    loop = ControlLoop(TrajectorySource(function, duration, name="sine"), robot, hw,
                       LoopConfig(cap_seconds=duration + 1.0, stagger_s=0.0), log)
    result = loop.run(ImmediateGo())
    code = _print_result(result)
    try:
        _print_sine_table(robot, result.log_path, args.segment_seconds)
    except Exception as error:  # noqa: BLE001 - after the stop, and the log is safe: it must not change the exit code
        print(f"warning: the table could not be made ({error!r}); the log is {result.log_path}")
    if rig.fake is not None:
        print("(fake chips: any 'measured' number here is a stand-in servo, not a result)")
    print("Fit calibration.json from this and re-run the transfer table before long training.")
    return code


def _read_log(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _print_sine_table(robot: RobotMap, path: Path, segment_s: float) -> None:
    rows = _read_log(path)
    print("\nwindow               predicted (simulator) gain / lag ms per servo model      measured")
    print("(measured lag: each command against the next tick's potentiometer read, the predictions' pairing; "
          "a film needs the same care)")
    for joint, kind, hz, start, end in sine_windows(segment_s):
        picked = [row for row in rows if start <= float(row["t_s"]) < end]
        read = [row for row in picked if row[f"pot_{joint}"] != ""]
        measured = "not reached" if not picked else "no potentiometers" if not read else None
        if measured is None:
            times = np.array([float(row["t_s"]) for row in picked])
            command = np.array([float(row[f"cmd_{joint}"]) for row in picked])
            volts = np.full((len(picked), NUM_JOINTS), np.nan)  # a failed read stays NaN: no angle there
            index = JOINT_NAMES.index(joint)
            volts[:, index] = [float(row[f"pot_{joint}"] or "nan") for row in picked]
            angle = np.array([robot.pot_targets(v)[index] for v in volts])
        if kind == "sine":
            model = PREDICTED_SINE[(joint, hz)]
            text = "  ".join(f"{name} {g:.2f}/{lag:.0f}" for name, (g, lag) in model.items())
            if measured is None:
                measured = _sine_measured(times, command, angle, hz)
            print(f"{joint} {hz:g} Hz".ljust(20), text.ljust(58), measured)
        else:
            text = "  ".join(f"{name} {a:.2f}/{b:.2f}" for name, (a, b) in PREDICTED_KNEE_STEP.items())
            if measured is None:
                after = times >= start + STEP_AT
                t63, t90 = step_times(times[after], angle[after], KNEE_STEP_RAD)
                measured = f"t63 {t63} s, t90 {t90} s"
            print(f"{joint} step t63/t90".ljust(20), text.ljust(58), measured)


def _sine_measured(times: np.ndarray, command: np.ndarray, angle: np.ndarray, hz: float) -> str:
    """A number only from at least one whole cycle: a stop can land anywhere in a window."""
    paired_times, paired_command, paired_angle = to_prediction_pairing(times, command, angle)
    good = np.isfinite(paired_angle)
    if good.sum() < 2 or paired_times[good][-1] - paired_times[good][0] < 1.0 / hz:
        return f"cut short: {good.sum()} readings, under one cycle"
    gain, lag = sine_gain_lag(paired_times[good], paired_command[good], paired_angle[good], hz)
    return f"{gain:.3f} / {lag:.0f} ms"


# --- stand ----------------------------------------------------------------------- #
def stand_trajectory(ramp: float = STAND_RAMP_RAD_S, hold_s: float = 3.0, *, tripod: bool = True):  # noqa: ANN201
    """Piecewise pose list -> function of t. Hips stay at zero. Knee < 0 = foot down."""
    stance = [i for i in range(NUM_JOINTS) if i % 2 == 1]
    pose = np.zeros(NUM_JOINTS)
    poses: list[tuple[str, np.ndarray]] = [("zero", pose.copy())]
    for knee in STAND_KNEES:
        pose = pose.copy()
        pose[stance] = knee
        poses.append((f"six legs, knee {knee:g}", pose.copy()))
    if tripod:
        lifted = pose.copy()
        for leg in TRIPOD_B:
            lifted[JOINT_NAMES.index(f"{leg}_knee")] = SWING_KNEE
        poses.append((f"tripod A down, B lifted, stance knee {STAND_KNEES[-1]:g}", lifted))
        poses.append((f"six legs, knee {STAND_KNEES[-1]:g}", pose.copy()))
    for knee in reversed(STAND_KNEES[:-1]):
        pose = pose.copy()
        pose[stance] = knee
        poses.append((f"six legs, knee {knee:g}", pose.copy()))
    poses.append(("zero", np.zeros(NUM_JOINTS)))

    times = [hold_s]
    for before, after in zip(poses, poses[1:], strict=False):
        times.append(times[-1] + float(np.abs(after[1] - before[1]).max()) / ramp)
        times.append(times[-1] + hold_s)

    def function(t: float) -> np.ndarray:
        if t <= times[0]:
            return poses[0][1]
        for i in range(len(poses) - 1):
            ramp_end, hold_end = times[2 * i + 1], times[2 * i + 2]
            if t < ramp_end:
                share = (t - times[2 * i]) / (ramp_end - times[2 * i])
                return poses[i][1] + share * (poses[i + 1][1] - poses[i][1])
            if t < hold_end:
                return poses[i + 1][1]
        return poses[-1][1]

    return function, times[-1], poses


def tool_stand(args: argparse.Namespace, console: Console) -> int:
    print(f"STAND: all six legs on the floor, zero, then knee -0.45 and -0.9, then tripod B lifted, slowly. {POWER_CUT}")
    print("Read the sag with a ruler; the log has the potentiometers if they exist. Log the rail voltage by hand.")
    rig = open_rig(args)
    rig.robot.require_entries(JOINT_NAMES)
    if rig.robot.unverified() and not args.allow_unverified:
        print(f"error: unverified joints: {', '.join(rig.robot.unverified())}. A wrong knee sign pushes "
              "a leg the wrong way under load. Run identify, or say --allow-unverified knowingly.", file=sys.stderr)
        return 2
    function, duration, poses = stand_trajectory(tripod=not args.no_tripod, hold_s=args.hold_seconds)
    print("Sequence: " + " -> ".join(name for name, _ in poses) + f". {duration:.0f} s.")
    console.confirm("All 12 servos will move now. Ctrl-C drops the robot: keep your hands under the core")
    source = TrajectorySource(function, duration, max_joint_speed=STAND_RAMP_RAD_S * 2, name="stand")
    loop = ControlLoop(source, rig.robot, rig.hardware, LoopConfig(cap_seconds=duration + 1.0),
                       TickLog(rig.log_path("stand")))
    return _print_result(loop.run(ImmediateGo()))


# --- run ------------------------------------------------------------------------- #
def tool_run(args: argparse.Namespace, console: Console) -> int:
    print(f"RUN: the walk. {POWER_CUT}")
    try:
        gait = load_gait(args.gait)
    except GaitFileError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    rig = open_rig(args)
    rig.robot.require_verified()
    source = GaitSource(gait)
    if source.needs_imu and not rig.robot.imu.verified:
        msg = f"refusing to walk: {gait.controller} reads the IMU and its mount is unverified: run `bridge.lab imu`"
        raise UnverifiedRobot(msg)
    for warning in gait.meta.get("warnings", ()):
        print(f"warning: {warning}")
    meta = gait.meta["source"]
    print(f"{args.gait}: {gait.controller}, {meta['run']}, {meta['fitness_kind']} fitness {meta['fitness']:+.3f}, "
          f"steering {gait.steering_gain:g}, servo kp {gait.meta['servo']['kp']:g}, cap {args.cap:g} s")
    max_tilt = None if args.max_tilt_deg <= 0 or not rig.robot.imu.verified else args.max_tilt_deg
    print(f"tilt stop: {'off' if max_tilt is None else f'{max_tilt:g} deg'}")
    # Before the guard: anything that ends the program from here on makes the guard take over,
    # and a typing error must not read as an emergency.
    config = LoopConfig(cap_seconds=args.cap, max_tilt_deg=max_tilt, rest_seconds=args.rest_seconds,
                        max_hold_seconds=args.max_hold_seconds)
    console.confirm("The robot will hold zero (each servo jumps there at full speed) and then wait for go")

    log = TickLog(rig.log_path("run"))
    guard = None
    if not args.no_guard:
        record = rig.log_path("guard-record") if rig.fake is not None else None
        guard = GuardClient(rig.robot_path, fake_record=record)
        try:
            guard.start()
        except (RuntimeError, OSError) as error:
            print(f"error: {error}. Without it a killed program leaves the servos driven; "
                  "--no-guard to accept that.", file=sys.stderr)
            return 2
    loop = ControlLoop(source, rig.robot, rig.hardware, config, log,
                       heartbeat=None if guard is None else guard.heartbeat)
    print(f"Holding zero next. Then type {GO_WORD} and Enter when the robot stands still on the start line.")
    result = loop.run(console.gate())
    if guard is not None:
        guard.finish()
    return _print_result(result)


# --- stop ------------------------------------------------------------------------- #
def _robot_for_stop(args: argparse.Namespace) -> RobotMap:
    """The map if it can be read, else nothing: the library's default addresses (assumption, DIP
    switches). A stop may not depend on the file being whole; the README has people edit it."""
    path = args.robot or (None if args.fake else DEFAULT_ROBOT)
    if path is None:
        return fake_robot_map()
    if not path.exists():
        print(f"no {path}: stopping the default boards, {', '.join(sorted(DEFAULT_BOARDS))}")
        return RobotMap({})
    try:
        return RobotMap.load(path)
    except Exception as error:  # noqa: BLE001 - nothing about the file may stop the stop
        print(f"warning: {path} cannot be used ({error}): stopping the default boards, {', '.join(sorted(DEFAULT_BOARDS))}")
        return RobotMap({})


def tool_stop(args: argparse.Namespace, console: Console) -> int:  # noqa: ARG001
    """The one-command stop, from a second terminal. Asks nothing: it only ever turns things
    off. Needs neither a good robot file nor the IMU's bus, and says which boards answered."""
    robot = _robot_for_stop(args)
    if args.fake:
        buses, closed = FakeRig(FakeScene(), wire_hz=args.fake_wire_hz).buses, {}
    else:
        buses, closed = open_pwm_buses(robot)
    for number, error in closed.items():
        print(f"warning: I2C bus {number} does not open: {error}")
    hardware = RobotHardware(robot, buses)
    report = _tool_stop_path(args, hardware).stop("stop command")
    answered = [name for name, yes in hardware.stop_answered.items() if yes]
    silent = sorted(set(robot.boards) - set(answered))
    if not report.outputs_off:
        return EXIT_STOP_FAILED
    print(f"all PWM outputs off and chips asleep on {', '.join(answered)}, as far as they acknowledged it. "
          "If another program is still running it may wake them: kill it too.")
    if silent:
        print(f"No answer from {', '.join(silent)}: no chip there, or it cannot be reached. If one is there, it was NOT stopped.")
    return 0


# --- command line ------------------------------------------------------------------ #
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="the lab tools, one per step",
                                     epilog="see the module docstring and bridge/README.md")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--robot", type=Path, default=None, help=f"default {DEFAULT_ROBOT} (under --fake: a fake map)")
    common.add_argument("--out", type=Path, default=DEFAULT_OUT)
    common.add_argument("--fake", action="store_true", help="fake chips, on any machine")
    common.add_argument("--ignore-bus-users", action="store_true",
                        help="go on although another program has the robot's buses open")
    common.add_argument("--fake-pots", action="store_true", help="fake potentiometers on a stand-in servo")
    common.add_argument("--fake-wire-hz", type=float, default=None, help="spend the wire time of this I2C clock")
    common.add_argument("--fake-flip", nargs="*", default=[], choices=[f"{k}_{a}" for k in ("gyro", "accel") for a in "xyz"],
                        help="a wrong sign on the fake chip's axis, to see `imu` fail")
    tools = parser.add_subparsers(dest="tool", required=True)
    check = tools.add_parser("check", parents=[common], help="no motion")
    check.add_argument("--seconds", type=float, default=30.0)
    identify = tools.add_parser("identify", parents=[common], help="channel map, signs, trims, limits")
    identify.add_argument("--board", default="P3")
    identify.add_argument("--channels", type=int, nargs="+", default=list(range(CHANNELS)), choices=range(CHANNELS),
                          metavar="CHANNEL", help=f"0-{CHANNELS - 1}")
    imu = tools.add_parser("imu", parents=[common], help="no servo moves")
    imu.add_argument("--rest-seconds", type=float, default=5.0)
    imu.add_argument("--move-seconds", type=float, default=4.0)
    imu.add_argument("--move-dt", type=float, default=0.02)
    scale = tools.add_parser("scale", parents=[common], help="one joint, by protractor")
    scale.add_argument("--joint", choices=JOINT_NAMES, default="L2_knee")
    scale.add_argument("--degrees", type=float, default=SCALE_TEST_DEG)
    scale.add_argument("--allow-unverified", action="store_true")
    sine = tools.add_parser("sine", parents=[common], help="one leg")
    sine.add_argument("--segment-seconds", type=float, default=12.0)
    sine.add_argument("--allow-unverified", action="store_true")
    stand = tools.add_parser("stand", parents=[common], help="six legs, then a tripod")
    stand.add_argument("--hold-seconds", type=float, default=3.0)
    stand.add_argument("--no-tripod", action="store_true")
    stand.add_argument("--allow-unverified", action="store_true")
    run = tools.add_parser("run", parents=[common], help="the walk")
    run.add_argument("gait", type=Path)
    run.add_argument("--cap", type=float, default=30.0, help="seconds, then the stop path")
    run.add_argument("--max-tilt-deg", type=float, default=DEFAULT_MAX_TILT_DEG, help="0 = off")
    run.add_argument("--rest-seconds", type=float, default=1.0)
    run.add_argument("--max-hold-seconds", type=float, default=LoopConfig.max_hold_seconds,
                     help="stop if nobody gives go within this time")
    run.add_argument("--no-guard", action="store_true", help="no second process to take over if this one dies")
    tools.add_parser("stop", parents=[common], help="all PWM off, chips asleep")
    return parser


TOOLS = {"check": tool_check, "identify": tool_identify, "imu": tool_imu, "scale": tool_scale, "sine": tool_sine,
         "stand": tool_stand, "run": tool_run, "stop": tool_stop}


def main(argv: list[str] | None = None, console: Console | None = None) -> int:
    args = _parser().parse_args(argv)
    console = console or Console()
    try:
        code = TOOLS[args.tool](args, console)
    except (Refused, UnverifiedRobot, RobotFileError, HardwareError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        code = 2
    except (KeyboardInterrupt, EOFError, StopRequested, LoopFault) as stop:
        print(f"stopped: {stop!r}")  # the tool's finally has run the stop path
        code = 1
    except Exception:  # noqa: BLE001 - a bug: its traceback, and the verdict on the stop below still counts
        traceback.print_exc()
        code = 1
    stop_failed = any(path.report is not None and not path.report.outputs_off for path in vars(args).get("stop_paths", ()))
    if stop_failed or (args.tool == "stop" and code != 0):  # also a stop that broke before it could write
        print("OUTPUTS MAY STILL BE ACTIVE: CUT THE POWER.", flush=True)
        return EXIT_STOP_FAILED
    return code


if __name__ == "__main__":
    sys.exit(main())
