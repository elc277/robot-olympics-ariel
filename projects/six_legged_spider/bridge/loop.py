"""The control loop: one piece of code on the robot, under ``--fake`` and in the dry run.

    read IMU -> filter -> gait -> clip -> slew -> map -> one I2C burst -> log

``ControlLoop.tick`` is that line, the same whoever calls it. ``run`` is the real-time
caller: hold zero, wait for go, tick on ``time.monotonic`` at the gait's control_dt
without drift, cap the run, and always end in the one stop path. The simulator-backed
modes in ``bridge.dryrun`` call ``tick`` from ``HexapodSim.rollout``'s clock instead.

A late tick is not caught up: the gait clock stays on the wall clock and the missed ticks
are skipped and logged (review: plain Python at 25-50 Hz is enough, and jitter of +-2 ms
costs nothing beyond noise in simulation; the Pi's real numbers are `lab check`'s job).

Runs on the Pi: standard library and numpy only.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, TextIO

import numpy as np

from bridge.gait import JOINT_NAMES, NUM_JOINTS, CommandShaper, Gait, Sensors
from bridge.hardware import HardwareError, RobotHardware
from bridge.imu import ImuConverter, ImuFilter, ImuReading, is_at_rest, is_frozen, rest_quality
from bridge.mapping import RobotMap
from bridge.safety import LoopFault, SafetyStop, StopReport, StopRequested, safe_print, stop_signals

ZERO_TARGET = np.zeros(NUM_JOINTS)
DEFAULT_CAP_S = 30.0


@dataclass(frozen=True)
class LoopConfig:
    cap_seconds: float = DEFAULT_CAP_S
    max_consecutive_overruns: int = 25  # 0.5 s at 50 Hz, then something is wrong (assumption)
    imu_failure_limit: int = 10  # consecutive failed reads a sensor-driven gait survives
    max_tilt_deg: float | None = None  # stop beyond this fused tilt; None = no such stop
    battery_every: int = 50  # ticks between battery reads: 1 Hz at 50 Hz
    pots_every: int = 1
    rest_seconds: float = 1.0  # rest average taken right before go
    stagger_s: float = 0.1  # start the servos one at a time
    # Limits on an IMU that half works; all (assumption), the lab's failure rate is unknown.
    imu_failure_share: float = 0.2  # of the last imu_share_window ticks: alternating failures never hit the limit above
    imu_share_window: int = 50
    imu_stale_limit: int = 3  # the same 12 bytes this many more times = stale: no live chip at 1.66 kHz does that
    imu_registers_every: int = 25  # ticks between read-backs of the range registers
    # Nobody typing go must not leave 12 servos under load for ever; the review has knees at
    # stall in tripod stance. Time enough to place the robot, by hand (assumption).
    max_hold_seconds: float = 120.0
    go_wait_say_every_s: float = 5.0  # go was given and bad reads hold it up: say so, this often

    def __post_init__(self) -> None:
        if not self.cap_seconds > 0:
            msg = f"cap_seconds must be positive, got {self.cap_seconds!r}"
            raise ValueError(msg)
        if not self.max_hold_seconds > 0:
            msg = f"max_hold_seconds must be positive, got {self.max_hold_seconds!r}"
            raise ValueError(msg)


class Clock:
    """Wall time. Tests and the simulator-backed modes bring their own."""

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()

    @staticmethod
    def sleep(seconds: float) -> None:
        time.sleep(seconds)


class Source(Protocol):
    """What produces the servo targets."""

    control_dt: float
    needs_imu: bool
    name: str

    def reset(self) -> None: ...

    def target(self, t: float, sensors: Sensors) -> np.ndarray: ...

    def done(self, t: float) -> bool: ...


class GaitSource:
    """A gait file behind ``CommandShaper``: the same soft start, steering, clip and slew,
    in the same order, as ``HexapodSim._rollout``."""

    def __init__(self, gait: Gait) -> None:
        if (gait.meta.get("variant") or {}).get("contacts"):
            msg = f"{gait.controller} reads foot switches, and this robot has none yet"
            raise ValueError(msg)
        self.gait = gait
        self.shaper = CommandShaper(gait)
        self.control_dt = gait.control_dt
        self.needs_imu = gait.offset is None or bool(gait.steering_gain)
        self.name = gait.controller

    def reset(self) -> None:
        self.gait.reset()
        self.shaper.reset()

    def target(self, t: float, sensors: Sensors) -> np.ndarray:
        return self.shaper.shape(t, self.gait.step(t, sensors), sensors.heading)

    def done(self, t: float) -> bool:  # noqa: ARG002
        return False


class TrajectorySource:
    """A commanded joint trajectory for the lab tools, through the same clip and slew."""

    def __init__(
        self, function: Callable[[float], np.ndarray], duration: float, *,
        control_dt: float = 0.02, max_joint_speed: float | None = 5.82, name: str = "trajectory",
    ) -> None:
        self.function, self.duration, self.control_dt, self.name = function, duration, control_dt, name
        self.needs_imu = False
        self.shaper = CommandShaper(SimpleNamespace(
            offset=None, max_joint_speed=max_joint_speed, control_dt=control_dt,
            steering_gain=0.0, soft_start=0.0))

    def reset(self) -> None:
        self.shaper.reset()

    def target(self, t: float, sensors: Sensors) -> np.ndarray:  # noqa: ARG002
        return self.shaper.shape(t, self.function(t))

    def done(self, t: float) -> bool:
        return t >= self.duration


class GoGate(Protocol):
    def poll(self) -> bool: ...


class ImmediateGo:
    def poll(self) -> bool:
        return True


class StdinGo:
    """Go when the person types the word, without blocking the rest average. On a terminal,
    anything typed before the robot was holding its pose is thrown away at the first poll: a
    stray or pasted go must not start a walk nobody has looked at."""

    def __init__(self, word: str = "GO", stream: TextIO | None = None) -> None:
        self.word = word
        self.stream = stream or sys.stdin
        self._polled = False

    def _forget_typed_ahead(self) -> None:
        try:
            if self.stream.isatty():
                import termios  # noqa: PLC0415 - not on every platform

                termios.tcflush(self.stream.fileno(), termios.TCIFLUSH)
        except (ImportError, OSError, ValueError, AttributeError):
            pass
        safe_print(f"Holding the pose now. Look at the robot, then type {self.word} and Enter (Ctrl-C stops).")

    def poll(self) -> bool:
        import select  # noqa: PLC0415 - not on every platform's pipes

        if not self._polled:
            self._polled = True
            self._forget_typed_ahead()
        ready, _, _ = select.select([self.stream], [], [], 0)
        if not ready:
            return False
        line = self.stream.readline()
        if not line:
            msg = "stdin closed while waiting for go"
            raise EOFError(msg)
        if line.strip() == self.word:
            return True
        safe_print(f"type exactly {self.word} and Enter (Ctrl-C stops)")
        return False


LOG_IMU_RAW = ("raw_gx", "raw_gy", "raw_gz", "raw_ax", "raw_ay", "raw_az")
LOG_IMU = ("ax_g", "ay_g", "az_g", "gx_rad_s", "gy_rad_s", "gz_rad_s", "grav_x", "grav_y", "heading_rad")


def log_columns() -> list[str]:
    return ["t_s", "tick", "actual_s", "late_ms", "loop_ms", "skipped",
            *(f"cmd_{n}" for n in JOINT_NAMES), *(f"angle_{n}" for n in JOINT_NAMES),
            *(f"clip_{n}" for n in JOINT_NAMES), "imu_ok", *LOG_IMU_RAW, *LOG_IMU,
            *(f"pot_{n}" for n in JOINT_NAMES), "battery_v"]


class TickLog:
    """One CSV row per tick. Written during the run (a kill loses at most a second, and the
    file system's write-back on a power cut); a row costs well under a tick on this Mac,
    and the row after an SD stall shows it as lateness."""

    FLUSH_EVERY = 50

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(log_columns())
        self._rows = 0

    def row(self, values: Iterable[object]) -> None:
        self._writer.writerow(values)
        self._rows += 1
        if self._rows % self.FLUSH_EVERY == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


@dataclass
class RunResult:
    """How a run ended. ``report.outputs_off`` False means: cut the power."""

    reason: str
    detail: str = ""
    ticks: int = 0
    overruns: int = 0
    skipped: int = 0
    clipped_ticks: int = 0
    periods_ms: list[float] = field(default_factory=list)
    loop_ms: list[float] = field(default_factory=list)
    imu_failures: int = 0
    imu_register_glitches: int = 0  # read-backs wrong once and right when read again
    report: StopReport | None = None
    log_path: Path | None = None
    tracebacks: str = ""

    def timing_summary(self) -> dict[str, float]:
        def stats(values: list[float], name: str) -> dict[str, float]:
            if not values:
                return {}
            array = np.array(values)
            return {f"{name}_p50": float(np.percentile(array, 50)),
                    f"{name}_p99": float(np.percentile(array, 99)), f"{name}_max": float(array.max())}

        return {**stats(self.periods_ms, "period_ms"), **stats(self.loop_ms, "loop_ms")}


class ControlLoop:
    """One gait or trajectory on one robot. See the module docstring."""

    def __init__(
        self, source: Source, robot: RobotMap, hardware: RobotHardware,
        config: LoopConfig | None = None, log: TickLog | None = None,
        clock: Clock | None = None, imu_filter: ImuFilter | None = None,
        heartbeat: Callable[[], None] | None = None,
    ) -> None:
        self.source, self.robot, self.hardware = source, robot, hardware
        self.config = config or LoopConfig()
        self.log, self.clock = log, clock or Clock()
        self.filter = imu_filter or ImuFilter()
        self.safety = SafetyStop(hardware.stop_outputs)
        self.heartbeat = heartbeat
        self.converter: ImuConverter | None = None
        self.result = RunResult("not_run", log_path=log.path if log else None)
        self._imu_failures_in_a_row = 0
        self._imu_recent: deque[bool] = deque(maxlen=self.config.imu_share_window)
        self._imu_complaint = "the read failed"
        self._imu_warned = False
        self._last_burst: bytes | None = None
        self._same_bursts = 0
        # A gait that reads it, or a tilt stop that was promised: a dead IMU must end the run.
        self._imu_required = source.needs_imu or self.config.max_tilt_deg is not None
        self._last_began: float | None = None
        self._battery: float | None = None
        self._last_k = -1

    # --- start ------------------------------------------------------------------ #
    def prepare(self) -> None:
        """Chips up, nothing moving yet.

        Raises
        ------
        HardwareError
            No board where the map says, or no IMU for a gait that reads it.
        """
        self.hardware.init_pwm()
        scale = self.hardware.init_imu()
        if scale is None:
            if self._imu_required:
                who = "this gait reads the IMU" if self.source.needs_imu else "the tilt stop reads the IMU (--max-tilt-deg 0 turns it off)"
                msg = f"{who}, and it did not start: {self.hardware.imu_error}"
                raise HardwareError(msg)
            safe_print(f"warning: no IMU ({self.hardware.imu_error}): its log columns stay empty")
        else:
            self.converter = ImuConverter(self.robot.imu.matrix(), scale)
        self.hardware.init_optional()
        self.source.reset()
        self.filter.reset()

    def hold_zero(self, stagger_s: float | None = None) -> None:
        """Wake the chips and hold every mapped joint at zero. On a robot that is not there
        already, each servo jumps at full speed: the person has been told so."""
        self.hardware.hold(self.robot.outputs(ZERO_TARGET).pulses_us,
                           self.config.stagger_s if stagger_s is None else stagger_s, self.heartbeat)

    def _read_imu(self) -> tuple[ImuReading | None, bool]:
        if self.converter is None:
            return None, False
        try:
            burst = self.hardware.read_imu()
        except OSError:
            self._imu_complaint = "the read failed"
            return None, False
        if not any(burst):
            self._imu_complaint = "it reads all zero (powered down?)"
            return None, False
        self._same_bursts = self._same_bursts + 1 if burst == self._last_burst else 0
        self._last_burst = burst
        if self._same_bursts >= self.config.imu_stale_limit:
            self._imu_complaint = f"the same 12 bytes {self._same_bursts + 1} times (stale)"
            return None, False
        return self.converter.convert(burst), True

    def _imu_problem(self, reason: str, detail: str) -> None:
        """An IMU fault: the end of the run if anything depends on it, else one warning."""
        if self._imu_required:
            raise LoopFault(reason, detail)
        if not self._imu_warned:
            self._imu_warned = True
            safe_print(f"warning: IMU: {detail}: its log columns mean nothing from here on")

    def _check_imu_registers(self) -> None:
        """I2C has no CRC, and the driver retries a write because one glitch must not end a run.
        A chip that really lost its registers still reads wrong a moment later; one wrong byte
        does not. How noisy the real bus is is (assumption): the summary counts the glitches."""
        if self.hardware.imu_registers_intact() is not False:
            return
        if self.hardware.imu_registers_intact() is False:
            self._imu_problem("imu_reset", "its range registers changed: the chip was reset")
        else:
            self.result.imu_register_glitches += 1

    def wait_for_go(self, go: GoGate) -> list[ImuReading]:
        """Sample the IMU while the robot holds zero, until go, and return the last
        ``rest_seconds`` of samples. A robot that is moving does not start a gait that
        reads the IMU: the go is refused and must be given again."""
        dt = self.source.control_dt
        needed = max(1, round(self.config.rest_seconds / dt))
        rest: deque[ImuReading] = deque(maxlen=needed)
        given = refused = False
        failures = bad_since_go = 0
        last_said: float | None = None
        started = self.clock.monotonic()
        while True:
            began = self.clock.monotonic()
            if began - started > self.config.max_hold_seconds:
                raise LoopFault("hold_limit", self._hold_limit_detail(given=given, refused=refused, bad_since_go=bad_since_go))
            reading, ok = self._read_imu()
            if ok:
                rest.append(reading)
                failures = 0
            elif self.converter is not None:
                rest.clear()  # a rest window is one unbroken stretch of good samples
                failures += 1
                if failures >= self.config.imu_failure_limit:
                    self._imu_problem("imu_failed", f"{failures} bad reads in a row while holding: {self._imu_complaint}")
                if given and self._imu_required:
                    bad_since_go += 1
                    if last_said is None or began - last_said >= self.config.go_wait_say_every_s:
                        last_said = began
                        safe_print(f"go was given, but the start waits for {self.config.rest_seconds:g} s of unbroken good "
                                   f"IMU reads, and a read went bad ({self._imu_complaint}; {bad_since_go} since go). It "
                                   f"stops by itself {self.config.max_hold_seconds:g} s after the hold began.")
            if self.heartbeat is not None:
                self.heartbeat()
            given = given or go.poll()
            if given and (self.converter is None or len(rest) == needed or (failures and not self._imu_required)):
                if not self.source.needs_imu or is_at_rest(list(rest)):
                    self._check_imu_registers()
                    return list(rest)
                norm, accel_std, gyro_std = rest_quality(list(rest))
                frozen = " The readings do not change at all: the chip has stopped." if is_frozen(list(rest)) else ""
                safe_print(f"not at rest: |a| = {norm:.3f} g, a std {accel_std:.4f} g, gyro std "
                           f"{gyro_std:.4f} rad/s.{frozen} Let go of the robot and give go again.")
                given, refused = False, True
                bad_since_go = 0
            self.clock.sleep(max(0.0, dt - (self.clock.monotonic() - began)))

    def _hold_limit_detail(self, *, given: bool, refused: bool, bad_since_go: int) -> str:
        """The person reads this: what they did must not be reported as not done."""
        limit = self.config.max_hold_seconds
        if given:
            return (f"go was given, but the IMU never held {self.config.rest_seconds:g} s of unbroken good reads "
                    f"in {limit:g} s ({bad_since_go} bad reads since go, last: {self._imu_complaint})")
        if refused:
            return f"no go was accepted in {limit:g} s: the last one was refused, the robot was not at rest"
        return f"nobody gave go in {limit:g} s"

    def calibrate(self, rest: list[ImuReading]) -> None:
        if not rest:
            return
        try:
            self.filter.calibrate(rest)
        except ValueError as error:
            if self._imu_required:
                raise HardwareError(str(error)) from error
            safe_print(f"warning: {error}; the logged tilt means nothing in this run")

    def begin(self) -> None:
        """Clock zero: the next tick is the first of the gait."""
        self._last_began = None
        self._last_k = -1
        self._imu_failures_in_a_row = 0
        self._imu_recent.clear()

    def start(self, go: GoGate) -> None:
        """Everything before the first tick, whoever ticks: chips up, hold zero, wait for go,
        calibrate on the rest samples, clock zero. ``run`` and the dry run's plant both go
        through here, so the dry run tests the robot's own start."""
        self.prepare()
        self.hold_zero()
        self.calibrate(self.wait_for_go(go))
        self.begin()

    # --- one tick ---------------------------------------------------------------- #
    def tick(self, k: int, t: float, deadline: float | None = None, start: float = 0.0) -> np.ndarray:
        """Read, compute, send, log. Returns the targets sent (rad, normalised).

        Raises
        ------
        LoopFault
            IMU gone, stale or reset when a gait or the tilt stop needs it, too large a share of
            failed reads, large tilt, low battery.
        OSError
            A servo write failed twice in a row.
        """
        clock, config, result = self.clock, self.config, self.result
        began = clock.monotonic()
        reading, imu_ok = self._read_imu()
        if imu_ok:
            self._imu_failures_in_a_row = 0
        elif self.converter is not None:
            self._imu_failures_in_a_row += 1
            result.imu_failures += 1
        if self.converter is not None:
            self._imu_recent.append(not imu_ok)
            if self._imu_failures_in_a_row >= config.imu_failure_limit:
                self._imu_problem("imu_failed", f"{self._imu_failures_in_a_row} failed reads in a row: {self._imu_complaint}")
            if sum(self._imu_recent) > config.imu_failure_share * config.imu_share_window:
                self._imu_problem("imu_failed", f"{sum(self._imu_recent)} of the last "
                                                f"{len(self._imu_recent)} reads failed: {self._imu_complaint}")
        dt = 0.0 if self._last_began is None else began - self._last_began
        if self._last_began is not None:
            result.periods_ms.append(dt * 1000.0)
        self._last_began = began
        sensors = self.filter.update(reading, dt)

        target = self.source.target(t, sensors)
        out = self.robot.outputs(target)
        self.hardware.send(out.pulses_us)
        sent = clock.monotonic()
        if self.heartbeat is not None:
            self.heartbeat()

        # Everything after the send is optional for the servos.
        if self.converter is not None and k % config.imu_registers_every == 0:
            self._check_imu_registers()
        volts = self.hardware.read_pots() if k % config.pots_every == 0 else None
        if k % config.battery_every == 0:
            self._battery = self.hardware.read_battery()
            minimum = self.robot.battery_min_volts
            if minimum is not None and self._battery is not None and self._battery < minimum:
                raise LoopFault("battery_low", f"{self._battery:.2f} V < {minimum:.2f} V")
        if config.max_tilt_deg is not None and self.filter.tilt_deg() > config.max_tilt_deg:
            raise LoopFault("large_tilt", f"{self.filter.tilt_deg():.1f} deg")

        loop_ms = (sent - began) * 1000.0
        result.loop_ms.append(loop_ms)
        result.ticks += 1
        skipped = max(0, k - self._last_k - 1)
        result.skipped += skipped
        self._last_k = k
        result.clipped_ticks += bool(out.clipped.any())
        if self.log is not None:
            self.log.row(self._row(k, t, began - start, deadline, loop_ms, skipped, target, out,
                                   imu_ok, reading, sensors, volts))
        return target

    def _row(self, k, t, actual, deadline, loop_ms, skipped, target, out, imu_ok, reading, sensors, volts):  # noqa: ANN001, ANN202, PLR0913
        late = "" if deadline is None else f"{(actual - deadline) * 1000.0:.3f}"
        if reading is None:
            raw = [""] * len(LOG_IMU_RAW)
            converted = [""] * 6
        else:
            raw = [*map(int, reading.gyro_counts), *map(int, reading.accel_counts)]
            converted = [*reading.accel_g.tolist(), *reading.gyro_rad_s.tolist()]
        pots = [""] * NUM_JOINTS if volts is None else [("" if math.isnan(v) else f"{v:.4f}") for v in volts]
        return [f"{t:.4f}", k, f"{actual:.5f}", late, f"{loop_ms:.3f}", skipped,
                *target.tolist(), *out.angles_deg.tolist(), *out.clipped.astype(int).tolist(),
                int(imu_ok), *raw, *converted,
                float(sensors.gravity_xy[0]), float(sensors.gravity_xy[1]), sensors.heading,
                *pots, "" if self._battery is None else f"{self._battery:.3f}"]

    # --- the real-time caller -------------------------------------------------------- #
    def _ticks(self, start: float) -> str:
        """Tick until something ends the run; returns why, or raises."""
        dt, config = self.source.control_dt, self.config
        k = 0
        consecutive = 0
        while True:
            deadline = k * dt
            remaining = start + deadline - self.clock.monotonic()
            if remaining > 0:
                self.clock.sleep(remaining)
            t = deadline
            if t >= config.cap_seconds:
                return "run_cap"
            if self.source.done(t):
                return "complete"
            self.tick(k, t, deadline, start)
            k += 1
            now = self.clock.monotonic() - start
            if now > k * dt:
                self.result.overruns += 1
                consecutive += 1
                k = int(now / dt) + 1  # skip the missed ticks: no drift
                if consecutive >= config.max_consecutive_overruns:
                    msg = f"{consecutive} late ticks in a row"
                    raise LoopFault("overrun_limit", msg)
            else:
                consecutive = 0

    def run(self, go: GoGate) -> RunResult:
        """Start to stop. Every way out goes through the one stop path; the only exceptions
        that leave are none: read ``result.reason``."""
        result = self.result
        result.reason = "exception"
        collecting = gc.isenabled()
        try:
            with stop_signals():
                try:
                    self.start(go)
                    if collecting:
                        gc.collect()
                        gc.disable()  # no collector pause in the middle of a stride
                    result.reason = self._ticks(self.clock.monotonic())
                except StopRequested as request:
                    result.reason = request.reason
                except LoopFault as fault:
                    result.reason, result.detail = fault.reason, fault.detail
                except Exception as error:  # noqa: BLE001 - any exception stops the robot
                    result.reason, result.detail = "exception", repr(error)
                    result.tracebacks = traceback.format_exc()
                finally:
                    # Inside stop_signals: a signal here cannot end the process mid-stop.
                    self._stop(result)
        except StopRequested as request:  # a stop signal between the handlers above
            result.reason = request.reason
            self._stop(result)
        finally:
            if collecting:
                gc.enable()
        return result

    def _stop(self, result: RunResult) -> None:
        while True:
            try:
                result.report = self.safety.stop(result.reason, result.detail)
                break
            except StopRequested:
                continue
        if self.log is not None:
            try:
                self.log.close()
                self._write_summary(result)
            except (OSError, ValueError) as error:
                safe_print(f"warning: the log could not be closed: {error!r}")

    def _write_summary(self, result: RunResult) -> None:
        path = self.log.path.with_suffix(".summary.json")
        path.write_text(json.dumps({
            "reason": result.reason, "detail": result.detail, "ticks": result.ticks,
            "overruns": result.overruns, "skipped": result.skipped, "clipped_ticks": result.clipped_ticks,
            "imu_failures": result.imu_failures, "imu_register_glitches": result.imu_register_glitches,
            "optional_failures": self.hardware.optional_failures,
            "outputs_off": result.report.outputs_off if result.report else None,
            "stop_failures": result.report.failures if result.report else None,
            "timing": result.timing_summary(), "source": self.source.name,
            "robot": self.robot.to_dict(), "traceback": result.tracebacks,
        }, indent=2) + "\n")
