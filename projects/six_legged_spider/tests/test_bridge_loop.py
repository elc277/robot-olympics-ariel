"""The loop and its one stop path, on fake chips and a fake clock. Not on a robot."""

from __future__ import annotations

import csv
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from bridge import safety
from bridge.fake_hw import FakeRig, FakeScene, fake_robot_map
from bridge.gait import JOINT_LIMIT, JOINT_NAMES, NUM_JOINTS, load_gait
from bridge.hardware import HardwareError, RobotHardware
from bridge.imu import OUTX_L_G
from bridge.loop import (
    ControlLoop,
    GaitSource,
    ImmediateGo,
    LoopConfig,
    StdinGo,
    TickLog,
    TrajectorySource,
    log_columns,
)
from bridge.mapping import ImuConfig, JointMap, RobotMap, angle_to_pulse_us
from bridge.safety import GuardClient, SafetyStop, guard_loop

ROOT = Path(__file__).resolve().parents[1]
CPG = ROOT / "gaits" / "race-cpg-24.json"  # steering: reads the IMU
NETWORK = ROOT / "gaits" / "race-ds-legs.json"
DT = 0.02


class FakeClock:
    """Time passes only when somebody sleeps or a tick costs something."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []
        self.cost = 0.0  # per send
        self.on_tick = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class Rigged:
    def __init__(self, source=None, config: LoopConfig | None = None, robot=None, log=None, scene=None, clock=None) -> None:  # noqa: ANN001
        self.rig = FakeRig(scene or FakeScene())
        self.robot = robot or fake_robot_map()
        self.hw = RobotHardware(self.robot, self.rig.buses, sleep=lambda _s: None)
        self.clock = clock or FakeClock()
        self.times: list[float] = []
        self.source = source or TrajectorySource(lambda t: np.full(NUM_JOINTS, 0.01 * t), 1e9)
        self.loop = ControlLoop(self.source, self.robot, self.hw,
                                config or LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1), log, self.clock)
        real_send = self.hw.send

        def send(pulses) -> None:  # noqa: ANN001
            self.times.append(self.clock.now)
            real_send(pulses)
            self.clock.now += self.clock.cost
            if self.clock.on_tick is not None:
                self.clock.on_tick(len(self.times))

        self.hw.send = send

    def assert_stopped(self) -> None:
        device = self.rig.pwm["P3"]
        assert device.asleep
        assert not device.any_pulses()
        assert [device.pin_constant(c) for c in range(16)] == ["low"] * 16


def mid_run(k: int, action) -> callable:  # noqa: ANN001
    def on_tick(n: int) -> None:
        if n == k:
            action()

    return on_tick


# --- scheduling ------------------------------------------------------------------ #

def test_ticks_stay_on_the_grid_without_drift() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=2.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.cost = 0.0013  # work of a varying kind must not push the schedule
    r.clock.on_tick = lambda n: setattr(r.clock, "cost", 0.0013 + 0.004 * (n % 3))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert result.ticks == 100
    start = r.times[0]
    np.testing.assert_allclose(np.array(r.times) - start, np.arange(100) * DT, atol=1e-9)
    assert result.overruns == 0
    r.assert_stopped()


def test_a_late_tick_is_skipped_not_caught_up_and_the_clock_stays_true() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.on_tick = mid_run(10, lambda: setattr(r.clock, "now", r.clock.now + 0.055))
    result = r.loop.run(ImmediateGo())
    start = r.times[0]
    assert result.overruns == 1
    assert result.skipped == 2
    times = np.array(r.times) - start
    np.testing.assert_allclose(times[:10], np.arange(10) * DT, atol=1e-9)
    # after 10 ticks at 0.18 + 0.055 = 0.235 s: the next grid point, 0.24 s, tick 12
    np.testing.assert_allclose(times[10:], (np.arange(len(times) - 10) + 12) * DT, atol=1e-9)
    r.assert_stopped()


def test_the_overrun_limit_goes_to_the_stop_path() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=30.0, stagger_s=0.0, rest_seconds=0.1, max_consecutive_overruns=5))
    r.clock.cost = 0.03
    result = r.loop.run(ImmediateGo())
    assert result.reason == "overrun_limit"
    assert result.overruns == 5
    assert result.report.outputs_off
    r.assert_stopped()


def test_a_few_overruns_do_not_stop_it() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1, max_consecutive_overruns=5))
    r.clock.on_tick = lambda n: setattr(r.clock, "cost", 0.03 if n % 4 == 0 else 0.0)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert result.overruns > 3


def test_run_cap_defaults_to_30_seconds() -> None:
    assert LoopConfig().cap_seconds == 30.0
    r = Rigged(config=LoopConfig(stagger_s=0.0, rest_seconds=0.1))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert result.ticks == 1500
    r.assert_stopped()


def test_a_trajectory_ends_by_itself() -> None:
    source = TrajectorySource(lambda t: np.zeros(NUM_JOINTS), 0.1)
    r = Rigged(source)
    assert r.loop.run(ImmediateGo()).reason == "complete"
    r.assert_stopped()


# --- the start ---------------------------------------------------------------------- #

def test_holds_zero_and_waits_for_go_before_the_gait_clock_starts() -> None:
    gait = load_gait(CPG)
    robot = fake_robot_map()
    seen = []

    class Gate:
        def __init__(self, r) -> None:  # noqa: ANN001
            self.calls, self.r = 0, r

        def poll(self) -> bool:
            self.calls += 1
            device = self.r.rig.pwm["P3"]
            seen.append([device.pulse_us(c) for c in range(12)])
            assert not self.r.times, "no tick before go"
            return self.calls > 10

    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1), robot)
    result = r.loop.run(Gate(r))
    assert result.reason == "run_cap"
    assert result.ticks == 5
    for pulses in seen:
        assert all(abs(p - 1500.0) < 10.0 for p in pulses), "every hinge at zero"


def test_the_first_ticks_match_the_shaper_from_zero() -> None:
    """Slew from the held zero pose, as _rollout: a first command cannot jump."""
    gait = load_gait(CPG)
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.04, stagger_s=0.0, rest_seconds=0.1))
    r.loop.run(ImmediateGo())
    assert r.loop.source.shaper._target is not None  # noqa: SLF001
    delta = gait.max_joint_speed * DT
    assert np.abs(r.loop.source.shaper._target).max() <= 2 * delta + 1e-12  # noqa: SLF001


def test_servos_start_one_at_a_time_when_staggered() -> None:
    rig = FakeRig()
    robot = fake_robot_map()
    pauses = []
    hw = RobotHardware(robot, rig.buses, sleep=pauses.append)
    hw.init_pwm()
    mark = len(rig.pwm_bus.writes)
    hw.hold(robot.outputs(np.zeros(NUM_JOINTS)).pulses_us, stagger_s=0.1)
    bursts = [w for w in rig.pwm_bus.writes[mark:] if w[1][0] != 0x00]
    assert len(bursts) == NUM_JOINTS
    assert pauses.count(0.1) == NUM_JOINTS


def test_a_gait_that_reads_the_imu_refuses_a_moving_robot_until_go_is_given_again(capsys) -> None:  # noqa: ANN001
    scene = FakeScene()
    scene.play("turn_left")
    gait = load_gait(NETWORK)

    class Gate:
        calls = 0

        def poll(self) -> bool:
            Gate.calls += 1
            if Gate.calls == 30:  # stopped moving, a later go is good
                scene.play(None)
            return Gate.calls % 10 == 0

    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1), scene=scene)
    result = r.loop.run(Gate())
    assert result.reason == "run_cap"
    assert "not at rest" in capsys.readouterr().out
    assert Gate.calls > 10


def test_contact_networks_are_refused_there_are_no_switches() -> None:
    gait = load_gait(CPG)
    gait.meta = {**gait.meta, "variant": {"contacts": True}}
    with pytest.raises(ValueError, match="foot switches"):
        GaitSource(gait)


def test_no_imu_stops_a_gait_that_reads_it_before_any_motion() -> None:
    scene = FakeScene()
    r = Rigged(GaitSource(load_gait(NETWORK)), LoopConfig(cap_seconds=1.0, stagger_s=0.0), scene=scene)
    del r.rig.imu_bus.devices[0x6B]
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "IMU" in result.detail
    assert not r.times
    r.assert_stopped()


def test_a_plain_cpg_runs_without_an_imu(capsys) -> None:  # noqa: ANN001
    gait = load_gait(CPG)
    gait.steering_gain = 0.0
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1))
    del r.rig.imu_bus.devices[0x6B]
    assert r.loop.run(ImmediateGo()).reason == "run_cap"
    assert "warning: no IMU" in capsys.readouterr().out


# --- slew and clip as _rollout -------------------------------------------------------- #

def test_clip_then_slew_on_every_tick() -> None:
    source = TrajectorySource(lambda t: np.full(NUM_JOINTS, 5.0), 10.0, max_joint_speed=2.0)
    r = Rigged(source, LoopConfig(cap_seconds=2.0, stagger_s=0.0, rest_seconds=0.1))
    sent = []
    send = r.hw.send
    r.hw.send = lambda pulses: (sent.append(dict(pulses["P3"])), send(pulses))
    r.loop.run(ImmediateGo())
    angles = np.array([[p[c] for c in range(12)] for p in sent])
    steps = np.diff(angles, axis=0)
    per_tick_us = math.degrees(2.0 * DT) * 2000.0 / 180.0
    assert np.abs(steps).max() <= per_tick_us + 1e-6
    np.testing.assert_allclose(angles[-1], 2500.0)  # limit reached, then held
    assert JOINT_LIMIT == pytest.approx(math.pi / 2)


# --- the log ----------------------------------------------------------------------- #

def test_every_tick_is_logged_with_everything(tmp_path: Path) -> None:
    robot = RobotMap(fake_robot_map().joints, imu=ImuConfig(verified=True), pots=True)
    log = TickLog(tmp_path / "x.csv")
    gait = load_gait(CPG)
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.5, stagger_s=0.0, rest_seconds=0.1), robot, log)
    r.hw._spi_factory = r.rig.spi_factory  # noqa: SLF001
    result = r.loop.run(ImmediateGo())
    rows = list(csv.DictReader((tmp_path / "x.csv").open()))
    assert len(rows) == result.ticks == 25
    assert set(rows[0]) == set(log_columns())
    row = rows[3]
    assert float(row["t_s"]) == pytest.approx(0.06)
    assert float(row["loop_ms"]) >= 0
    for joint in JOINT_NAMES:
        assert row[f"cmd_{joint}"] != ""
        assert 0 <= float(row[f"angle_{joint}"]) <= 180
        assert row[f"clip_{joint}"] in ("0", "1")
        assert row[f"pot_{joint}"] != ""
    assert row["imu_ok"] == "1"
    assert int(row["raw_az"]) == pytest.approx(1 / 0.488e-3, abs=2)
    assert float(row["az_g"]) == pytest.approx(1.0, abs=1e-3)
    assert float(row["battery_v"]) == pytest.approx(7.8, abs=0.02)
    summary = json.loads((tmp_path / "x.summary.json").read_text())
    assert summary["reason"] == "run_cap"
    assert summary["outputs_off"] is True


def test_the_log_records_clipping(tmp_path: Path) -> None:
    joints = {n: JointMap(n, "P3", c, 1, 0.0, 85.0, 95.0, verified=True) for c, n in enumerate(JOINT_NAMES)}
    log = TickLog(tmp_path / "x.csv")
    source = TrajectorySource(lambda t: np.full(NUM_JOINTS, 1.0), 1.0)
    r = Rigged(source, LoopConfig(cap_seconds=0.5, stagger_s=0.0, rest_seconds=0.1), RobotMap(joints), log)
    result = r.loop.run(ImmediateGo())
    rows = list(csv.DictReader((tmp_path / "x.csv").open()))
    assert rows[-1]["clip_L1_hip"] == "1"
    assert float(rows[-1]["angle_L1_hip"]) == 95.0
    assert result.clipped_ticks > 0


# --- optional reads ----------------------------------------------------------------- #

def test_failed_battery_reads_do_not_stop_the_loop(tmp_path: Path) -> None:
    log = TickLog(tmp_path / "x.csv")
    r = Rigged(config=LoopConfig(cap_seconds=0.2, stagger_s=0.0, rest_seconds=0.1, battery_every=1), log=log)
    r.hw.init_optional()
    real = r.hw.read_battery
    r.hw.read_battery = lambda: (r.rig.imu_bus.__setattr__("fail_reads", 1), real())[1]
    assert r.loop.run(ImmediateGo()).reason == "run_cap"
    assert r.hw.optional_failures["battery"] > 0
    assert list(csv.DictReader((tmp_path / "x.csv").open()))[3]["battery_v"] == ""


def test_low_battery_stops_only_if_configured() -> None:
    joints = fake_robot_map().joints
    r = Rigged(config=LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1),
               robot=RobotMap(joints, battery_min_volts=8.0))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "battery_low"
    r.assert_stopped()


def test_a_failed_imu_read_holds_the_state_then_stops_a_network() -> None:
    gait = load_gait(NETWORK)
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1, imu_failure_limit=4))
    r.clock.on_tick = mid_run(10, lambda: setattr(r.rig.imu_bus, "fail_all_reads", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_failed"
    assert result.imu_failures == 4
    assert result.ticks == 13
    r.assert_stopped()


def test_a_few_failed_imu_reads_do_not_stop_a_network() -> None:
    gait = load_gait(NETWORK)
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=0.5, stagger_s=0.0, rest_seconds=0.1, imu_failure_limit=4))
    r.clock.on_tick = mid_run(5, lambda: setattr(r.rig.imu_bus, "fail_reads", 3))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert result.imu_failures == 3


def test_imu_failures_never_stop_a_gait_that_does_not_read_it() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=0.3, stagger_s=0.0, rest_seconds=0.1, imu_failure_limit=2))
    r.clock.on_tick = mid_run(2, lambda: setattr(r.rig.imu_bus, "fail_all_reads", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "complete" or result.reason == "run_cap"
    assert result.imu_failures > 2


def test_large_tilt_stops_when_asked() -> None:
    scene = FakeScene()
    gait = load_gait(CPG)
    r = Rigged(GaitSource(gait), LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1, max_tilt_deg=10.0),
               scene=scene)
    r.clock.on_tick = mid_run(5, lambda: scene.play("right_down"))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "large_tilt"
    r.assert_stopped()


# --- every way out ends the same ---------------------------------------------------- #

@pytest.mark.parametrize(("number", "reason"), [
    (signal.SIGINT, "ctrl_c"), (signal.SIGTERM, "sigterm"), (signal.SIGHUP, "sighup"),
    (signal.SIGQUIT, "sigquit"), (signal.SIGTSTP, "sigtstp"),
])
def test_stop_signals_mid_run(number: signal.Signals, reason: str) -> None:
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.on_tick = mid_run(20, lambda: os.kill(os.getpid(), number))
    result = r.loop.run(ImmediateGo())
    assert result.reason == reason
    assert 19 <= result.ticks <= 21  # the signal lands inside the 20th send
    assert result.report.outputs_off
    r.assert_stopped()


def test_a_signal_while_waiting_for_go() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))

    class Gate:
        def poll(self) -> bool:
            os.kill(os.getpid(), signal.SIGTERM)
            return False

    result = r.loop.run(Gate())
    assert result.reason == "sigterm"
    assert not r.times
    r.assert_stopped()


def test_handlers_are_put_back() -> None:
    before = signal.getsignal(signal.SIGTERM)
    Rigged(config=LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1)).loop.run(ImmediateGo())
    assert signal.getsignal(signal.SIGTERM) == before


def test_any_exception_stops_it_and_is_reported() -> None:
    def broken(t: float) -> np.ndarray:
        if t > 0.1:
            raise ZeroDivisionError("gait bug")
        return np.zeros(NUM_JOINTS)

    r = Rigged(TrajectorySource(broken, 10.0))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "gait bug" in result.detail
    assert "ZeroDivisionError" in result.tracebacks
    assert result.report.outputs_off
    r.assert_stopped()


def test_a_non_finite_command_stops_it() -> None:
    r = Rigged(TrajectorySource(lambda t: np.full(NUM_JOINTS, np.nan if t > 0.1 else 0.0), 10.0))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "non-finite" in result.detail
    r.assert_stopped()


def test_a_servo_write_failing_twice_stops_it() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.on_tick = mid_run(5, lambda: setattr(r.rig.pwm_bus, "fail_writes", 2))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "write failure" in result.detail
    assert result.report.outputs_off
    r.assert_stopped()


def test_a_dead_bus_is_shouted_about_and_nothing_raises(capsys) -> None:  # noqa: ANN001
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.on_tick = mid_run(5, lambda: setattr(r.rig.pwm_bus, "fail_all_writes", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert not result.report.outputs_off
    assert len(result.report.failures) == 4
    assert "CUT THE POWER" in capsys.readouterr().out
    assert r.rig.pwm["P3"].any_pulses()  # the fake says what the real chip would do: still pulsing


def test_a_failing_first_step_still_puts_the_chip_to_sleep() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))
    real_write = r.rig.pwm_bus.write

    def write(address: int, data: bytes) -> None:
        if data == bytes([0xFB, 0x10]):
            raise OSError(121, "nack")
        real_write(address, data)

    def break_it() -> None:
        r.rig.pwm_bus.write = write
        os.kill(os.getpid(), signal.SIGTERM)

    r.clock.on_tick = mid_run(3, break_it)
    result = r.loop.run(ImmediateGo())
    assert not result.report.outputs_off
    assert r.rig.pwm["P3"].asleep


def test_the_stop_cannot_be_interrupted_by_a_second_signal() -> None:
    calls = []

    def stop_outputs() -> list[str]:
        calls.append("in")
        os.kill(os.getpid(), signal.SIGTERM)  # ignored during the stop
        calls.append("out")
        return []

    report = SafetyStop(stop_outputs).stop("test")
    assert calls == ["in", "out"]
    assert report.outputs_off


def test_a_second_signal_during_the_loops_stop_changes_nothing() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1))
    real = r.hw.stop_outputs

    def stop_outputs() -> list[str]:
        os.kill(os.getpid(), signal.SIGINT)
        return real()

    r.loop.safety = SafetyStop(stop_outputs)
    r.clock.on_tick = mid_run(3, lambda: os.kill(os.getpid(), signal.SIGTERM))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "sigterm"
    r.assert_stopped()


def test_stop_is_idempotent_but_tries_again_after_a_failure() -> None:
    outcomes = [["nack"], []]
    calls = []

    def stop_outputs() -> list[str]:
        calls.append(1)
        return outcomes.pop(0)

    stop = SafetyStop(stop_outputs)
    assert not stop.stop("a").outputs_off
    assert stop.stop("a").outputs_off
    assert stop.stop("a").outputs_off
    assert len(calls) == 2


def test_gc_is_back_on_after_a_run() -> None:
    import gc  # noqa: PLC0415

    assert gc.isenabled()
    Rigged(config=LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1)).loop.run(ImmediateGo())
    assert gc.isenabled()


def test_a_missing_board_never_moves_and_is_reported() -> None:
    robot = RobotMap({"L1_hip": JointMap("L1_hip", "P4", 0, 1, verified=True)})
    r = Rigged(config=LoopConfig(cap_seconds=1.0, stagger_s=0.0), robot=robot)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "P4" in result.detail
    assert isinstance(HardwareError("x"), RuntimeError)


# --- the go word ---------------------------------------------------------------------- #

def test_stdin_go_wants_the_exact_word(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as stream:
        go = StdinGo("GO", stream)
        assert go.poll() is False
        os.write(write_fd, b"go\n")
        assert go.poll() is False
        assert "exactly GO" in capsys.readouterr().out
        os.write(write_fd, b"GO\n")
        assert go.poll() is True
        os.close(write_fd)
        with pytest.raises(EOFError):
            go.poll()


# --- the guard ------------------------------------------------------------------------ #

def run_guard(write_after, timeout_s: float = 0.2) -> tuple[str, list[str]]:  # noqa: ANN001
    read_fd, write_fd = os.pipe()
    calls: list[str] = []
    thread = threading.Thread(target=write_after, args=(write_fd,))
    thread.start()
    outcome = guard_loop(read_fd, lambda: calls.append("stop") or [], lambda: calls.append("kill"), timeout_s)
    thread.join()
    os.close(read_fd)
    return outcome, calls


def test_guard_parent_died() -> None:
    def scenario(fd: int) -> None:
        os.write(fd, safety.HEARTBEAT)
        os.close(fd)

    outcome, calls = run_guard(scenario)
    assert outcome == "parent_died"
    assert calls == ["stop"]


def test_guard_parent_hung_is_killed_first() -> None:
    writes = []

    def scenario(fd: int) -> None:
        os.write(fd, safety.HEARTBEAT)
        writes.append(fd)

    outcome, calls = run_guard(scenario)
    os.close(writes[0])
    assert outcome == "parent_hung"
    assert calls == ["kill", "stop"]


def test_guard_quit_does_nothing() -> None:
    def scenario(fd: int) -> None:
        os.write(fd, safety.HEARTBEAT + safety.QUIT)
        os.close(fd)

    outcome, calls = run_guard(scenario)
    assert outcome == "quit"
    assert calls == []


def test_guard_is_not_armed_before_the_first_heartbeat() -> None:
    def scenario(fd: int) -> None:
        time.sleep(0.5)  # over the timeout, waiting for go: no takeover
        os.write(fd, safety.QUIT)
        os.close(fd)

    outcome, calls = run_guard(scenario)
    assert outcome == "quit"
    assert calls == []


def read_record(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def test_guard_process_stops_the_chip_when_the_pipe_closes(tmp_path: Path) -> None:
    """A real second process, fake chips recording to a file. A kill -9 of the walking
    process closes this same pipe."""
    record = tmp_path / "record.txt"
    guard = GuardClient(None, fake_record=record)
    guard.start()
    guard.heartbeat()
    guard.process.stdin.close()
    assert guard.process.wait(timeout=20.0) == 0
    lines = read_record(record)
    assert lines == ["1 0x40 0114", "1 0x40 fb10", "1 0x40 fd00", "1 0x40 0030"]


def test_guard_process_does_nothing_on_a_clean_finish(tmp_path: Path) -> None:
    record = tmp_path / "record.txt"
    guard = GuardClient(None, fake_record=record)
    guard.start()
    process = guard.process
    guard.heartbeat()
    guard.finish()
    assert process.returncode == 0
    assert read_record(record) == []


def test_guard_ignores_ctrl_c_at_the_terminal(tmp_path: Path) -> None:
    record = tmp_path / "record.txt"
    guard = GuardClient(None, fake_record=record)
    guard.start()
    guard.process.send_signal(signal.SIGINT)
    guard.process.send_signal(signal.SIGHUP)
    with pytest.raises(subprocess.TimeoutExpired):
        guard.process.wait(timeout=0.3)
    guard.finish()
    assert read_record(record) == []
    assert sys.executable  # the guard runs with this interpreter


# --- the robot's own start sequence, through run(), with a gait --------------------------- #

class Recording(GaitSource):
    """What the gait was given and what it said, tick by tick."""

    def __init__(self, gait) -> None:  # noqa: ANN001
        super().__init__(gait)
        self.seen = []
        self.said = []

    def target(self, t: float, sensors) -> np.ndarray:  # noqa: ANN001
        self.seen.append((t, sensors))
        self.said.append(super().target(t, sensors).copy())
        return self.said[-1]


GYRO_BIAS = np.array([0.1, -0.05, 0.17])
TILTED = np.array([0.02, -0.03, 1.01])


@pytest.mark.parametrize("path", [NETWORK, CPG], ids=["network", "cpg"])
def test_run_calibrates_gyro_bias_and_tilt_before_the_first_tick(path: Path) -> None:
    source = Recording(load_gait(path))
    r = Rigged(source, LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.2))
    r.rig.imu.source = lambda: (GYRO_BIAS, TILTED)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert source.seen[0][0] == 0.0
    for _, sensors in source.seen:  # within the 16-bit counts and the fake's one-LSB dither
        assert np.abs(sensors.gyro).max() < 1e-3
        assert np.abs(sensors.gravity_xy).max() < 2e-3
    assert abs(source.seen[-1][1].heading) < 1e-3


def test_run_holds_zero_at_each_joints_own_trim_and_sign() -> None:
    joints = {name: JointMap(name, "P3", c, 1 if c % 2 else -1, float(c) - 5.0, verified=True)
              for c, name in enumerate(JOINT_NAMES)}
    held = []

    class Gate:
        def __init__(self, r) -> None:  # noqa: ANN001
            self.r = r

        def poll(self) -> bool:
            held.append([self.r.rig.pwm["P3"].pulse_us(c) for c in range(NUM_JOINTS)])
            return True

    r = Rigged(GaitSource(load_gait(CPG)), LoopConfig(cap_seconds=0.04, stagger_s=0.0, rest_seconds=0.02), RobotMap(joints, imu=ImuConfig(verified=True)))
    assert r.loop.run(Gate(r)).reason == "run_cap"
    tick_us = r.rig.pwm["P3"].tick_us
    np.testing.assert_allclose(held[0], [angle_to_pulse_us(90.0 + c - 5.0) for c in range(NUM_JOINTS)], atol=2 * tick_us)
    assert max(held[0]) - min(held[0]) > 100.0, "the trims are in the pulses"


def turning_rig() -> tuple[Rigged, list]:
    """A rig that turns at the rate in the list; set it from the first tick on, after the rest."""
    now = [0.0]
    r = Rigged(config=LoopConfig(cap_seconds=2.0, stagger_s=0.0, rest_seconds=0.1))
    r.rig.imu.source = lambda: (np.array([0.0, 0.0, now[0]]), np.array([0.0, 0.0, 1.0]))
    return r, now


def test_the_filter_gets_the_measured_time_not_the_nominal_tick() -> None:
    """Two late ticks skip five ticks of the gait clock: heading must count them."""
    r, rate = turning_rig()

    def on_tick(n: int) -> None:
        rate[0] = 0.5
        if n in (10, 40):
            r.clock.now += 0.05

    r.clock.on_tick = on_tick
    result = r.loop.run(ImmediateGo())
    assert result.overruns == 2
    measured_rate = 0.5  # counts of 0.61 mrad/s: within 0.0003 of it
    elapsed = r.times[-1] - r.times[0]
    assert r.loop.filter.heading == pytest.approx(measured_rate * (elapsed - 0.01), abs=2e-3)


@pytest.mark.parametrize("every", [20, 10, 5])
def test_failed_reads_in_the_loop_do_not_lose_the_heading(every: int) -> None:
    r, rate = turning_rig()

    def on_tick(n: int) -> None:
        rate[0] = 0.5
        if n % every == 0:
            r.rig.imu_bus.fail_reads = 1

    r.clock.on_tick = on_tick
    result = r.loop.run(ImmediateGo())
    assert result.imu_failures >= 100 // every - 1
    assert r.loop.filter.heading == pytest.approx(0.5 * (r.times[-1] - r.times[0]), abs=0.03)


@pytest.mark.parametrize("path", [NETWORK, CPG], ids=["network", "cpg"])
def test_a_second_run_of_one_source_starts_clean(path: Path) -> None:
    source = Recording(load_gait(path))
    config = LoopConfig(cap_seconds=0.3, stagger_s=0.0, rest_seconds=0.1)
    Rigged(source, config).loop.run(ImmediateGo())
    first = np.array(source.said)
    source.said.clear()
    Rigged(source, config).loop.run(ImmediateGo())
    np.testing.assert_array_equal(np.array(source.said), first)


def test_run_goes_through_start_and_the_plant_uses_the_same_start() -> None:
    calls = []

    class Spied(ControlLoop):
        def start(self, go) -> None:  # noqa: ANN001
            calls.append("start")
            super().start(go)

    r = Rigged(config=LoopConfig(cap_seconds=0.04, stagger_s=0.0, rest_seconds=0.02))
    loop = Spied(r.source, r.robot, r.hw, r.loop.config, None, r.clock)
    assert loop.run(ImmediateGo()).reason == "run_cap"
    assert calls == ["start"]


# --- an IMU that acknowledges and lies ----------------------------------------------------- #

def network_rig(cap: float = 5.0, **config) -> Rigged:  # noqa: ANN003
    return Rigged(GaitSource(load_gait(NETWORK)),
                  LoopConfig(**{"cap_seconds": cap, "stagger_s": 0.0, "rest_seconds": 0.1, **config}))


def test_a_frozen_imu_stops_a_network_soon() -> None:
    r = network_rig()
    r.clock.on_tick = mid_run(50, lambda: setattr(r.rig.imu, "frozen", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_failed"
    assert "stale" in result.detail
    assert result.ticks <= 50 + 3 + 10
    r.assert_stopped()


def test_a_chip_reset_stops_a_network_at_the_next_read_back() -> None:
    r = network_rig()

    def reset() -> None:
        r.rig.imu.regs[0x10] = r.rig.imu.regs[0x11] = 0

    r.clock.on_tick = mid_run(55, reset)
    result = r.loop.run(ImmediateGo())
    assert result.reason in ("imu_reset", "imu_failed")
    assert result.ticks <= 55 + 12
    r.assert_stopped()


def test_a_read_back_alone_catches_a_changed_range() -> None:
    """The outputs keep moving, in other units: only the registers can tell."""
    r = network_rig()

    def rerange() -> None:
        r.rig.imu.regs[0x10] = 0b10000000  # +-2 g

    r.clock.on_tick = mid_run(30, rerange)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_reset"
    assert result.ticks <= 30 + 25
    r.assert_stopped()


def test_an_all_zero_burst_counts_as_a_failed_read_at_once() -> None:
    r = network_rig(imu_registers_every=10 ** 9)

    def reset() -> None:
        r.rig.imu.regs[0x10] = r.rig.imu.regs[0x11] = 0

    r.clock.on_tick = mid_run(30, reset)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_failed"
    assert "all zero" in result.detail
    assert result.imu_failures == 10


def test_a_chip_that_freezes_while_holding_never_starts_a_gait() -> None:
    class Gate:
        def __init__(self, r) -> None:  # noqa: ANN001
            self.r = r

        def poll(self) -> bool:
            self.r.rig.imu.frozen = True
            return True

    r = network_rig()
    result = r.loop.run(Gate(r))
    assert result.reason == "imu_failed"
    assert not r.times
    r.assert_stopped()


def test_a_frozen_rest_window_is_refused_even_under_the_stale_limit(capsys) -> None:  # noqa: ANN001
    class Gate:
        def __init__(self, r) -> None:  # noqa: ANN001
            self.r = r

        def poll(self) -> bool:
            self.r.rig.imu.frozen = True
            return True

    r = network_rig(imu_stale_limit=10 ** 6, max_hold_seconds=1.0)
    result = r.loop.run(Gate(r))
    assert result.reason == "hold_limit"
    assert not r.times
    assert "do not change at all" in capsys.readouterr().out


def test_alternating_failures_do_stop_a_network() -> None:
    """Ten in a row never happens; half of all reads failing must still end it."""
    r = network_rig()

    def on_tick(n: int) -> None:
        if n % 2 == 0:
            r.rig.imu_bus.fail_reads = 1

    r.clock.on_tick = on_tick
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_failed"
    assert "of the last" in result.detail
    assert result.ticks < 40
    r.assert_stopped()


def test_a_rare_failure_does_not_stop_a_network() -> None:
    r = network_rig(cap=2.0)

    def on_tick(n: int) -> None:
        if n % 7 == 0:
            r.rig.imu_bus.fail_reads = 1

    r.clock.on_tick = on_tick
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert result.imu_failures >= 12


def test_a_promised_tilt_stop_needs_the_imu_alive_on_a_gait_that_does_not_read_it(capsys) -> None:  # noqa: ANN001
    config = LoopConfig(cap_seconds=5.0, stagger_s=0.0, rest_seconds=0.1, max_tilt_deg=60.0)
    r = Rigged(config=config)
    assert not r.source.needs_imu
    r.clock.on_tick = mid_run(50, lambda: setattr(r.rig.imu_bus, "fail_all_reads", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_failed"
    assert result.ticks < 70
    r.assert_stopped()
    r = Rigged(config=config)
    del r.rig.imu_bus.devices[0x6B]
    result = r.loop.run(ImmediateGo())
    assert result.reason == "exception"
    assert "tilt stop" in result.detail
    assert not r.times
    r.assert_stopped()
    capsys.readouterr()


def test_without_a_tilt_stop_a_dead_imu_warns_once_and_walks_on(capsys) -> None:  # noqa: ANN001
    r = Rigged(config=LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1))
    r.clock.on_tick = mid_run(5, lambda: setattr(r.rig.imu, "frozen", True))
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap"
    assert capsys.readouterr().out.count("warning: IMU") == 1


def test_a_dead_imu_during_the_hold_does_not_trap_a_gait_that_does_not_read_it() -> None:
    r = Rigged(config=LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1))

    class Gate:
        def __init__(self, r) -> None:  # noqa: ANN001
            self.r = r

        def poll(self) -> bool:
            self.r.rig.imu_bus.fail_all_reads = True
            return True

    assert r.loop.run(Gate(r)).reason == "run_cap"


# --- the hold ------------------------------------------------------------------------------ #

def test_holding_zero_has_a_time_limit() -> None:
    class Never:
        def poll(self) -> bool:
            return False

    r = Rigged(GaitSource(load_gait(CPG)), LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1, max_hold_seconds=60.0))
    start = r.clock.now
    result = r.loop.run(Never())
    assert result.reason == "hold_limit"
    assert 60.0 <= r.clock.now - start <= 60.1
    assert not r.times
    r.assert_stopped()
    assert LoopConfig().max_hold_seconds == 120.0
    with pytest.raises(ValueError, match="max_hold_seconds"):
        LoopConfig(max_hold_seconds=0.0)


def test_the_guard_hears_a_heartbeat_from_the_first_pulse_on() -> None:
    beats = []
    r = Rigged(config=LoopConfig(cap_seconds=0.02, stagger_s=0.1, rest_seconds=0.1))
    pulses_when_beating = []
    loop = ControlLoop(r.source, r.robot, r.hw, r.loop.config, None, r.clock,
                       heartbeat=lambda: (beats.append(r.clock.now), pulses_when_beating.append(r.rig.pwm["P3"].any_pulses())))

    class Gate:
        calls = 0

        def poll(self) -> bool:
            Gate.calls += 1
            return Gate.calls > 5

    assert loop.run(Gate()).reason == "run_cap"
    assert pulses_when_beating[0], "armed only once a pulse exists"
    assert len(beats) >= NUM_JOINTS + Gate.calls
    assert max(np.diff(beats)) < safety.GUARD_TIMEOUT_S


# --- go cannot be typed ahead on a terminal -------------------------------------------------- #

def test_go_typed_before_the_hold_is_forgotten_on_a_terminal(capsys) -> None:  # noqa: ANN001
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    with os.fdopen(slave) as stream:
        go = StdinGo("GO", stream)
        os.write(master, b"GO\n")
        assert go.poll() is False, "typed before the first poll"
        assert "Holding the pose" in capsys.readouterr().out
        assert go.poll() is False
        os.write(master, b"GO\n")
        for _ in range(200):
            if go.poll():
                break
            time.sleep(0.01)
        else:
            pytest.fail("typed after the hold began, it must count")
    os.close(master)


def test_a_pipe_is_not_flushed() -> None:
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"GO\n")
    with os.fdopen(read_fd) as stream:
        assert StdinGo("GO", stream).poll() is True
    os.close(write_fd)


# --- the guard when its own stop fails ------------------------------------------------------- #

GUARD_DEAD_BUS = """
import sys
sys.path.insert(0, {root!r})
from bridge import fake_hw, safety
original = fake_hw.FakeRig.__init__
def dead(self, *args, **kwargs):
    original(self, *args, **kwargs)
    self.pwm_bus.fail_all_writes = True
fake_hw.FakeRig.__init__ = dead
sys.exit(safety._guard_main(sys.argv[1:]))
"""


def test_a_guard_whose_stop_fails_tells_the_terminal_and_exits_3(tmp_path: Path) -> None:
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])  # noqa: S603
    guard = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", GUARD_DEAD_BUS.format(root=str(ROOT)), "--parent", str(parent.pid),
         "--timeout", "0.2", "--fake-record", str(tmp_path / "r.txt")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT,
    )
    try:
        assert guard.stdout.readline() == safety.READY
        guard.stdin.write(safety.HEARTBEAT)
        guard.stdin.flush()
        assert guard.wait(timeout=60) == safety.EXIT_STOP_FAILED  # stdin stays open: silence, not EOF
        text = guard.stderr.read().decode()
        assert "taking over" in text
        assert text.count("CUT THE POWER NOW") == safety.GUARD_STOP_ATTEMPTS
        assert "parent_hung" in text
        assert parent.wait(timeout=10) == -signal.SIGKILL
    finally:
        parent.kill()
        guard.kill()


def test_stop_and_tell_tries_again_and_a_recovered_bus_ends_it_well(capsys) -> None:  # noqa: ANN001
    outcomes = [["P3: sleep: nack"], []]
    assert safety._stop_and_tell(lambda: outcomes.pop(0), pause=lambda _s: None) == []  # noqa: SLF001
    err = capsys.readouterr().err
    assert "CUT THE POWER NOW" in err
    assert "P3: sleep: nack" in err


def test_stop_and_tell_survives_a_stop_that_raises(capsys) -> None:  # noqa: ANN001
    def broken() -> list[str]:
        raise RuntimeError("bus gone")

    failures = safety._stop_and_tell(broken, pause=lambda _s: None)  # noqa: SLF001
    assert len(failures) == 1
    assert "bus gone" in capsys.readouterr().err


GUARD_CLIENT_DIES = """
import os, sys
sys.path.insert(0, {root!r})
from pathlib import Path
from bridge.safety import GuardClient
guard = GuardClient(None, fake_record=Path({record!r}))
guard.start()
guard.heartbeat()
os._exit(0)
"""


def test_the_guards_alarm_reaches_the_terminal_of_the_program_that_started_it(tmp_path: Path) -> None:
    """Through the real ``GuardClient``, not ``_guard_main`` called by hand: the client must leave
    the guard the terminal's stderr, or the person never hears the takeover."""
    script = GUARD_CLIENT_DIES.format(root=str(ROOT), record=str(tmp_path / "record.txt"))
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False)  # noqa: S603
    assert done.returncode == 0, done.stderr
    assert "guard: taking over" in done.stderr
    assert "parent_died" in done.stderr


# --- one wrong byte is not a reset ----------------------------------------------------------- #

def wrong_bytes(r: Rigged, register: int, at_tick: int, count: int = 1) -> list[int]:
    """The next ``count`` read-backs of ``register`` from ``at_tick`` on come back with one bit
    flipped: a bus without CRC, the chip itself unchanged."""
    real = r.rig.imu_bus.read_reg
    seen = []

    def read_reg(address: int, reg: int, n: int) -> bytes:
        out = real(address, reg, n)
        if reg == register and r.loop.result.ticks >= at_tick and len(seen) < count:
            seen.append(reg)
            return bytes([out[0] ^ 0x01])
        return out

    r.rig.imu_bus.read_reg = read_reg
    return seen


@pytest.mark.parametrize("register", [0x10, 0x11], ids=["CTRL1_XL", "CTRL2_G"])
def test_one_wrong_read_back_byte_is_read_again_and_the_walk_goes_on(register: int) -> None:
    r = network_rig(cap=3.0)
    seen = wrong_bytes(r, register, 100)
    result = r.loop.run(ImmediateGo())
    assert seen == [register]
    assert result.reason == "run_cap", result.detail
    assert result.imu_register_glitches == 1
    r.assert_stopped()


@pytest.mark.parametrize("register", [0x10, 0x11], ids=["CTRL1_XL", "CTRL2_G"])
def test_a_register_that_stays_wrong_ends_the_run(register: int) -> None:
    """Each of the two: the gyro's range matters as much as the accelerometer's."""
    r = network_rig()

    def rerange() -> None:
        r.rig.imu.regs[register] ^= 0b00000100  # the next range up or down, the chip still running

    r.clock.on_tick = mid_run(30, rerange)
    result = r.loop.run(ImmediateGo())
    assert result.reason == "imu_reset"
    assert result.ticks <= 30 + 25
    assert result.imu_register_glitches == 0
    r.assert_stopped()


def test_two_wrong_read_backs_in_a_row_count_as_a_reset() -> None:
    r = network_rig()
    wrong_bytes(r, 0x10, 10, count=2)
    assert r.loop.run(ImmediateGo()).reason == "imu_reset"


def test_a_glitch_is_in_the_summary_for_the_lab(tmp_path: Path) -> None:
    r = Rigged(GaitSource(load_gait(NETWORK)), LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1),
               log=TickLog(tmp_path / "x.csv"))
    wrong_bytes(r, 0x10, 10)
    r.loop.run(ImmediateGo())
    assert json.loads((tmp_path / "x.summary.json").read_text())["imu_register_glitches"] == 1


class ChangesAtGo:
    """Go after the rest window has filled, with something done to the rig at that moment."""

    def __init__(self, action, after_polls: int = 8, go_later: int = 0) -> None:  # noqa: ANN001
        self.action, self.after_polls, self.go_later = action, after_polls, go_later
        self.polls = 0
        self.at: float | None = None

    def poll(self) -> bool:
        self.polls += 1
        if self.polls == self.after_polls:
            self.action()
        return self.polls >= self.after_polls + self.go_later


def test_the_range_registers_are_checked_at_go_before_the_first_send() -> None:
    r = network_rig()

    def rerange() -> None:
        r.rig.imu.regs[0x10] = 0b10000000  # +-2 g; the window before it stays a good rest

    result = r.loop.run(ChangesAtGo(rerange))
    assert result.reason == "imu_reset"
    assert not r.times, "the gait must not have sent anything"
    r.assert_stopped()


def test_one_wrong_byte_at_go_does_not_refuse_the_start() -> None:
    r = network_rig(cap=0.5)
    result = r.loop.run(ChangesAtGo(lambda: wrong_bytes(r, 0x10, 0)))  # not the one read at init: that one sets the scale
    assert result.reason == "run_cap", result.detail
    assert result.imu_register_glitches == 1


# --- go was given and the rest window will not fill -------------------------------------------- #

def flaky_reads(r: Rigged, every: int) -> None:
    real = r.rig.imu_bus.read_reg
    count = [0]

    def read_reg(address: int, register: int, n: int) -> bytes:
        if register == OUTX_L_G:
            count[0] += 1
            if count[0] % every == 0:
                raise OSError(5, "flaky")
        return real(address, register, n)

    r.rig.imu_bus.read_reg = read_reg


def test_go_held_up_by_failing_reads_says_why_and_the_limit_does_not_blame_the_person(capsys) -> None:  # noqa: ANN001
    r = Rigged(GaitSource(load_gait(NETWORK)), LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=1.0, max_hold_seconds=20.0))
    flaky_reads(r, 10)
    result = r.loop.run(ImmediateGo())
    out = capsys.readouterr().out
    assert result.reason == "hold_limit"
    assert not r.times
    assert "nobody gave go" not in result.detail
    assert "go was given" in result.detail
    assert "unbroken" in result.detail
    assert "the read failed" in result.detail
    said = [line for line in out.splitlines() if "go was given" in line]
    assert 1 <= len(said) <= 5, "said, at a pace a person can read: once per 5 s of a 20 s hold"
    assert "unbroken" in said[0]
    r.assert_stopped()


def test_a_clean_hold_says_nothing_about_waiting(capsys) -> None:  # noqa: ANN001
    r = network_rig(cap=0.2)
    assert r.loop.run(ImmediateGo()).reason == "run_cap"
    assert "go was given" not in capsys.readouterr().out


def test_a_gait_that_does_not_need_the_imu_is_not_told_it_waits_for_it(capsys) -> None:  # noqa: ANN001
    r = Rigged(config=LoopConfig(cap_seconds=0.1, stagger_s=0.0, rest_seconds=0.1))
    flaky_reads(r, 3)
    assert r.loop.run(ImmediateGo()).reason == "run_cap"
    assert "go was given" not in capsys.readouterr().out


def test_with_no_go_the_limit_still_says_nobody_gave_it() -> None:
    class Never:
        def poll(self) -> bool:
            return False

    r = Rigged(GaitSource(load_gait(NETWORK)), LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1, max_hold_seconds=3.0))
    result = r.loop.run(Never())
    assert result.reason == "hold_limit"
    assert "nobody gave go" in result.detail


def test_a_go_refused_as_not_at_rest_is_not_reported_as_no_go(capsys) -> None:  # noqa: ANN001
    class Once:
        def __init__(self) -> None:
            self.polls = 0

        def poll(self) -> bool:
            self.polls += 1
            return self.polls == 8

    scene = FakeScene()
    scene.gravity_body = np.array([0.0, 0.0, -1.0])
    r = Rigged(GaitSource(load_gait(NETWORK)), LoopConfig(cap_seconds=1.0, stagger_s=0.0, rest_seconds=0.1, max_hold_seconds=3.0), scene=scene)
    r.rig.imu.source = lambda: (np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))  # turning
    result = r.loop.run(Once())
    assert result.reason == "hold_limit"
    assert "nobody gave go" not in result.detail
    assert "not at rest" in result.detail
    assert "not at rest" in capsys.readouterr().out


def test_a_bad_read_empties_the_rest_window() -> None:
    """A window is one unbroken stretch: go right after a failed read waits for a whole new one."""
    r = network_rig(cap=0.1, rest_seconds=0.1)
    needed = 5
    gate = ChangesAtGo(lambda: setattr(r.rig.imu_bus, "fail_reads", 1), after_polls=2 * needed, go_later=1)
    real_poll = gate.poll

    def poll() -> bool:
        given = real_poll()
        if given and gate.at is None:
            gate.at = r.clock.now  # the failed read has just happened, the window is empty
        return given

    gate.poll = poll
    assert r.loop.run(gate).reason == "run_cap"
    assert r.times[0] - gate.at == pytest.approx(needed * DT, abs=1e-9)


def test_chance_repeats_of_the_twelve_bytes_do_not_add_up() -> None:
    """A burst may repeat by chance; only repeats in a row mean a stale chip. Here every burst
    repeats once, far past the limit in total, and never twice in a row."""
    r = network_rig(cap=1.0)
    r.rig.imu.dither = False
    count = [0]

    def source() -> tuple[np.ndarray, np.ndarray]:
        count[0] += 1
        return np.zeros(3), np.array([0.0, 0.0, 1.0 + 0.002 * ((count[0] // 2) % 5)])

    r.rig.imu.source = source
    result = r.loop.run(ImmediateGo())
    assert result.reason == "run_cap", result.detail
    assert result.imu_failures == 0
