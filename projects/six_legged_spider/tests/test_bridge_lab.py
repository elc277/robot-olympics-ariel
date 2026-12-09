"""The lab tools under --fake, and that the Pi's files can run on the Pi. Fake chips only."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from bridge import fake_hw, lab
from bridge.fake_hw import FakeRig, fake_robot_map
from bridge.gait import JOINT_NAMES
from bridge.imu import snap_mount
from bridge.lab import Console
from bridge.loop import ImmediateGo
from bridge.mapping import JointMap, RobotMap

ROOT = Path(__file__).resolve().parents[1]
GAIT = ROOT / "gaits" / "race-cpg-24.json"
NETWORK = ROOT / "gaits" / "race-ds-legs.json"
SOFT = ROOT / "gaits" / "race-legs-soft.json"
EXAMPLE = ROOT / "bridge" / "robot.example.json"
PI_FILES = ["__init__.py", "gait.py", "mapping.py", "imu.py", "hardware.py", "safety.py", "loop.py", "fake_hw.py", "lab.py", "stop.py"]
BLOCKED = ("mujoco", "ariel", "torch", "hexapod", "cma", "smbus2", "spidev", "robohatlib")
LAZY = {"smbus2", "spidev"}


def scripted(*answers: str, go: bool = True) -> Console:
    queue = list(answers)

    def ask(_prompt: str) -> str:
        if not queue:
            pytest.fail(f"the tool asked more than scripted: {_prompt!r}")
        return queue.pop(0)

    return Console(ask=ask, go=ImmediateGo if go else None)


def run_tool(argv: list[str], console: Console, out: Path, capsys: pytest.CaptureFixture) -> tuple[int, str]:
    code = lab.main([*argv, "--out", str(out)], console)
    return code, capsys.readouterr().out


class Spy:
    """Hands out the fake rig a tool uses, for looking at it afterwards."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rigs: list[FakeRig] = []
        real = lab.FakeRig

        def build(*args, **kwargs) -> FakeRig:  # noqa: ANN002, ANN003
            rig = real(*args, **kwargs)
            self.rigs.append(rig)
            return rig

        monkeypatch.setattr(lab, "FakeRig", build)

    @property
    def rig(self) -> FakeRig:
        return self.rigs[-1]


def test_every_tool_exists_and_has_help(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as stop:
        lab.main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for tool in ("check", "identify", "imu", "sine", "stand", "run", "stop"):
        assert tool in text


# --- check ---------------------------------------------------------------------- #

def test_check_never_wakes_a_chip_and_saves_a_csv(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code, out = run_tool(["check", "--fake", "--seconds", "0.3"], scripted(), tmp_path, capsys)
    assert code == 0
    device = spy.rig.pwm["P3"]
    assert device.asleep
    assert not device.any_pulses()
    # at no point: no write ever cleared SLEEP
    assert not [d for _, d in spy.rig.pwm_bus.writes if d[0] == 0x00 and not d[1] & 0x10]
    for word in ("python", "numpy", "0x40", "0x6b", "WHO_AM_I 0x69", "battery", "period_ms_p50"):
        assert word in out
    saved = list(tmp_path.glob("check-2*.csv"))
    assert len(saved) == 1
    rows = dict(csv.reader(saved[0].open()))
    assert rows["i2c5_found"] == "0x34 0x6b"
    assert float(rows["battery_v"]) == pytest.approx(7.8, abs=0.02)
    # the real bursts did go out, while asleep
    assert [d for _, d in spy.rig.pwm_bus.writes if d[0] == 0x06 and len(d) == 49]


def test_check_does_not_need_a_map(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    empty = tmp_path / "empty.json"
    RobotMap({}).save(empty)
    code, out = run_tool(["check", "--fake", "--seconds", "0.1", "--robot", str(empty)], scripted(), tmp_path, capsys)
    assert code == 0
    assert "period_ms_p50" in out


def test_check_reports_absence_instead_of_dying(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    real = lab.FakeRig

    def no_imu(*args, **kwargs) -> FakeRig:  # noqa: ANN002, ANN003
        rig = real(*args, **kwargs)
        del rig.imu_bus.devices[0x6B]
        del rig.imu_bus.devices[0x34]
        return rig

    monkeypatch.setattr(lab, "FakeRig", no_imu)
    code, out = run_tool(["check", "--fake", "--seconds", "0.1"], scripted(), tmp_path, capsys)
    assert code == 0
    assert "IMU: not available" in out
    assert "battery: unreadable" in out


# --- identify -------------------------------------------------------------------- #

def identify_answers(joint: str, up: str = "y", trim: list[str] | None = None, limits: tuple[str, str] = ("20", "160")) -> list[str]:
    return ["MOVE", joint, up, *(trim or []), "", *limits]


def fast_identify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab, "_wiggle", lambda chip, channel: chip.set_pulses({channel: 1500.0}))


def test_identify_builds_the_file(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    spy = Spy(monkeypatch)
    target = tmp_path / "robot.json"
    RobotMap({}).save(target)
    answers = [*identify_answers("L2_hip", "n", ["5", "-1.5"]), *identify_answers("L2_knee", "y"), "skip", "quit"]
    code, _ = run_tool(["identify", "--fake", "--robot", str(target), "--channels", "3", "7", "9", "10"],
                       scripted(*answers), tmp_path, capsys)
    assert code == 0
    robot = RobotMap.load(target)
    hip, knee = robot.joints["L2_hip"], robot.joints["L2_knee"]
    assert (hip.channel, hip.sign, hip.trim_deg, hip.min_deg, hip.max_deg, hip.verified) == (3, -1, 3.5, 20.0, 160.0, True)
    assert (knee.channel, knee.sign, knee.trim_deg, knee.verified) == (7, 1, 0.0, True)
    assert len(robot.unverified()) == 10
    assert spy.rig.pwm["P3"].asleep
    assert not spy.rig.pwm["P3"].any_pulses()
    assert list(tmp_path.glob("identify-*.csv"))


def test_identify_stays_near_90_degrees(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab.time, "sleep", lambda _s: None)
    monkeypatch.setattr("bridge.hardware.time.sleep", lambda _s: None)
    spy = Spy(monkeypatch)
    code, _ = run_tool(["identify", "--fake", "--channels", "4"], scripted(*identify_answers("R1_knee")), tmp_path, capsys)
    assert code == 0
    device_writes = [d for a, d in spy.rig.pwm_bus.writes if a == 0x40 and d[0] == 0x06 + 4 * 4 and d[2] == 0]
    offs = [d[3] | d[4] << 8 for d in device_writes]
    assert offs
    tick = 1e6 / 50 / 4095
    widths = [(4095 - off) * tick for off in offs]
    assert all(abs(w - 1500.0) <= 2000.0 * lab.IDENTIFY_WIGGLE_DEG / 180.0 + tick for w in widths)


def test_identify_asks_for_every_channel_and_moves_nothing_unconfirmed(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code, _ = run_tool(["identify", "--fake", "--channels", "0", "1"], scripted("", "move"), tmp_path, capsys)
    assert code == 0
    assert not [d for _, d in spy.rig.pwm_bus.writes if d[0] == 0x06 and d[2] != 0]
    assert all(d[1] & 0x10 for _, d in spy.rig.pwm_bus.writes if d[0] == 0x00), "the chip never woke"


def test_identify_without_limits_leaves_the_joint_unverified(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    target = tmp_path / "robot.json"
    RobotMap({}).save(target)
    code, _ = run_tool(["identify", "--fake", "--robot", str(target), "--channels", "0"],
                       scripted(*identify_answers("L1_hip", limits=("", ""))), tmp_path, capsys)
    assert code == 0
    assert not RobotMap.load(target).joints["L1_hip"].verified


def test_identify_stops_the_chip_when_it_is_interrupted(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    spy = Spy(monkeypatch)

    def ask(prompt: str) -> str:
        if "Which joint" in prompt:
            raise KeyboardInterrupt
        return "MOVE"

    code = lab.main(["identify", "--fake", "--channels", "0", "--out", str(tmp_path)], Console(ask=ask))
    assert code == 1
    assert spy.rig.pwm["P3"].asleep
    assert not spy.rig.pwm["P3"].any_pulses()


# --- imu ------------------------------------------------------------------------- #

IMU_ANSWERS = ("", "", "", "", "", "", "")  # Enter for rest, then Enter before and after each motion


def fake_args() -> list[str]:
    return ["imu", "--fake", "--rest-seconds", "0.2"]


def test_imu_passes_every_sign_and_marks_verified_on_request(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    target = tmp_path / "robot.json"
    robot = fake_robot_map().with_imu(verified=False)
    robot.save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS, "y"), tmp_path, capsys)
    assert code == 0, out
    assert out.count("PASS") >= 4
    assert "FAIL" not in out
    assert "ALL SIGNS AND AXES PASS" in out
    assert RobotMap.load(target).imu.verified
    assert list(tmp_path.glob("imu-*.csv"))


@pytest.mark.parametrize("flip", ["gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y"])
def test_imu_fails_on_each_wrong_sign(flip: str, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, out = run_tool([*fake_args(), "--fake-flip", flip], scripted(*IMU_ANSWERS, "n"), tmp_path, capsys)
    assert code == 1
    assert "FAIL" in out
    assert "AN IMU CHECK FAILED" in out


def test_imu_fails_when_z_is_down_and_never_marks_verified(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target), "--fake-flip", "accel_z"],
                         scripted(*IMU_ANSWERS, "n"), tmp_path, capsys)
    assert code == 1
    assert "FAIL: the mount is wrong" in out
    assert not RobotMap.load(target).imu.verified


def test_imu_suggests_the_mount_and_the_suggestion_then_passes(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    mount = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    real_scene = lab.FakeScene
    monkeypatch.setattr(lab, "FakeScene", lambda: real_scene(mount))
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS, "y"), tmp_path, capsys)
    assert code == 1
    assert "suggest" in out
    written = RobotMap.load(target).imu
    np.testing.assert_allclose(written.matrix(), mount, atol=1e-3)
    assert not written.verified
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS, "y"), tmp_path, capsys)
    assert code == 0, out
    assert RobotMap.load(target).imu.verified


# --- sine ------------------------------------------------------------------------ #

SINE = ["sine", "--fake", "--segment-seconds", "0.3"]


def test_sine_asks_first_and_moves_nothing_without_the_word(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code = lab.main([*SINE, "--out", str(tmp_path)], scripted("no"))
    assert code == 2
    assert not spy.rig.pwm_bus.writes
    assert "not confirmed" in capsys.readouterr().err


def test_sine_refuses_without_a_map_entry(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    robot = tmp_path / "robot.json"
    RobotMap({"L2_hip": JointMap("L2_hip", "P3", 0, 1)}).save(robot)
    code = lab.main([*SINE, "--robot", str(robot), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "L2_knee" in capsys.readouterr().err
    assert not spy.rig.pwm_bus.writes


def test_sine_commands_the_review_amplitudes_on_l2_only(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, out = run_tool(SINE, scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    rows = list(csv.DictReader(next(tmp_path.glob("sine-*.csv")).open()))
    hip = np.array([float(r["cmd_L2_hip"]) for r in rows])
    knee = np.array([float(r["cmd_L2_knee"]) for r in rows])
    assert np.abs(hip).max() <= 0.5 + 1e-9
    assert knee.max() > 0.3
    assert all(r["angle_L1_hip"] == "nan" for r in rows), "no other servo gets a pulse"
    for model in ("soft", "datasheet", "geared", "weak"):
        assert model in out
    assert "0.21/273" in out  # lever 3's 0.8 Hz hip, soft
    assert "1.03/8" in out
    assert "0.14/0.18" in out
    assert "no potentiometers" in out


def test_sine_prints_measured_values_with_potentiometers(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, out = run_tool(["sine", "--fake", "--fake-pots", "--segment-seconds", "2.5"], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "no potentiometers" not in out
    assert "t63" in out
    assert "stand-in servo" in out


def test_gain_and_lag_arithmetic() -> None:
    t = np.arange(0.0, 12.0, 0.02)
    command = 0.5 * np.sin(2 * np.pi * 0.8 * t)
    measured = 0.4 * np.sin(2 * np.pi * 0.8 * (t - 0.1))
    gain, lag = lab.sine_gain_lag(t, command, measured, 0.8)
    assert gain == pytest.approx(0.8, abs=0.01)
    assert lag == pytest.approx(100.0, abs=2.0)
    step = np.clip((t - 1.0) / 0.5, 0.0, 1.0)
    after = t >= 1.0
    t63, t90 = lab.step_times(t[after], step[after], 1.0)
    assert t63 == pytest.approx(0.32, abs=0.03)
    assert t90 == pytest.approx(0.45, abs=0.03)
    assert lab.step_times(t[after], step[after] * 0.5, 1.0)[1] is None


def test_the_predictions_are_the_reviews() -> None:
    assert lab.PREDICTED_SINE[("L2_hip", 0.8)]["soft"] == (0.208, 273.1)
    assert lab.PREDICTED_SINE[("L2_hip", 2.0)]["weak"] == (0.576, 153.0)
    assert lab.PREDICTED_KNEE_STEP["datasheet"] == (0.14, 0.18)


# --- stand ------------------------------------------------------------------------ #

def test_stand_needs_every_entry_verified_or_a_knowing_flag(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code = lab.main(["stand", "--fake", "--robot", str(EXAMPLE), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "unverified" in capsys.readouterr().err
    assert not spy.rig.pwm_bus.writes
    partial = tmp_path / "partial.json"
    RobotMap({"L1_hip": JointMap("L1_hip", "P3", 0, 1, verified=True)}).save(partial)
    code = lab.main(["stand", "--fake", "--allow-unverified", "--robot", str(partial), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "no servo map entry" in capsys.readouterr().err


def test_the_stand_sequence_is_the_reviews_and_slow() -> None:
    function, duration, poses = lab.stand_trajectory(hold_s=1.0)
    names = [name for name, _ in poses]
    assert names[0] == "zero"
    assert names[1] == "six legs, knee -0.45"
    assert names[2] == "six legs, knee -0.9"
    assert "tripod A down" in names[3]
    assert names[-1] == "zero"
    t = np.arange(0.0, duration, 0.02)
    path = np.array([function(x) for x in t])
    assert np.abs(np.diff(path, axis=0)).max() / 0.02 <= lab.STAND_RAMP_RAD_S + 1e-6
    assert (path[:, ::2] == 0).all(), "hips stay at zero"
    assert path[:, 1].min() == pytest.approx(-0.9)
    tripod = poses[3][1]
    for leg in ("R1", "L2", "R3"):
        assert tripod[JOINT_NAMES.index(f"{leg}_knee")] == lab.SWING_KNEE
    for leg in ("L1", "R2", "L3"):
        assert tripod[JOINT_NAMES.index(f"{leg}_knee")] == -0.9


def test_stand_runs_and_stops(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    monkeypatch.setattr(lab, "STAND_RAMP_RAD_S", 4.0)
    code, out = run_tool(["stand", "--fake", "--hold-seconds", "0.1"], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert spy.rig.pwm["P3"].asleep
    assert not spy.rig.pwm["P3"].any_pulses()
    assert list(tmp_path.glob("stand-*.csv"))


def test_stand_without_the_word_moves_nothing(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    assert lab.main(["stand", "--fake", "--out", str(tmp_path)], scripted("yes")) == 2
    assert not spy.rig.pwm_bus.writes


# --- run -------------------------------------------------------------------------- #

RUN = ["run", str(GAIT), "--fake", "--cap", "0.3", "--rest-seconds", "0.1", "--no-guard"]


def test_a_walk_refuses_the_example_map(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code = lab.main([*RUN, "--robot", str(EXAMPLE), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "refusing to walk" in capsys.readouterr().err
    assert not spy.rig.pwm_bus.writes


def test_a_walk_refuses_one_unverified_joint(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    robot = tmp_path / "robot.json"
    fake_robot_map().with_joint(JointMap("R3_hip", "P3", 10, 1, verified=False)).save(robot)
    assert lab.main([*RUN, "--robot", str(robot), "--out", str(tmp_path)], scripted()) == 2
    assert "R3_hip" in capsys.readouterr().err


def test_a_walk_refuses_an_unverified_imu_on_a_gait_that_reads_it(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    robot = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(robot)
    assert lab.main([*RUN, "--robot", str(robot), "--out", str(tmp_path)], scripted()) == 2
    assert "mount is unverified" in capsys.readouterr().err


def test_a_walk_runs_and_stops_on_the_cap(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code, out = run_tool(RUN, scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "stopped: run_cap" in out
    assert spy.rig.pwm["P3"].asleep
    assert len(list(csv.DictReader(next(tmp_path.glob("run-2*.csv")).open()))) == 15
    summary = json.loads(next(tmp_path.glob("run-*.summary.json")).read_text())
    assert summary["outputs_off"] is True


def test_a_walk_without_the_word_moves_nothing(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    assert lab.main([*RUN, "--out", str(tmp_path)], scripted("nope")) == 2
    assert not spy.rig.pwm_bus.writes


def test_a_soft_servo_gait_is_warned_about(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, out = run_tool(["run", str(SOFT), "--fake", "--cap", "0.1", "--rest-seconds", "0.1", "--no-guard"],
                         scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "soft" in out.lower()


def test_a_corrupt_gait_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(GAIT.read_text().replace('"control_dt": 0.02', '"control_dt": 0.04'))
    assert lab.main(["run", str(bad), "--fake", "--no-guard", "--out", str(tmp_path)], scripted()) == 2
    assert "checksum" in capsys.readouterr().err


def test_the_whole_program_through_stdin_with_the_guard(tmp_path: Path) -> None:
    """The command line as the lab will type it, in a subprocess, with the real go word."""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "bridge.lab", "run", str(NETWORK), "--fake", "--cap", "0.4", "--rest-seconds", "0.1",
         "--out", str(tmp_path)],
        input="MOVE\nGO\n", capture_output=True, text=True, cwd=ROOT, timeout=120, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "stopped: run_cap" in done.stdout
    assert len(list(csv.DictReader(next(tmp_path.glob("run-2*.csv")).open()))) == 20


def test_a_real_sigterm_to_the_program_stops_it(tmp_path: Path) -> None:
    import signal  # noqa: PLC0415
    import time  # noqa: PLC0415

    process = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "bridge.lab", "run", str(GAIT), "--fake", "--cap", "20", "--rest-seconds", "0.1",
         "--no-guard", "--out", str(tmp_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT,
    )
    process.stdin.write("MOVE\n")
    process.stdin.flush()
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline and not list(tmp_path.glob("run-2*.csv")):
        time.sleep(0.05)
    process.stdin.write("GO\n")
    process.stdin.flush()
    time.sleep(6.0)  # the IMU's 1 s settle, the 1.2 s stagger, the rest average, then ticks
    process.send_signal(signal.SIGTERM)
    out, _ = process.communicate(timeout=20)
    assert process.returncode == 1, out
    assert "stopped: sigterm" in out
    summary = json.loads(next(tmp_path.glob("run-*.summary.json")).read_text())
    assert summary["outputs_off"] is True
    assert summary["ticks"] > 0, "the walk itself must have been running when the signal came"


def test_fake_map_is_only_built_in_memory_under_fake(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Off the Pi and without --fake a walk reads robot.json, and has no fake to fall back on."""
    missing = tmp_path / "absent.json"
    code = lab.main(["run", str(GAIT), "--robot", str(missing), "--no-guard", "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "absent.json" in capsys.readouterr().err


def test_a_real_run_off_the_pi_fails_cleanly_for_lack_of_smbus2(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code = lab.main(["check", "--robot", str(EXAMPLE), "--seconds", "0.1", "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "smbus2" in capsys.readouterr().err


def test_stop_asks_nothing_and_turns_everything_off(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code, out = run_tool(["stop", "--fake"], scripted(), tmp_path, capsys)
    assert code == 0
    assert "chips asleep" in out
    assert [d for _, d in spy.rig.pwm_bus.writes] == [bytes([0x01, 0x14]), bytes([0xFB, 0x10]), bytes([0xFD, 0x00]), bytes([0x00, 0x30])]


def test_a_guard_with_a_relative_path_still_finds_its_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bridge.safety import GuardClient  # noqa: PLC0415

    monkeypatch.chdir(tmp_path)
    guard = GuardClient(Path("robot.json"), fake_record=Path("record.txt"))
    assert guard.robot_file == tmp_path.resolve() / "robot.json"
    assert guard.fake_record == tmp_path.resolve() / "record.txt"


# --- the Pi's files ------------------------------------------------------------------- #

def pi_paths() -> list[Path]:
    return [ROOT / "bridge" / name for name in PI_FILES]


def test_the_pi_files_are_the_whole_package_except_mac_tools() -> None:
    assert {p.name for p in (ROOT / "bridge").glob("*.py")} - set(PI_FILES) == {"dryrun.py", "export.py"}


@pytest.mark.parametrize("name", PI_FILES)
def test_pi_files_parse_as_python_3_11(name: str) -> None:
    ast.parse((ROOT / "bridge" / name).read_text(), feature_version=(3, 11))


def test_no_312_only_syntax_by_a_3_11_rule_of_thumb() -> None:
    """Things 3.11 cannot parse that ``feature_version`` may let through."""
    for path in pi_paths():
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            assert type(node).__name__ not in {"TypeAlias", "TypeVarTuple", "ParamSpec"}, path
            if isinstance(node, ast.ClassDef | ast.FunctionDef):
                assert not getattr(node, "type_params", []), path


@pytest.mark.parametrize("name", PI_FILES)
def test_f_strings_do_not_reuse_their_quote(name: str) -> None:
    """3.11 refuses f"{a["b"]}". Stage 1's tokenizer check, on every Pi file."""
    source = (ROOT / "bridge" / name).read_text()
    lines = source.splitlines()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.JoinedStr) or node.lineno != node.end_lineno:
            continue
        text = lines[node.lineno - 1][node.col_offset:node.end_col_offset]
        head = text.lstrip("rfbuRFBU")
        if not head or head[0] not in "\"'":
            continue
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                inner = lines[value.lineno - 1][value.col_offset:value.end_col_offset]
                assert head[0] not in inner, f"{name}:{node.lineno}: {text}"
                assert "\\" not in inner, f"{name}:{node.lineno}: {text}"


def test_pi_files_import_only_the_standard_library_numpy_and_lazily_the_drivers() -> None:
    allowed = set(sys.stdlib_module_names) | {"numpy", "bridge"}
    for path in pi_paths():
        tree = ast.parse(path.read_text())
        toplevel = {id(node) for node in tree.body}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots = {(node.module or "").split(".")[0]}
            else:
                continue
            for root in roots:
                if root in LAZY:
                    assert id(node) not in toplevel, f"{path.name} imports {root} at the top"
                else:
                    assert root in allowed, f"{path.name} imports {root}"


def test_pi_files_import_with_the_big_modules_blocked(tmp_path: Path) -> None:
    code = textwrap.dedent(f"""
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in {BLOCKED!r}:
                    raise ImportError("blocked: " + name)
        sys.meta_path.insert(0, Block())
        sys.path.insert(0, {str(ROOT)!r})
        import numpy
        import bridge.gait, bridge.mapping, bridge.imu, bridge.hardware, bridge.safety
        import bridge.loop, bridge.fake_hw, bridge.lab, bridge.stop
        for name in {BLOCKED!r}:
            assert name not in sys.modules, name
        sys.argv = ["lab", "check", "--fake", "--seconds", "0.1", "--out", {str(tmp_path)!r}]
        code = bridge.lab.main()
        for name in {BLOCKED!r}:
            assert name not in sys.modules, name
        sys.exit(code)
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, timeout=120, check=False)  # noqa: S603
    assert done.returncode == 0, done.stdout + done.stderr


# --- imu: a mount merely on the right side of 90 deg must fail ----------------------------- #

def turned(axis: str, degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def with_true_mount(monkeypatch: pytest.MonkeyPatch, mount: np.ndarray) -> None:
    real_scene = lab.FakeScene
    monkeypatch.setattr(lab, "FakeScene", lambda: real_scene(mount))


@pytest.mark.parametrize(("axis", "degrees"), [("z", 20), ("z", 30), ("z", 45), ("z", 60), ("z", 70), ("z", 80),
                                               ("z", -20), ("x", 20), ("x", 45), ("y", 20), ("y", 45)])
def test_imu_fails_a_rotated_mount_and_cannot_verify_it(axis: str, degrees: float, tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    with_true_mount(monkeypatch, turned(axis, degrees))
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS, "n"), tmp_path, capsys)
    assert code == 1, out
    assert "AN IMU CHECK FAILED" in out
    assert "ALL SIGNS" not in out
    assert not RobotMap.load(target).imu.verified


def test_imu_lets_a_small_real_error_through(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    with_true_mount(monkeypatch, turned("z", 5) @ turned("x", 3))
    code, out = run_tool(fake_args(), scripted(*IMU_ANSWERS, "n"), tmp_path, capsys)
    assert code == 0, out


def test_a_sloppy_lift_is_told_apart_from_a_wrong_mount_by_the_snap(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The file's mount is right, the lift went 12 deg sideways: it fails, and the tool does
    not rewrite a good mount."""
    monkeypatch.setitem(fake_hw._MOTIONS, "nose_up", (np.array([20.0, 12.0, 0.0]) / math.hypot(20.0, 12.0), math.radians(23.3)))  # noqa: SLF001
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS), tmp_path, capsys)
    assert code == 1
    assert "already in the file" in out
    assert "more cleanly" in out
    assert not RobotMap.load(target).imu.verified


def test_a_sloppy_lift_on_a_turned_mount_suggests_the_exact_mount(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    mount = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with_true_mount(monkeypatch, mount)
    monkeypatch.setitem(fake_hw._MOTIONS, "nose_up", (np.array([20.0, 12.0, 0.0]) / math.hypot(20.0, 12.0), math.radians(23.3)))  # noqa: SLF001
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS, "y"), tmp_path, capsys)
    assert code == 1
    assert "nearest right-angle mount" in out
    written = RobotMap.load(target).imu
    np.testing.assert_array_equal(written.matrix(), mount)
    assert not written.verified


def test_the_motion_verdict_arithmetic() -> None:
    good, _ = lab.imu_motion_verdict(np.array([0.35, 0.02, -0.01]), np.array([0.0, -0.34, -0.06]), 0, (1, -1.0), 0.1)
    assert good
    assert lab.off_axis_deg(np.array([1.0, 1.0, 0.0]), 0) == pytest.approx(45.0)
    assert lab.off_axis_deg(np.array([-1.0, 0.0, 0.0]), 0) == pytest.approx(180.0)
    bad_gyro, _ = lab.imu_motion_verdict(np.array([0.35, 0.13, 0.0]), np.array([0.0, -0.34, -0.06]), 0, (1, -1.0), 0.1)
    assert not bad_gyro
    bad_gravity, _ = lab.imu_motion_verdict(np.array([0.35, 0.0, 0.0]), np.array([0.13, -0.34, -0.06]), 0, (1, -1.0), 0.1)
    assert not bad_gravity
    small, _ = lab.imu_motion_verdict(np.array([0.05, 0.0, 0.0]), np.array([0.0, -0.34, 0.0]), 0, (1, -1.0), 0.1)
    assert not small
    turn, _ = lab.imu_motion_verdict(np.array([0.0, 0.0, 1.5]), np.zeros(3), 2, None, 0.5)
    assert turn


# --- sine: its gate and its pairing ------------------------------------------------------- #

def test_sine_refuses_a_guessed_channel_unless_told(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    code = lab.main([*SINE, "--robot", str(EXAMPLE), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "unverified" in capsys.readouterr().err
    assert not spy.rig.pwm_bus.writes
    code, out = run_tool([*SINE, "--robot", str(EXAMPLE), "--allow-unverified"], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "the joint itself" in out


def first_order_servo_logs(hz: float = 2.0, dt: float = 0.02, tau: float = 0.08) -> tuple[np.ndarray, ...]:
    times = np.arange(0.0, 12.0, dt)
    command = 0.5 * np.sin(2 * np.pi * hz * times)
    follow = 1.0 - math.exp(-dt / tau)
    after = np.zeros_like(times)
    q = 0.0
    for k, value in enumerate(command):
        q += follow * (value - q)
        after[k] = q
    # The robot's potentiometer read comes right after the send: the angle of the tick before.
    read = np.concatenate([[0.0], after[:-1]])
    return times, command, after, read


def test_the_robots_log_read_through_the_pairing_is_the_prediction_scripts_number() -> None:
    times, command, after, read = first_order_servo_logs()
    script = lab.sine_gain_lag(times[:-1], command[:-1], after[:-1], 2.0)
    robot = lab.sine_gain_lag(*lab.to_prediction_pairing(times, command, read), 2.0)
    assert robot == pytest.approx(script, abs=1e-9)
    gain, lag = lab.sine_gain_lag(times, command, read, 2.0)
    assert lag == pytest.approx(script[1] + 20.0, abs=0.1), "unpaired it reads one tick high"
    assert gain == pytest.approx(script[0], abs=1e-3)


def test_the_sine_table_uses_the_pairing_and_says_so(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = lab.to_prediction_pairing
    monkeypatch.setattr(lab, "to_prediction_pairing", lambda *a: (calls.append(1), real(*a))[1])
    code, out = run_tool(["sine", "--fake", "--fake-pots", "--segment-seconds", "2.5"], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert len(calls) == 4
    assert "the predictions' pairing" in out


# --- scale ------------------------------------------------------------------------------ #

SCALE = ["scale", "--fake", "--joint", "L2_knee"]


def fast_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab, "SCALE_RAMP_DEG_S", 300.0)


def test_scale_reports_real_degrees_per_commanded_degree(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_scale(monkeypatch)
    spy = Spy(monkeypatch)
    code, out = run_tool(SCALE, scripted("MOVE", "not a number", "120", "60.5"), tmp_path, capsys)
    assert code == 0, out
    assert "0.992 real degrees" in out
    assert "PASS" in out
    assert "is not a number" in out
    assert spy.rig.pwm["P3"].asleep
    assert not spy.rig.pwm["P3"].any_pulses()
    channel = JOINT_NAMES.index("L2_knee")
    bursts = [d for a, d in spy.rig.pwm_bus.writes if a == 0x40 and d[0] == 0x06 + 4 * channel]
    tick = 1e6 / 50 / 4095
    widths = [(4095 - (d[3] | d[4] << 8)) * tick for d in bursts]
    assert max(widths) == pytest.approx(1500.0 + 2000.0 * 30.0 / 180.0, abs=2 * tick)
    assert min(widths) == pytest.approx(1500.0 - 2000.0 * 30.0 / 180.0, abs=2 * tick)
    assert np.abs(np.diff(widths)).max() < 2000.0 * 10.0 / 180.0, "ramped, not jumped"
    assert list(tmp_path.glob("scale-*.csv"))


def test_scale_says_off_when_it_is_off(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_scale(monkeypatch)
    code, out = run_tool(SCALE, scripted("MOVE", "122", "58"), tmp_path, capsys)
    assert code == 1
    assert "1.067 real degrees" in out
    assert "OFF" in out


def test_scale_refuses_a_guess_and_limits_too_narrow(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code = lab.main([*SCALE, "--robot", str(EXAMPLE), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "unverified" in capsys.readouterr().err
    joints = {n: JointMap(n, "P3", c, 1, 0.0, 80.0, 100.0, verified=True) for c, n in enumerate(JOINT_NAMES)}
    narrow = tmp_path / "narrow.json"
    RobotMap(joints).save(narrow)
    code = lab.main([*SCALE, "--robot", str(narrow), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "--degrees" in capsys.readouterr().err


# --- identify: the README's flow, and typing errors ------------------------------------- #

def test_identify_on_the_example_copy_replaces_a_guess_on_the_same_channel(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    target = tmp_path / "robot.json"
    target.write_text(EXAMPLE.read_text())
    assert RobotMap.load(target).joints["L2_hip"].channel == 3
    code, out = run_tool(["identify", "--fake", "--robot", str(target), "--channels", "3"],
                         scripted(*identify_answers("R1_knee")), tmp_path, capsys)
    assert code == 0, out
    assert "L2_hip's guess" in out
    robot = RobotMap.load(target)
    assert robot.joints["R1_knee"].channel == 3
    assert robot.joints["R1_knee"].verified
    assert "L2_hip" not in robot.joints
    assert robot.joints["L1_hip"].channel == 1, "the other guesses stay"


def test_identify_will_not_overwrite_a_verified_channel_and_goes_on(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    target = tmp_path / "robot.json"
    RobotMap({"L2_hip": JointMap("L2_hip", "P3", 3, 1, verified=True)}).save(target)
    code, out = run_tool(["identify", "--fake", "--robot", str(target), "--channels", "3", "4"],
                         scripted("MOVE", "R1_knee", *identify_answers("R2_knee")), tmp_path, capsys)
    assert code == 0, out
    assert "VERIFIED" in out
    robot = RobotMap.load(target)
    assert robot.joints["L2_hip"].channel == 3
    assert "R1_knee" not in robot.joints
    assert robot.joints["R2_knee"].channel == 4


def test_identify_caps_each_trim_step_and_survives_typing_errors(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    spy = Spy(monkeypatch)
    target = tmp_path / "robot.json"
    RobotMap({}).save(target)
    answers = ["MOVE", "L1_hip", "x", "y", "40", "nan", "four", "4", "", "abc", "160", "95", "20", "20", "160"]
    code, out = run_tool(["identify", "--fake", "--robot", str(target), "--channels", "0"], scripted(*answers), tmp_path, capsys)
    assert code == 0, out
    joint = RobotMap.load(target).joints["L1_hip"]
    assert (joint.trim_deg, joint.min_deg, joint.max_deg, joint.verified) == (4.0, 20.0, 160.0, True)
    assert "in one go" in out
    tick = 1e6 / 50 / 4095
    pulses = [(4095 - (d[3] | d[4] << 8)) * tick for a, d in spy.rig.pwm_bus.writes if a == 0x40 and d[0] == 0x06 and d[2] == 0 and d[1] == 0]
    assert max(pulses) < 1500.0 + 2000.0 * 10.0 / 180.0, "typing 40 moved nothing"


def test_identify_refuses_a_channel_the_chip_does_not_have(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    spy = Spy(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        lab.main(["identify", "--fake", "--channels", "61", "--out", str(tmp_path)], scripted())
    assert stop.value.code == 2
    assert "61" in capsys.readouterr().err
    assert not spy.rigs


def test_identify_says_what_to_try_when_nothing_moves(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    fast_identify(monkeypatch)
    code, out = run_tool(["identify", "--fake", "--channels", "0", "1"], scripted("MOVE", "none", "MOVE", "none"), tmp_path, capsys)
    assert code == 0
    assert "expander_init" in out
    assert "Whatever `check` said" in out


# --- stop: from anywhere, any time ---------------------------------------------------------- #

def awake_rig(*boards: str, invrt: bool = True) -> FakeRig:
    rig = FakeRig(boards=boards or ("P3",))
    for device in rig.pwm.values():
        device.regs[0x00] = 0x20
        device.regs[0x01] = 0x14 if invrt else 0x04
        for channel in range(16):
            device.regs[0x06 + 4 * channel:0x06 + 4 * channel + 4] = bytes([0, 0, 0x33, 0x01])
    return rig


def real_stop(rig: FakeRig | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *argv: str, closed: dict | None = None) -> int:
    """`lab stop` without --fake, on this rig's buses, in a folder of its own."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lab, "open_pwm_buses", lambda _robot: ({} if rig is None else rig.buses, closed or {}))
    return lab.main(["stop", *argv], scripted())


@pytest.mark.parametrize("text", ['{"joints": {"L1_hip": {"board": "P3", "chan', '{"boards": []}', '{"imu": "x"}',
                                  '{"joints": {"L1_hip": {"board": [], "channel": 0, "sign": 1}}}', "[]"])
def test_stop_works_with_a_broken_robot_file(text: str, tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "robot.json").write_text(text)
    rig = awake_rig()
    assert real_stop(rig, monkeypatch, tmp_path) == 0
    out = capsys.readouterr().out
    assert "cannot be used" in out
    assert "chips asleep on P3" in out
    assert rig.pwm["P3"].asleep
    assert not rig.pwm["P3"].any_pulses()


def test_stop_without_a_robot_file(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = awake_rig()
    assert real_stop(rig, monkeypatch, tmp_path) == 0
    out = capsys.readouterr().out
    assert "chips asleep on P3" in out
    assert "No answer from P4" in out
    assert "NOT stopped" in out
    assert rig.pwm["P3"].asleep


def test_stop_on_a_dead_bus_shouts_and_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = awake_rig()
    rig.pwm_bus.fail_all_writes = True
    assert real_stop(rig, monkeypatch, tmp_path) == 3
    out = capsys.readouterr().out
    assert "CUT THE POWER" in out
    assert "chips asleep" not in out
    assert rig.pwm["P3"].any_pulses()


def test_stop_when_the_bus_will_not_open_shouts_and_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    assert real_stop(None, monkeypatch, tmp_path, closed={1: "FileNotFoundError"}) == 3
    out = capsys.readouterr().out
    assert "does not open" in out
    assert "CUT THE POWER" in out


def test_stop_does_not_touch_the_imu_bus(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real open_pwm_buses: bus 5 raising would have stopped the stop."""
    rig = awake_rig()

    def smbus(number: int) -> object:
        if number != 1:
            raise FileNotFoundError(2, f"/dev/i2c-{number}")
        return rig.pwm_bus

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bridge.hardware.Smbus2Bus", smbus)
    assert lab.main(["stop"], scripted()) == 0
    assert rig.pwm["P3"].asleep
    assert "chips asleep" in capsys.readouterr().out


def test_stop_ends_with_a_low_line_on_a_chip_without_invrt(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = awake_rig(invrt=False)
    assert real_stop(rig, monkeypatch, tmp_path) == 0
    capsys.readouterr()
    assert {rig.pwm["P3"].pin_constant(c) for c in range(16)} == {"low"}


def test_stop_on_a_mapped_board_that_does_not_answer_is_a_failure(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    RobotMap({"L1_hip": JointMap("L1_hip", "P4", 0, 1)}).save(tmp_path / "robot.json")
    assert real_stop(awake_rig(), monkeypatch, tmp_path) == 3
    assert "CUT THE POWER" in capsys.readouterr().out


def test_check_on_a_dead_bus_without_a_map_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    real = lab.FakeRig

    def dead(*args, **kwargs) -> FakeRig:  # noqa: ANN002, ANN003
        rig = real(*args, **kwargs)
        rig.pwm_bus.fail_all_writes = True
        return rig

    monkeypatch.setattr(lab, "FakeRig", dead)
    empty = tmp_path / "empty.json"
    RobotMap({}).save(empty)
    with pytest.raises(OSError):  # noqa: PT011 - the timing loop's write; its finally ran the stop
        lab.tool_check(lab._parser().parse_args(["check", "--fake", "--seconds", "0.1", "--robot", str(empty), "--out", str(tmp_path)]), scripted())  # noqa: SLF001
    assert "CUT THE POWER" in capsys.readouterr().out


# --- another program on the bus ---------------------------------------------------------- #

@pytest.mark.parametrize("tool", [["check"], ["identify"], ["imu"], ["scale"], ["sine"], ["stand"], ["run", str(GAIT)]])
def test_every_tool_but_stop_refuses_another_program_on_the_bus(tool: list[str], tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab, "other_bus_users", lambda _buses: ["4242: python3 lab_demo.py (has /dev/i2c-1 open)"])
    code = lab.main([*tool, "--robot", str(EXAMPLE), "--out", str(tmp_path)], scripted())
    assert code == 2
    err = capsys.readouterr().err
    assert "another program" in err
    assert "lab_demo.py" in err


def test_a_knowing_flag_goes_past_the_bus_users_and_stop_never_looks(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lab, "other_bus_users", lambda _buses: ["4242: python3 lab_demo.py"])
    code = lab.main(["check", "--robot", str(EXAMPLE), "--ignore-bus-users", "--seconds", "0.1", "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "smbus2" in capsys.readouterr().err  # past the check, and off the Pi
    rig = awake_rig()
    assert real_stop(rig, monkeypatch, tmp_path) == 0
    assert rig.pwm["P3"].asleep


def test_imu_says_when_the_rest_reading_is_far_from_z(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rest alone, with the right mount: told level, standing 20 deg off."""
    real_scene = lab.FakeScene

    def tilted() -> fake_hw.FakeScene:
        scene = real_scene()
        scene.gravity_body = turned("y", 20.0).T @ np.array([0.0, 0.0, -1.0])
        return scene

    monkeypatch.setattr(lab, "FakeScene", tilted)
    code, out = run_tool(fake_args(), scripted(*IMU_ANSWERS, "n"), tmp_path, capsys)
    assert code == 1
    assert "20.0 deg from z" in out
    assert "FAIL: the mount is wrong or the core is not level" in out


def test_no_mount_is_suggested_from_poses_far_from_any_right_angle(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """45 deg off every right angle: a snap there would write a confident wrong mount."""
    with_true_mount(monkeypatch, turned("z", 45))
    target = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(target)
    before = target.read_text()
    code, out = run_tool([*fake_args(), "--robot", str(target)], scripted(*IMU_ANSWERS), tmp_path, capsys)
    assert code == 1
    assert "no mount suggestion" in out
    assert "suggest body_from_chip" not in out
    assert target.read_text() == before


def test_a_snap_never_answers_with_a_mirror() -> None:
    """``mapping`` would refuse one, but only later; the estimate of two poses is a proper rotation
    anyway (``right = forward x up``), so this pins the function, not a path the lab can reach."""
    mount, _ = snap_mount(np.diag([1.0, 1.0, -1.0]))
    assert np.linalg.det(mount) > 0


# --- a tilt stop rests on a checked mount -------------------------------------------------- #

class NoImuGaitSource(lab.GaitSource):
    def __init__(self, gait) -> None:  # noqa: ANN001
        super().__init__(gait)
        self.needs_imu = False


def test_the_tilt_stop_is_only_armed_on_a_verified_imu(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong mount would read a level robot as tilted and stop the walk, or never stop it."""
    monkeypatch.setattr(lab, "GaitSource", NoImuGaitSource)
    robot = tmp_path / "robot.json"
    fake_robot_map().with_imu(verified=False).save(robot)
    code, out = run_tool([*RUN, "--robot", str(robot)], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "tilt stop: off" in out
    code, out = run_tool(RUN, scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "tilt stop: 60 deg" in out


# --- the stop command, from a fresh terminal ----------------------------------------------- #

def no_python_path() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}


def test_the_stop_script_works_from_any_folder(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "bridge" / "stop.py"), "--fake"],
        capture_output=True, text=True, cwd=tmp_path, env=no_python_path(), timeout=120, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "chips asleep" in done.stdout


def test_the_bare_module_form_really_does_not_work_elsewhere_so_the_docs_must_not_say_it(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "bridge.lab", "stop", "--fake"],
        capture_output=True, text=True, cwd=tmp_path, env=no_python_path(), timeout=120, check=False,
    )
    assert done.returncode != 0
    assert "No module named" in done.stderr
    readme = (ROOT / "bridge" / "README.md").read_text()
    assert "python3 ~/bridge_run/bridge/stop.py" in readme
    assert "cd ~/bridge_run && python3 -m bridge.lab stop" in readme
    assert "from anywhere" not in lab.__doc__.split("stop.py")[0]
    assert "stop.py" in lab.__doc__


def test_every_motion_tool_names_the_stop_script(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert str(ROOT / "bridge" / "stop.py").split("/")[-1] in lab.POWER_CUT
    code, out = run_tool(RUN, scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "second terminal" in out
    assert "stop.py" in out


def copied_package(tmp_path: Path) -> Path:
    root = tmp_path / "bridge_run"
    shutil.copytree(ROOT / "bridge", root / "bridge", ignore=shutil.ignore_patterns("__pycache__"))
    return root


def test_the_stop_script_reads_the_robot_file_beside_the_package(tmp_path: Path) -> None:
    """From another folder it must still find robot.json, or it would stop the default boards
    only. Off the Pi the bus does not open, so this ends in the failure the map makes loud."""
    root = copied_package(tmp_path)
    RobotMap({"L1_hip": JointMap("L1_hip", "P4", 0, 1)}).save(root / "robot.json")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(root / "bridge" / "stop.py")],
        capture_output=True, text=True, cwd=elsewhere, env=no_python_path(), timeout=120, check=False,
    )
    assert done.returncode == 3, done.stdout + done.stderr
    assert "no robot.json" not in done.stdout
    assert "P4: no I2C bus" in done.stdout
    assert "CUT THE POWER" in done.stdout


def test_a_stop_script_that_cannot_import_its_package_says_cut_the_power(tmp_path: Path) -> None:
    (tmp_path / "bridge_run" / "bridge").mkdir(parents=True)
    shutil.copy(ROOT / "bridge" / "stop.py", tmp_path / "bridge_run" / "bridge" / "stop.py")
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(tmp_path / "bridge_run" / "bridge" / "stop.py")],
        capture_output=True, text=True, cwd=tmp_path, env=no_python_path(), timeout=120, check=False,
    )
    assert done.returncode == 3, done.stdout + done.stderr
    assert "CUT THE POWER" in done.stdout


def test_a_stop_that_breaks_before_it_writes_says_cut_the_power(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        msg = "nothing works"
        raise RuntimeError(msg)

    monkeypatch.setattr(lab, "RobotHardware", broken)
    code, out = run_tool(["stop", "--fake"], scripted(), tmp_path, capsys)
    assert code == 3
    assert "CUT THE POWER" in out


# --- a failed stop is exit code 3, however the tool ended ------------------------------------- #

def dead_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    real = lab.FakeRig

    def dead(*args, **kwargs) -> FakeRig:  # noqa: ANN002, ANN003
        rig = real(*args, **kwargs)
        rig.pwm_bus.fail_all_writes = True
        return rig

    monkeypatch.setattr(lab, "FakeRig", dead)


@pytest.mark.parametrize(("argv", "answers"), [
    (["imu", "--fake", "--rest-seconds", "0.2"], ()),
    (["identify", "--fake", "--channels", "0"], ()),
    (["check", "--fake", "--seconds", "0.1"], ()),
    (["scale", "--fake"], ("MOVE",)),
], ids=["imu", "identify", "check", "scale"])
def test_an_exception_after_a_failed_stop_still_exits_3(argv: list[str], answers: tuple[str, ...], tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    dead_writes(monkeypatch)
    code = lab.main([*argv, "--out", str(tmp_path)], scripted(*answers))
    captured = capsys.readouterr()
    assert code == 3
    assert "CUT THE POWER" in captured.out
    assert "CUT THE POWER" in captured.out.strip().splitlines()[-1], "the last thing the person reads"


def test_imu_that_ends_normally_after_a_failed_stop_exits_3(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = Spy(monkeypatch)
    answers = list(IMU_ANSWERS)

    def ask(_prompt: str) -> str:
        if not answers:
            pytest.fail(f"asked too much: {_prompt!r}")
        if len(answers) == 1:
            spy.rig.pwm_bus.fail_all_writes = True
        return answers.pop(0)

    code = lab.main([*fake_args(), "--out", str(tmp_path)], Console(ask=ask))
    if code != 3:
        pytest.fail(f"exit {code}: {capsys.readouterr().out}")
    assert "CUT THE POWER" in capsys.readouterr().out


def test_an_unexpected_exception_after_a_good_stop_is_exit_1_and_shows_the_traceback(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_rig: object, _seconds: float) -> None:
        raise IndexError("a bug")  # noqa: EM101

    monkeypatch.setattr(lab, "_timing_loop", broken)
    code = lab.main(["check", "--fake", "--seconds", "0.1", "--out", str(tmp_path)], scripted())
    captured = capsys.readouterr()
    assert code == 1
    assert "IndexError" in captured.err
    assert "CUT THE POWER" not in captured.out


def test_a_good_stop_changes_no_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code, out = run_tool(["check", "--fake", "--seconds", "0.1"], scripted(), tmp_path, capsys)
    assert code == 0
    assert "CUT THE POWER" not in out


# --- a robot file that has taken a board out ---------------------------------------------------- #

def one_board_at_0x40_called_p4(tmp_path: Path) -> Path:
    path = tmp_path / "robot.json"
    path.write_text(json.dumps({"boards": {"P3": None, "P4": {"pwm_address": 0x40, "expander_address": 0x20}}}))
    return path


def test_check_times_the_loop_on_the_board_that_is_left(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = one_board_at_0x40_called_p4(tmp_path)
    code, out = run_tool(["check", "--fake", "--seconds", "0.1", "--robot", str(path)], scripted(), tmp_path, capsys)
    assert code == 0, out
    assert "P4: PCA9685" in out
    assert "P3:" not in out


def test_identify_names_the_boards_when_its_board_was_taken_out(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = one_board_at_0x40_called_p4(tmp_path)
    code = lab.main(["identify", "--fake", "--robot", str(path), "--out", str(tmp_path)], scripted())
    assert code == 2
    assert "unknown board P3, known: P4" in capsys.readouterr().err


def test_stop_only_writes_to_the_boards_of_the_file(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "robot.json").write_text(json.dumps({"boards": {"P4": None}}))
    rig = awake_rig()
    assert real_stop(rig, monkeypatch, tmp_path) == 0
    out = capsys.readouterr().out
    assert "chips asleep on P3" in out
    assert "No answer" not in out
    assert rig.pwm["P3"].asleep


# --- a bad value is found before anything can frighten anybody --------------------------------- #

@pytest.mark.parametrize(("flag", "word"), [("--cap", "cap_seconds"), ("--max-hold-seconds", "max_hold_seconds")])
def test_a_bad_setting_is_refused_before_the_guard_and_before_the_word(flag: str, word: str, tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_guard(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the guard was started for a run that cannot start")

    monkeypatch.setattr(lab, "GuardClient", no_guard)
    code = lab.main(["run", str(GAIT), "--fake", flag, "0", "--out", str(tmp_path)], scripted())
    assert code == 2
    assert word in capsys.readouterr().err


def test_a_bad_setting_does_not_make_the_guard_shout(tmp_path: Path) -> None:
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "bridge.lab", "run", str(GAIT), "--fake", "--cap", "0", "--out", str(tmp_path)],
        input="MOVE\n", capture_output=True, text=True, cwd=ROOT, timeout=120, check=False,
    )
    assert done.returncode == 2, done.stdout + done.stderr
    assert "cap_seconds" in done.stderr
    assert "guard:" not in done.stderr
    assert "CUT THE POWER" not in done.stderr + done.stdout


# --- the sine table, on whatever the log holds -------------------------------------------------- #

def sine_rows(times: np.ndarray, blank: set[int] = frozenset()) -> list[dict[str, str]]:
    rows = []
    for k, t in enumerate(times):
        rows.append({"t_s": f"{t:.4f}", "cmd_L2_hip": f"{0.5 * math.sin(2 * math.pi * 0.8 * t):.5f}", "cmd_L2_knee": "0.0",
                     "pot_L2_hip": "" if k in blank else f"{(90.0 + 15.3 + 28.6 * math.sin(2 * math.pi * 0.8 * t)) / 68.5:.4f}",
                     "pot_L2_knee": ""})
    return rows


def sine_table(rows: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> str:
    monkeypatch.setattr(lab, "_read_log", lambda _path: rows)
    lab._print_sine_table(fake_robot_map(), Path("unused.csv"), 12.0)  # noqa: SLF001
    return capsys.readouterr().out


def first_window_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("L2_hip 0.8 Hz"))


def test_a_window_with_one_row_leaves_the_table_whole(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    out = sine_table(sine_rows(np.array([0.1])), monkeypatch, capsys)
    assert "cut short" in first_window_line(out)
    assert "t63" in out


def test_a_window_under_one_cycle_is_no_result(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    out = sine_table(sine_rows(np.arange(0.0, 0.6, 0.02)), monkeypatch, capsys)
    assert "cut short" in first_window_line(out)


def test_a_window_nobody_reached_says_so(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    out = sine_table([], monkeypatch, capsys)
    assert "not reached" in first_window_line(out)


def test_a_failed_potentiometer_read_in_mid_window_loses_one_pair_not_the_table(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    out = sine_table(sine_rows(np.arange(0.0, 12.0, 0.02), blank={40, 41, 300, 500}), monkeypatch, capsys)
    assert " ms" in first_window_line(out)
    assert "nan" not in first_window_line(out)


def test_a_table_that_breaks_does_not_change_how_the_stop_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise IndexError("a bug in the table")  # noqa: EM101

    monkeypatch.setattr(lab, "_print_sine_table", broken)
    code, out = run_tool([*SINE], scripted("MOVE"), tmp_path, capsys)
    assert code == 0, out
    assert "the table could not be made" in out
    assert "a bug in the table" in out
