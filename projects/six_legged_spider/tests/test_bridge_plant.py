"""The loop on fake chips with HexapodSim as the plant: pulse widths decoded back to joint
targets. It proves the mapping and the loop end to end in simulation, not on a robot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bridge import dryrun
from bridge.gait import JOINT_NAMES, NUM_JOINTS, load_gait
from bridge.hardware import HardwareError
from bridge.imu import ImuConverter
from bridge.loop import ControlLoop, TickLog
from bridge.mapping import JointMap, RobotMap

ROOT = Path(__file__).resolve().parents[1]
BRING_UP = ROOT / "gaits" / "speed-geared-steer2.json"
NETWORK = ROOT / "gaits" / "race-ds-legs.json"
MOUNT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
YAWED = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
RNG_SIGNS = np.array([1, -1, -1, 1, 1, 1, -1, -1, 1, -1, 1, -1])
RNG_TRIMS = np.array([3.5, -7.25, 0.0, 12.0, -1.0, 2.0, 5.5, -3.0, 0.25, 9.0, -11.0, 4.0])


def test_the_bring_up_cpg_walks_the_race_through_the_loop_close_to_the_dry_run() -> None:
    report, plant = dryrun.loop_run(BRING_UP, "race", duration=15.0)
    assert not report.result.failed
    assert report.result.time_to_3m == pytest.approx(report.exact.time_to_3m, abs=0.4)
    assert report.result.forward == pytest.approx(report.exact.forward, rel=0.05)
    assert plant.loop.result.overruns == 0  # the simulator's clock: no real-time claim
    assert plant.loop.result.ticks == 750


def test_any_consistent_signs_trims_and_mount_give_the_same_walk() -> None:
    """The plant's servos have the same random signs and trims the map says: the wiring
    disappears, within the PWM's quantisation. The walk is chaotic: a loop run differs from the
    training rollout by up to 0.48 s over 84 runs (31 Oct), and these two by 0.42 s, so 0.6 s."""
    plain, _ = dryrun.loop_run(BRING_UP, "race", duration=15.0)
    robot = dryrun.plant_map(body_from_chip=MOUNT, signs=RNG_SIGNS, trims=RNG_TRIMS)
    wired, _ = dryrun.loop_run(BRING_UP, "race", duration=15.0, robot=robot)
    assert wired.result.time_to_3m == pytest.approx(plain.result.time_to_3m, abs=0.6)
    assert wired.result.forward == pytest.approx(plain.result.forward, rel=0.05)


@pytest.mark.parametrize("joint", ["L1_hip", "R2_knee"])
def test_one_wrong_sign_in_the_map_shows_up(joint: str) -> None:
    """Map and servo disagree on one joint: that joint moves the wrong way."""
    report, plant = dryrun.loop_run(BRING_UP, "race", duration=15.0, physical=dryrun.plant_map(
        signs=np.array([-1 if name == joint else 1 for name in JOINT_NAMES])))
    i = JOINT_NAMES.index(joint)
    last = plant._plant_targets()  # noqa: SLF001
    assert last[i] == pytest.approx(-plant.sent[-1][i], abs=0.02)
    plain, _ = dryrun.loop_run(BRING_UP, "race", duration=15.0)
    assert (report.result.time_to_3m is None or report.result.failed
            or report.result.time_to_3m > plain.result.time_to_3m + 0.5
            or report.result.lane > plain.result.lane + 0.5)


def test_all_wrong_signs_do_not_walk_forward() -> None:
    report, _ = dryrun.loop_run(BRING_UP, "race", duration=15.0, physical=dryrun.plant_map(signs=-np.ones(NUM_JOINTS, dtype=int)))
    plain, _ = dryrun.loop_run(BRING_UP, "race", duration=15.0)
    assert report.result.failed or report.result.forward < 0.5 * plain.result.forward


def test_a_mount_with_z_sideways_is_refused_before_anything_moves() -> None:
    gait = load_gait(NETWORK)
    plant = dryrun.PlantController(gait, dryrun.plant_map(), true_mount=MOUNT)
    with pytest.raises(HardwareError, match="not up"):
        plant.reset()


def test_a_yawed_mount_gets_past_the_rest_check_and_shows_up_in_the_walk() -> None:
    """z is up, so nothing at rest can tell: only the guided tilts of `lab imu` can. Here
    x and y swap (review lever 6 measured 4/7 DNF for an IMU turned 90 degrees)."""
    good, _ = dryrun.loop_run(NETWORK, "race", duration=15.0)
    bad, _ = dryrun.loop_run(NETWORK, "race", duration=15.0, true_mount=YAWED)
    assert good.result.time_to_3m is not None
    assert (bad.result.time_to_3m is None or bad.result.failed
            or bad.result.time_to_3m > good.result.time_to_3m + 0.3
            or bad.result.lane > good.result.lane + 0.5)


def test_the_network_walks_through_the_loop() -> None:
    report, _ = dryrun.loop_run(NETWORK, "race", duration=15.0)
    assert not report.result.failed
    assert report.result.time_to_3m == pytest.approx(report.exact.time_to_3m, abs=1.0)


def test_the_loop_writes_the_same_log_under_the_plant(tmp_path: Path) -> None:
    log = TickLog(tmp_path / "plant.csv")
    report, plant = dryrun.loop_run(BRING_UP, "flat", duration=15.0, log=log)
    log.close()
    assert isinstance(plant.loop, ControlLoop)
    lines = (tmp_path / "plant.csv").read_text().splitlines()
    assert len(lines) == 751
    assert report.result.time_to_3m is not None


def test_pulses_decode_to_what_was_sent_within_the_pwm_step() -> None:
    _, plant = dryrun.loop_run(BRING_UP, "flat", duration=15.0)
    tick = np.radians(plant.rig.pwm["P3"].tick_us * 180.0 / 2000.0)
    errors = np.abs(plant._plant_targets() - plant.sent[-1])  # noqa: SLF001
    assert errors.max() <= tick
    joints = {"L1_hip": JointMap("L1_hip", "P3", 0, 1, verified=True)}
    assert RobotMap(joints).unverified() != []


def test_stored_gait_files_still_dry_run_exact_after_the_new_modes() -> None:
    report = dryrun.dry_run(load_gait(BRING_UP), "race", duration=15.0)
    assert report.exact


# --- the command line's exit code ------------------------------------------------------------ #

def run_result(time_to_3m: float | None = 3.1, forward: float = 30.0, *, failed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(time_to_3m=time_to_3m, forward=forward, failed=failed)


def raw(exact: SimpleNamespace, result: SimpleNamespace, **errors: float) -> dryrun.RawRun:
    return dryrun.RawRun("race", dryrun.NOMINAL, 15.0, "raw", "verified", exact, result, **errors)


@pytest.mark.parametrize(("result", "errors", "word"), [
    (run_result(5.02), {}, "3 m in"),
    (run_result(None), {}, "did not reach"),
    (run_result(failed=True), {}, "failed"),
    (run_result(forward=10.0), {}, "forward"),
    (run_result(), {"tilt_rms": 0.2}, "gravity"),
    (run_result(), {"gyro_rms": 1.08}, "gyro"),
    (run_result(), {"heading_max_error": 5.88}, "heading"),
])
def test_a_raw_or_loop_run_that_disagrees_has_a_reason(result: SimpleNamespace, errors: dict, word: str) -> None:
    problems = raw(run_result(), result, **errors).problems()
    assert len(problems) == 1
    assert word in problems[0]


def test_every_run_of_the_reviews_table_would_still_agree() -> None:
    """The worst of 84 runs, one number at a time; 3.5 s against 3.08 s = 14 %."""
    worst = raw(run_result(3.08, 30.0), run_result(3.52, 25.2), tilt_rms=0.05, gyro_rms=0.016, heading_max_error=0.12)
    assert worst.problems() == []
    assert raw(run_result(None), run_result(None)).problems() == [], "both DNF: they agree"
    assert raw(run_result(None), run_result(3.0)).problems() == []


def test_the_command_line_fails_a_raw_run_with_a_sign_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    argv = [str(NETWORK), "--terrain", "race", "--mode", "raw", "--duration", "15"]
    assert dryrun.main(argv) == 0
    assert "AGREES" in capsys.readouterr().out
    real = ImuConverter.convert
    monkeypatch.setattr(ImuConverter, "convert", lambda self, burst: (r := real(self, burst))._replace(gyro_rad_s=-r.gyro_rad_s))
    assert dryrun.main(argv) == 1
    assert "DOES NOT AGREE" in capsys.readouterr().out


def test_the_command_line_passes_a_good_loop_run(capsys: pytest.CaptureFixture) -> None:
    assert dryrun.main([str(BRING_UP), "--terrain", "race", "--mode", "loop", "--duration", "15"]) == 0
    assert "AGREES" in capsys.readouterr().out


def test_a_loop_run_compares_the_filter_with_the_truth() -> None:
    report, plant = dryrun.loop_run(NETWORK, "race", duration=15.0)
    assert plant.loop.result.ticks == 750
    assert len(plant.errors) == 750
    assert 0.0 < report.tilt_rms <= report.tilt_max
    assert 0.0 < report.gyro_rms <= report.gyro_max
    assert report.heading_max_error > 0.0
    assert report.problems() == []


def test_a_loop_run_with_one_flipped_gyro_axis_does_not_agree(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """Time and distance alone let this through: 3 m in 3.74 s against 3.06 s is inside the limit."""
    real = ImuConverter.convert

    def flip_z(self: ImuConverter, burst: bytes):  # noqa: ANN202
        reading = real(self, burst)
        return reading._replace(gyro_rad_s=reading.gyro_rad_s * np.array([1.0, 1.0, -1.0]))

    monkeypatch.setattr(ImuConverter, "convert", flip_z)
    assert dryrun.main([str(NETWORK), "--terrain", "race", "--mode", "loop", "--duration", "15"]) == 1
    out = capsys.readouterr().out
    assert "DOES NOT AGREE" in out
    assert "gyro error" in out


def test_a_yawed_mount_shows_up_in_the_sensor_errors_whatever_the_walk_does() -> None:
    report, _ = dryrun.loop_run(NETWORK, "race", duration=15.0, true_mount=YAWED)
    assert any("gyro" in problem or "gravity" in problem for problem in report.problems())


def test_the_plant_starts_through_the_robots_own_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plant goes through ``ControlLoop.start``: the robot's start, not a copy of it."""
    calls = []
    real = ControlLoop.start
    monkeypatch.setattr(ControlLoop, "start", lambda self, go: (calls.append(go), real(self, go))[1])
    plant = dryrun.PlantController(load_gait(NETWORK), dryrun.plant_map())
    plant.reset()
    assert len(calls) == 1


def test_the_simulated_imu_sits_at_the_core_centre_not_its_origin() -> None:
    """The README's lab item compares the chip's place with this."""
    gait = load_gait(NETWORK)
    spec = dryrun.source_spec(gait)
    sim = dryrun.HexapodSim(spec.morphology, dryrun._terrain(spec, "race"), dryrun.sim_config(gait))  # noqa: SLF001
    np.testing.assert_allclose(sim.model.body_ipos[sim.core_body], [0.0, 0.1, 0.0], atol=1e-9)
