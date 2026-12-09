"""The bridge to the real robot, stage 1: gait export, Pi runtime, dry run.

Everything here runs against the simulator. "Exact" means the runtime equals the
training controller inside MuJoCo on this Mac; it says nothing about the robot.
"""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
import textwrap
import tokenize
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bridge import dryrun, export, gait as runtime
from bridge.gait import CommandShaper, GaitFileError, Sensors, canonical_checksum, load_gait
from hexapod import controller as training
from hexapod.controller import MODULAR_CONTROLLERS, SYMMETRIES, encoding_for
from hexapod.evolve import EvalSpec
from hexapod.morphology import LEG_NAMES, TRIPOD_A, HexapodConfig, joint_names
from hexapod.simulation import MAX_STEERING, JOINT_LIMIT, HexapodSim, Scenario, SimConfig
from hexapod.terrain import TERRAINS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PI_FILES = [ROOT / "bridge" / "__init__.py", ROOT / "bridge" / "gait.py"]
STIFF = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32}
HANDMADE = Scenario(phase=0.37, extra_delay=0.03, extra_payload=0.1, friction_scale=0.9)


def stored_run(name: str) -> Path:
    run = RUNS / name
    if not (run / "best.json").exists():
        pytest.skip(f"{name} is not on this machine")
    return run


def write_run(
    folder: Path, controller: str = "oscillator", symmetry: str = "bilateral",
    sim: SimConfig | None = None, seed: int = 1, **extra,
) -> Path:
    """A minimal best.json with a random genome, on flat, as evolve would store it."""
    spec = EvalSpec(HexapodConfig(upper_leg_bricks=1, knee_rotation_deg=45), (TERRAINS["flat"],),
                    sim or SimConfig(), controller, symmetry)
    encoding = encoding_for(controller, symmetry)
    genome = np.random.default_rng(seed).uniform(-1.0, 1.0, encoding.size)
    record = {"fitness": 1.25, "genome": genome.tolist(), "spec": spec.to_dict(),
              "validation_scenarios": [], **extra}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "best.json").write_text(json.dumps(record, indent=2))
    return folder


def exported(run: Path, folder: Path, name: str = "gait.json", **options) -> Path:
    out = folder / name
    payload, _ = export.build_payload(run, **options)
    export.write_payload(payload, out)
    return out


def assert_exact(report: dryrun.DryRun) -> None:
    assert report.command_diff == 0.0
    assert report.target_diff == 0.0
    assert report.ctrl_identical
    assert report.result_identical
    assert report.exact
    assert report.ticks >= 750  # 15 s at 50 Hz: the project's hard minimum


# --- the tables kept local to the Pi ------------------------------------------ #

def test_local_tables_equal_the_morphology_and_controller() -> None:
    assert runtime.LEG_NAMES == LEG_NAMES
    assert runtime.JOINT_NAMES == tuple(joint_names())
    assert runtime.TRIPOD_A == TRIPOD_A
    assert np.array_equal(runtime.TRIPOD_PHASE, training.TRIPOD_PHASE)
    assert np.array_equal(runtime.ALTERNATE_PHASE, training.ALTERNATE_PHASE)
    assert np.array_equal(runtime.IMU_MIRROR, training._IMU_MIRROR)
    assert runtime.TILT_SCALE == training.TILT_SCALE
    assert runtime.GYRO_SCALE == training.GYRO_SCALE
    assert runtime.HEADING_SCALE == training.HEADING_SCALE
    assert runtime.BASE_LEG_INPUTS == len(training._LEG_BASE_INPUTS)
    assert runtime.JOINT_LIMIT == JOINT_LIMIT
    assert runtime.MAX_STEERING == MAX_STEERING
    assert runtime.LEG_NETWORKS == {name: tuple(v) for name, v in MODULAR_CONTROLLERS.items()}


# --- the exported files -------------------------------------------------------- #

def test_exported_files_load_and_say_what_they_are() -> None:
    files = sorted((ROOT / "gaits").glob("*.json"))
    if not files:
        pytest.skip("nothing exported yet")
    for path in files:
        gait = load_gait(path)
        data = gait.meta
        assert data["servo"]["soft"] == (data["servo"]["kp"] <= 1.0)
        assert data["servo"]["soft"] == any("SOFT" in warning for warning in data["warnings"])
        assert path.stat().st_size < 20_000  # small


# --- exactness on the stored runs --------------------------------------------- #

@pytest.mark.parametrize("terrain", ["race", "flat"])
@pytest.mark.parametrize(("run_name", "options"), [
    ("speed-geared-knee45-thigh2-spine2", {}),
    ("speed-geared-knee45-thigh2-spine2", {"steering_gain": 2.0}),  # heldout.py's way
    ("race-cpg-24-forever", {}),
    ("race-ds-legs-forever", {}),
    ("race-legs", {}),
    ("lab-contact-forever", {}),
])
def test_runtime_is_exact_on_stored_runs(
    run_name: str, options: dict, terrain: str, tmp_path: Path,
) -> None:
    gait_file = exported(stored_run(run_name), tmp_path, **options)
    report = dryrun.dry_run(gait_file, terrain, duration=15.0)
    assert report.source_status == "verified"
    assert_exact(report)


@pytest.mark.parametrize("run_name", ["race-cpg-24-forever", "race-ds-legs-forever", "race-legs"])
def test_runtime_is_exact_on_a_stored_validation_scenario(run_name: str, tmp_path: Path) -> None:
    run = stored_run(run_name)
    gait_file = exported(run, tmp_path)
    scenario = dryrun.scenario_from_source(load_gait(gait_file), 1, ("race",))
    assert scenario != Scenario()
    assert_exact(dryrun.dry_run(gait_file, "race", scenario, duration=15.0))


@pytest.mark.parametrize("run_name", [
    "speed-geared-knee45-thigh2-spine2", "race-ds-legs-forever", "lab-contact-forever",
])
def test_runtime_is_exact_under_phase_delay_payload_friction(run_name: str, tmp_path: Path) -> None:
    gait_file = exported(stored_run(run_name), tmp_path)
    assert_exact(dryrun.dry_run(gait_file, "race", HANDMADE, duration=15.0))


def test_runtime_is_exact_on_real_foot_switches(tmp_path: Path) -> None:
    """A scenario's switch pipeline samples once per control step, however many
    readers ask (the reference controller runs beside the runtime)."""
    gait_file = exported(stored_run("lab-contact-forever"), tmp_path)
    scenario = Scenario(switch_delay_steps=2, switch_threshold=3.0, switch_flip=0.02,
                        switch_debounce=2, switch_seed=11)
    assert_exact(dryrun.dry_run(gait_file, "race", scenario, duration=15.0))


# --- every encoding, on random genomes ---------------------------------------- #

@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_every_cpg_symmetry_is_exact(symmetry: str, tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", symmetry=symmetry, sim=SimConfig(**STIFF, steering_gain=1.5))
    assert_exact(dryrun.dry_run(exported(run, tmp_path), "flat", duration=15.0))


@pytest.mark.parametrize("variant", MODULAR_CONTROLLERS)
def test_every_modular_network_is_exact(variant: str, tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", variant, "none")
    assert_exact(dryrun.dry_run(exported(run, tmp_path), "flat", HANDMADE, duration=15.0))


def test_cpg_soft_start_steering_and_delay_are_exact(tmp_path: Path) -> None:
    sim = SimConfig(soft_start=1.5, steering_gain=2.0, control_delay=0.05, **STIFF)
    run = write_run(tmp_path / "run", sim=sim)
    assert_exact(dryrun.dry_run(exported(run, tmp_path), "flat", HANDMADE, duration=15.0))


def test_no_speed_limit_is_exact(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", sim=SimConfig(max_joint_speed=None))
    assert load_gait(exported(run, tmp_path)).max_joint_speed is None
    assert_exact(dryrun.dry_run(tmp_path / "gait.json", "flat", duration=15.0))


def test_a_rules_window_run_is_exported_and_exact(tmp_path: Path) -> None:
    sim = SimConfig(rules_until_m=3.0, rules_penalty=4.0, **STIFF)
    run = write_run(tmp_path / "run", "neural-legs", "none", sim=sim)
    gait_file = exported(run, tmp_path)
    assert json.loads(gait_file.read_text())["source"]["spec"]["sim"]["rules_until_m"] == 3.0
    report = dryrun.dry_run(gait_file, "flat", duration=15.0)
    assert report.result.rules_until_m == 3.0
    assert_exact(report)


def test_a_clean_score_run_on_a_scratch_copy(tmp_path: Path) -> None:
    """The race-clean runs are still training: read one copy of best.json
    (written atomically by evolve) and never touch the run."""
    candidates = sorted(RUNS.glob("race-clean-*/best.json"))
    if not candidates:
        pytest.skip("no race-clean run on this machine")
    copy = tmp_path / "scratch-run"
    copy.mkdir()
    shutil.copyfile(candidates[0], copy / "best.json")
    gait_file = exported(copy, tmp_path)
    meta = json.loads(gait_file.read_text())
    assert meta["source"]["spec"]["sim"]["rules_until_m"] == 3.0
    report = dryrun.dry_run(gait_file, "race", duration=15.0)
    assert report.source_status == "verified"
    assert report.result.rules_until_m == 3.0
    assert_exact(report)


# --- the checks can fail ------------------------------------------------------- #

@pytest.mark.parametrize(("controller", "symmetry"), [("oscillator", "bilateral"),
                                                      ("neural-legs", "none")])
def test_one_changed_parameter_is_caught(
    controller: str, symmetry: str, tmp_path: Path,
) -> None:
    """A change of one bit in one weight must not pass as exact: the check is not vacuous."""
    gait_file = exported(write_run(tmp_path / "run", controller, symmetry, sim=SimConfig(**STIFF)),
                         tmp_path)
    data = json.loads(gait_file.read_text())
    key = "amplitude" if controller == "oscillator" else "w_out"
    value = data["parameters"][key][0][0]
    data["parameters"][key][0][0] = float(np.nextafter(value, np.inf))
    del data["checksum"]
    data["checksum"] = canonical_checksum(data)
    gait_file.write_text(json.dumps(data))
    # With the source at hand the changed file is refused outright...
    with pytest.raises(GaitFileError, match="differ from the source"):
        dryrun.dry_run(gait_file, "flat", duration=15.0)
    # ...and the rollout comparison itself sees the bit when run on it.
    good = dryrun.training_controller_from_source(load_gait(gait_file))
    report = dryrun.compare(load_gait(gait_file), good, "flat", Scenario(), 15.0)
    assert not report.exact
    assert report.command_diff > 0.0


def test_a_wrong_steering_shadow_is_caught(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", sim=SimConfig(steering_gain=2.0, **STIFF))
    gait = load_gait(exported(run, tmp_path))
    reference = dryrun.training_controller_from_source(gait)
    gait.steering_gain = 2.0000001  # the simulator keeps the file's 2.0
    report = dryrun.compare(gait, reference, "flat", Scenario(), 15.0)
    assert report.target_diff > 0.0
    assert not report.exact


# --- the file ------------------------------------------------------------------ #

def rewritten(path: Path, change) -> None:  # noqa: ANN001
    data = json.loads(path.read_text())
    change(data)
    del data["checksum"]
    data["checksum"] = canonical_checksum(data)
    path.write_text(json.dumps(data))


def test_floats_survive_the_file_bit_for_bit(tmp_path: Path) -> None:
    for controller, symmetry in (("oscillator", "none"), ("neural-legs", "none")):
        run = write_run(tmp_path / controller, controller, symmetry)
        gait = load_gait(exported(run, tmp_path, f"{controller}.json"))
        record = json.loads((run / "best.json").read_text())
        params = encoding_for(controller, symmetry).decode(np.array(record["genome"]))
        if controller == "oscillator":
            assert np.array_equal(gait.leg_phase, params.leg_phase)
            assert np.array_equal(gait.knee_lag, params.knee_lag)
            assert np.array_equal(gait.amplitude, params.amplitude)
            assert np.array_equal(gait.offset, params.offset)
            assert gait.duty == params.duty
        else:
            assert np.array_equal(gait.w_in, params.w_in)
            assert np.array_equal(gait.b_in, params.b_in)
            assert np.array_equal(gait.w_out, params.w_out)
            assert np.array_equal(gait.b_out, params.b_out)
        assert gait.frequency == params.frequency


def test_the_file_records_the_source(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", sim=SimConfig(steering_gain=1.0, **STIFF))
    data = json.loads(exported(run, tmp_path).read_text())
    assert data["schema_version"] == runtime.SCHEMA_VERSION
    assert data["controller"] == "oscillator"
    assert data["control_dt"] == 0.02
    assert data["max_joint_speed"] == SimConfig().max_joint_speed
    assert data["steering_gain"] == 1.0
    assert data["joint_order"] == list(joint_names())
    assert data["servo"]["kp"] == 13.0
    assert data["servo"]["torque_limit"] == 1.32
    source = data["source"]
    assert source["run"] == str(run)
    assert source["terrains"] == ["flat"]
    assert source["fitness"] == 1.25
    assert source["fitness_kind"] == "training"  # no validation set in this record
    import hashlib
    assert source["best_json_sha256"] == hashlib.sha256((run / "best.json").read_bytes()).hexdigest()


def corrupt_digit(path: Path) -> None:
    text = path.read_text()
    at = text.index('"parameters"')
    at = next(i for i in range(at, len(text)) if text[i] in "123456789")
    path.write_text(text[:at] + ("2" if text[at] != "2" else "3") + text[at + 1:])


def test_a_corrupted_file_is_refused(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", "neural-legs", "none")
    good = exported(run, tmp_path)
    load_gait(good)  # the untouched file loads

    def fresh(name: str) -> Path:
        path = tmp_path / name
        shutil.copyfile(good, path)
        return path

    flipped = fresh("flipped.json")
    corrupt_digit(flipped)
    with pytest.raises(GaitFileError, match="checksum"):
        load_gait(flipped)
    truncated = fresh("truncated.json")
    truncated.write_text(good.read_text()[:400])
    with pytest.raises(GaitFileError, match="not valid JSON"):
        load_gait(truncated)
    not_finite = fresh("nan.json")
    data = json.loads(not_finite.read_text())
    data["parameters"]["b_out"][0] = float("nan")
    not_finite.write_text(json.dumps(data))
    with pytest.raises(GaitFileError, match="checksum"):
        load_gait(not_finite)
    no_sum = fresh("nosum.json")
    data = json.loads(no_sum.read_text())
    del data["checksum"]
    no_sum.write_text(json.dumps(data))
    with pytest.raises(GaitFileError, match="checksum"):
        load_gait(no_sum)
    with pytest.raises(GaitFileError, match="cannot read"):
        load_gait(tmp_path / "absent.json")
    not_object = fresh("list.json")
    not_object.write_text("[1, 2]")
    with pytest.raises(GaitFileError, match="object"):
        load_gait(not_object)


@pytest.mark.parametrize(("change", "message"), [
    (lambda d: d.update(schema_version=99), "schema"),
    (lambda d: d.update(controller="nacpg"), "controller"),
    (lambda d: d.update(joint_order=d["joint_order"][::-1]), "joint order"),
    (lambda d: d["parameters"].update(b_in=[0.0]), "w_in"),
    (lambda d: d["parameters"].update(b_in=7.0), "b_in"),
    (lambda d: d["parameters"].update(b_out=["a", "b"]), "b_out"),
    (lambda d: d.update(control_dt=0.0), "control_dt"),
    (lambda d: d.update(steering_gain=2.0), "steering"),
    (lambda d: d.update(soft_start=1.0), "soft"),
    (lambda d: d.update(max_joint_speed=-1.0), "max_joint_speed"),
    (lambda d: d["variant"].update(contacts=True), "variant"),
    (lambda d: d["parameters"]["w_in"].pop(), "w_in"),
    (lambda d: d["parameters"].update(frequency=None), "frequency"),
    (lambda d: d["parameters"].update(time_constant=0.1), "time_constant"),
])
def test_a_well_formed_but_wrong_file_is_refused(change, message: str, tmp_path: Path) -> None:  # noqa: ANN001
    path = exported(write_run(tmp_path / "run", "neural-legs", "none"), tmp_path)
    rewritten(path, change)
    with pytest.raises(GaitFileError, match=message):
        load_gait(path)


def test_network_needs_its_sensors(tmp_path: Path) -> None:
    gait = load_gait(exported(write_run(tmp_path / "a", "neural-legs", "none"), tmp_path, "a.json"))
    with pytest.raises(ValueError, match="sensors"):
        gait.step(0.0, None)
    contact = load_gait(exported(
        write_run(tmp_path / "b", "neural-legs-contact", "none"), tmp_path, "b.json",
    ))
    with pytest.raises(ValueError, match="foot"):
        contact.step(0.0, Sensors(np.zeros(2), np.zeros(3), 0.0))
    cpg = load_gait(exported(write_run(tmp_path / "c"), tmp_path, "c.json"))
    assert cpg.step(0.0).shape == (12,)  # a CPG reads the clock alone


def test_shaper_clips_then_slews(tmp_path: Path) -> None:
    gait = load_gait(exported(write_run(tmp_path / "run"), tmp_path))
    shaper = CommandShaper(gait)
    limit = gait.max_joint_speed * gait.control_dt
    first = shaper.shape(0.0, np.full(12, 5.0))
    assert np.array_equal(first, np.full(12, limit))
    for k in range(1, 100):
        last = shaper.shape(k * gait.control_dt, np.full(12, 5.0))
    assert np.array_equal(last, np.full(12, JOINT_LIMIT))  # clipped to the hinge range, reached
    with pytest.raises(ValueError, match="non-finite"):
        shaper.shape(0.0, np.full(12, np.nan))
    shaper.reset()
    assert np.array_equal(shaper.shape(0.0, np.zeros(12)), np.zeros(12))


# --- the exporter's refusals and warnings -------------------------------------- #

@pytest.mark.parametrize("controller", ["nacpg", "neural", "neural-noclock"])
def test_other_controllers_are_refused(controller: str, tmp_path: Path) -> None:
    symmetry = "bilateral" if controller == "nacpg" else "none"
    run = write_run(tmp_path / "run", controller, symmetry)
    with pytest.raises(ValueError, match=controller):
        export.build_payload(run)
    assert export.main([str(run), "-o", str(tmp_path / "x.json")]) == 2
    assert not (tmp_path / "x.json").exists()


def test_neat_and_ppo_are_refused(tmp_path: Path) -> None:
    neat = write_run(tmp_path / "neat", "neural-legs", "none", algorithm="neat")
    with pytest.raises(ValueError, match="NEAT"):
        export.build_payload(neat)
    ppo = tmp_path / "ppo"
    ppo.mkdir()
    (ppo / "best.json").write_text(json.dumps({"fitness": 1.0, "method": "ppo", "weights": [],
                                               "spec": {"controller": "neural-legs"}}))
    with pytest.raises(ValueError, match="PPO"):
        export.build_payload(ppo)


@pytest.mark.parametrize("run_name", ["neat-tripod", "ppo/ppo-tripod"])
def test_stored_neat_and_ppo_runs_are_refused(run_name: str) -> None:
    with pytest.raises(ValueError, match="NEAT|PPO"):
        export.build_payload(stored_run(run_name))


def test_steering_on_a_network_is_refused(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", "neural-legs", "none")
    with pytest.raises(ValueError, match="steering"):
        export.build_payload(run, steering_gain=2.0)


def test_bad_best_json_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        export.build_payload(tmp_path)
    (tmp_path / "best.json").write_text("{not json")
    with pytest.raises(ValueError, match="not a valid"):
        export.build_payload(tmp_path)
    (tmp_path / "best.json").write_text(json.dumps({"fitness": 1.0}))
    with pytest.raises(ValueError, match="not a valid"):
        export.build_payload(tmp_path)


def test_soft_servo_gets_a_loud_warning(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    soft = write_run(tmp_path / "soft", "neural-legs", "none")
    out = tmp_path / "soft.json"
    assert export.main([str(soft), "-o", str(out)]) == 0
    assert "SOFT" in capsys.readouterr().err
    data = json.loads(out.read_text())
    assert data["servo"]["soft"] is True
    assert any("SOFT" in warning for warning in data["warnings"])

    stiff = write_run(tmp_path / "stiff", "neural-legs", "none", sim=SimConfig(**STIFF))
    out = tmp_path / "stiff.json"
    assert export.main([str(stiff), "-o", str(out)]) == 0
    assert "SOFT" not in capsys.readouterr().err
    data = json.loads(out.read_text())
    assert data["servo"]["soft"] is False
    assert not any("SOFT" in warning for warning in data["warnings"])


def test_steering_override_and_unfinished_runs_are_warned_about(
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    run = write_run(tmp_path / "run", sim=SimConfig(**STIFF), in_progress=True)
    out = tmp_path / "x.json"
    assert export.main([str(run), "-o", str(out), "--steering-gain", "2"]) == 0
    err = capsys.readouterr().err
    assert "steering" in err
    assert "still training" in err
    data = json.loads(out.read_text())
    assert data["steering_gain"] == 2.0
    assert data["source"]["steering_gain_trained"] == 0.0
    assert data["source"]["spec"]["sim"]["steering_gain"] == 0.0  # the record stays as trained


def test_export_leaves_the_run_alone(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run")
    before = (run / "best.json").read_bytes()
    exported(run, tmp_path)
    assert (run / "best.json").read_bytes() == before
    assert sorted(p.name for p in run.iterdir()) == ["best.json"]


# --- the dry run ---------------------------------------------------------------- #

def test_stale_and_absent_sources_are_said(tmp_path: Path) -> None:
    run = write_run(tmp_path / "run", sim=SimConfig(**STIFF))
    gait_file = exported(run, tmp_path)
    (run / "best.json").write_text((run / "best.json").read_text() + "\n")
    report = dryrun.dry_run(gait_file, "flat", duration=15.0)
    assert report.source_status == "stale"
    assert_exact(report)  # arithmetic against the file's own parameters
    shutil.rmtree(run)
    report = dryrun.dry_run(gait_file, "flat", duration=15.0)
    assert report.source_status == "absent"
    assert_exact(report)


def test_rollouts_stay_at_least_15_seconds(tmp_path: Path) -> None:
    gait_file = exported(write_run(tmp_path / "run"), tmp_path)
    with pytest.raises(ValueError, match="at least 15"):
        dryrun.dry_run(gait_file, "flat", duration=14.9)
    assert dryrun.main([str(gait_file), "--terrain", "flat", "--duration", "14.9"]) == 2


def test_raw_mode_runs_and_judges_its_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    gait_file = exported(write_run(tmp_path / "run"), tmp_path)
    assert "raw" in dryrun.MODES
    assert dryrun.main([str(gait_file), "--terrain", "flat", "--mode", "raw", "--duration", "15"]) == 0
    out = capsys.readouterr().out
    assert "AGREES" in out
    assert "sensor error against the true values" in out


def test_any_sensor_source_feeds_the_runtime(tmp_path: Path) -> None:
    """The seam: any object with reset() and read(sim) -> Sensors feeds the runtime."""
    gait_file = exported(write_run(tmp_path / "run"), tmp_path)
    calls = []

    class Source(dryrun.SimSensorSource):
        def read(self, sim: HexapodSim) -> Sensors:
            calls.append(1)
            return super().read(sim)

    gait = load_gait(gait_file)
    sim = HexapodSim(HexapodConfig(upper_leg_bricks=1, knee_rotation_deg=45), TERRAINS["flat"], SimConfig())
    result = sim.rollout(dryrun.RuntimeController(gait, Source(gait)), 15.0)
    assert len(calls) == 750
    assert result.duration == pytest.approx(15.0)


def test_cli_prints_the_numbers_and_refuses_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    gait_file = exported(write_run(tmp_path / "run", sim=SimConfig(**STIFF)), tmp_path)
    assert dryrun.main([str(gait_file), "--terrain", "flat", "--duration", "15"]) == 0
    out = capsys.readouterr().out
    for word in ("time to 3 m", "forward", "clearance", "leg gap", "EXACT", "not the real robot"):
        assert word in out
    assert dryrun.main([str(tmp_path / "absent.json"), "--terrain", "flat"]) == 2
    assert dryrun.main([str(gait_file), "--terrain", "nowhere"]) == 2
    assert dryrun.main([str(gait_file), "--terrain", "flat", "--scenario", "0"]) == 2  # no set stored
    assert dryrun.main([str(gait_file), "--terrain", "flat", "--scenario", "0",
                        "--random-course", "1"]) == 2


def test_cli_scenario_and_random_course(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    gait_file = exported(stored_run("race-cpg-24-forever"), tmp_path)
    assert dryrun.main([str(gait_file), "--terrain", "race", "--scenario", "2",
                        "--duration", "15"]) == 0
    assert dryrun.main([str(gait_file), "--terrain", "race", "--random-course", "3",
                        "--duration", "15"]) == 0
    out = capsys.readouterr().out
    assert out.count("EXACT") >= 2
    # A stored scenario indexes the race course's surfaces: never another course's.
    assert dryrun.main([str(gait_file), "--terrain", "lab", "--scenario", "2"]) == 2


# --- what may run on the Pi ----------------------------------------------------- #

BLOCKED_IMPORT_SCRIPT = textwrap.dedent("""\
    import importlib.abc, json, sys
    BLOCKED = {"mujoco", "ariel", "torch", "hexapod", "cma", "smbus2", "robohatlib"}
    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ImportError(f"blocked on the Pi: {name}")
            return None
    sys.meta_path.insert(0, Block())
    sys.path.insert(0, sys.argv[1])
    from bridge.gait import Sensors, load_gait
    import numpy as np
    for path in sys.argv[2:]:
        gait = load_gait(path)
        gait.reset()
        sensors = Sensors(np.zeros(2), np.zeros(3), 0.0, np.ones(6, dtype=bool))
        command = gait.step(0.02, sensors)
        assert command.shape == (12,) and np.all(np.isfinite(command))
    assert not BLOCKED & {name.split(".")[0] for name in sys.modules}
    print("ok")
""")


def test_pi_code_imports_with_the_simulator_blocked(tmp_path: Path) -> None:
    gaits = [
        exported(write_run(tmp_path / "a"), tmp_path, "a.json"),
        exported(write_run(tmp_path / "b", "neural-legs", "none"), tmp_path, "b.json"),
        exported(write_run(tmp_path / "c", "neural-legs-contact", "none"), tmp_path, "c.json"),
    ]
    script = tmp_path / "pi.py"
    script.write_text(BLOCKED_IMPORT_SCRIPT)
    done = subprocess.run(
        [sys.executable, str(script), str(ROOT), *map(str, gaits)],
        capture_output=True, text=True, timeout=120, check=False, cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.mark.parametrize("path", PI_FILES, ids=lambda p: p.name)
def test_pi_code_parses_as_python_311(path: Path) -> None:
    ast.parse(path.read_text(), feature_version=(3, 11))


@pytest.mark.parametrize("path", PI_FILES, ids=lambda p: p.name)
def test_pi_code_has_no_312_fstrings(path: Path) -> None:
    """``feature_version`` does not catch PEP 701: inside an f-string, 3.11
    allows no quote of the outer kind, no backslash and no comment."""
    stack: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        name = tokenize.tok_name[token.type]
        if name == "FSTRING_START":
            quote = token.string.lstrip("rRfFbBuU")
            assert not stack or quote[0] != stack[-1][0], f"{path.name}:{token.start}: nested quote"
            stack.append(quote)
        elif name == "FSTRING_END":
            stack.pop()
        elif stack and name == "STRING":
            bare = token.string.lstrip("rRfFbBuU")
            assert bare[0] != stack[-1][0], f"{path.name}:{token.start}: same quote inside an f-string"
            assert "\\" not in token.string, f"{path.name}:{token.start}: backslash in an f-string"
        elif stack and name == "COMMENT":
            pytest.fail(f"{path.name}:{token.start}: comment inside an f-string")


@pytest.mark.parametrize("path", PI_FILES, ids=lambda p: p.name)
def test_pi_code_imports_only_the_standard_library_and_numpy(path: Path) -> None:
    allowed = {"__future__", "hashlib", "json", "math", "pathlib", "typing", "numpy"}
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports would pull in the package's Mac modules"
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in allowed, f"{path.name} imports {name}"


def test_bridge_package_init_stays_empty_of_mac_imports() -> None:
    """``import bridge.gait`` runs ``bridge/__init__.py`` first."""
    source = (ROOT / "bridge" / "__init__.py").read_text()
    tree = ast.parse(source)
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Import | ast.ImportFrom)]


def test_replace_of_sim_config_matches_how_experiments_set_steering(tmp_path: Path) -> None:
    """What ``--steering-gain`` means is what ``experiments/heldout.py`` does: a
    ``replace`` of the stored SimConfig, nothing else changed."""
    run = write_run(tmp_path / "run", sim=SimConfig(**STIFF))
    gait = load_gait(exported(run, tmp_path, steering_gain=2.0))
    spec = dryrun.source_spec(gait)
    assert dryrun.sim_config(gait) == replace(spec.sim, steering_gain=2.0)
