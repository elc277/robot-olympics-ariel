"""Domain randomisation during evolution, branching from checkpoints, and the
command-line options for the real-robot features."""

import contextlib
import json
import pickle
import re
import shutil
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod import replay, report, simulation
from hexapod.calibration import load_calibration
from hexapod.evolve import (
    CourseRandomization,
    EvalSpec,
    EvaluationPool,
    Evaluator,
    EvolutionConfig,
    Randomization,
    branch_origin,
    evolve,
    resume,
    validation_scenarios,
)
from hexapod.morphology import MORPHOLOGIES
from hexapod.simulation import NOMINAL, MIN_EVAL_SECONDS, Scenario, SimConfig
from hexapod.terrain import TERRAINS, course_layout

FLAT = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
RUGGED = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["rugged_carpet"],))


@pytest.fixture(scope="module")
def parent(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("parent") / "run"
    evolve(FLAT, EvolutionConfig(generations=3, popsize=4, seed=2), run_dir)
    return run_dir


# --- randomisation ----------------------------------------------------------------- #


def test_randomization_draws_are_reproducible_and_bounded() -> None:
    randomization = Randomization(samples=5)
    first = randomization.draw(np.random.default_rng(1), 50)
    assert first == randomization.draw(np.random.default_rng(1), 50)
    for scenario in first:
        assert 0.8 <= scenario.friction_scale <= 1.2
        assert 0.85 <= scenario.servo_scale <= 1.15
        assert 0 <= scenario.extra_delay <= 0.03
        assert 0 <= scenario.extra_payload <= 0.2
        assert 0 <= scenario.phase < 1
        assert scenario.bump_seed in (0, 1, 2)


@pytest.mark.parametrize(
    "kwargs", [{"samples": 0}, {"friction": 1.5}, {"delay": -0.1}, {"bump_seeds": 0}],
)
def test_randomization_validates(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="randomization"):
        Randomization(**kwargs)


def test_validation_scenarios_are_fixed_and_start_with_nominal() -> None:
    config = EvolutionConfig(randomization=Randomization(samples=2))
    scenarios = validation_scenarios(config)
    assert scenarios[0] == NOMINAL
    assert len(scenarios) == 3
    assert scenarios == validation_scenarios(config)
    assert validation_scenarios(EvolutionConfig()) == ()


def test_evaluator_rolls_every_terrain_out_under_every_scenario() -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"],
        terrains=(TERRAINS["linoleum"], TERRAINS["rugged_carpet"]),
    )
    evaluator = Evaluator(spec)
    scenarios = (NOMINAL, Scenario(friction_scale=0.8, bump_seed=2))
    result = evaluator.evaluate(evaluator.encoding.prior(), scenarios=scenarios)
    assert set(result["terrains"]) == {
        "linoleum#0", "linoleum#1", "rugged_carpet#0", "rugged_carpet#1",
    }
    fitnesses = [r["fitness"] for r in result["terrains"].values()]
    assert result["fitness"] == pytest.approx(np.mean(fitnesses))
    assert all(r["duration"] >= MIN_EVAL_SECONDS - 1e-9 for r in result["terrains"].values())
    # Another bump layout is a different terrain, so the outcome differs.
    plain = evaluator.evaluate(evaluator.encoding.prior(), scenarios=(Scenario(bump_seed=0),))
    other = evaluator.evaluate(evaluator.encoding.prior(), scenarios=(Scenario(bump_seed=2),))
    assert plain["terrains"]["rugged_carpet#0"] != other["terrains"]["rugged_carpet#0"]


def test_random_friction_floors_get_the_scenarios_too() -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=())
    evaluator = Evaluator(spec)
    genome = evaluator.encoding.prior()
    scenarios = (NOMINAL, Scenario(friction_scale=0.5, extra_payload=0.3))
    result = evaluator.evaluate(genome, random_frictions=(0.8,), scenarios=scenarios)
    assert set(result["terrains"]) == {"friction[0]=0.800#0", "friction[0]=0.800#1"}
    nominal, perturbed = result["terrains"].values()
    assert nominal == evaluator.evaluate(genome, random_frictions=(0.8,))["terrains"][
        "friction[0]=0.800"]
    assert perturbed != nominal


def test_randomised_evolution_gives_the_whole_generation_the_same_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    original = EvaluationPool.evaluate

    def spy(self: EvaluationPool, genomes, frictions=(), scenarios=()):  # noqa: ANN001, ANN202
        seen.append((len(genomes), scenarios))
        return original(self, genomes, frictions, scenarios)

    monkeypatch.setattr(EvaluationPool, "evaluate", spy)
    config = EvolutionConfig(generations=3, popsize=4, seed=3,
                             randomization=Randomization(samples=2))
    record = evolve(FLAT, config, tmp_path / "run")

    fixed = validation_scenarios(config)
    generations = [scenarios for _, scenarios in seen if scenarios != fixed]
    checks = [count for count, scenarios in seen if scenarios == fixed]
    assert len(generations) == 3
    assert all(len(s) == 2 for s in generations)
    assert len(set(generations)) == 3  # fresh draws every generation ...
    assert [count for count, s in seen if s != fixed] == [4, 4, 4]  # ... shared by all 4
    assert checks  # champions are only ever scored on the fixed set
    assert len(seen) == 3 + len(checks)
    assert len(record["terrains"]) == 3  # nominal + 2 fixed draws on flat
    assert record["validation_scenarios"][0] == NOMINAL.to_dict()
    again = Evaluator(FLAT).evaluate(np.array(record["genome"]), (), validation_scenarios(config))
    assert again["fitness"] == pytest.approx(record["fitness"], abs=1e-12)


def test_restarts_under_randomisation_count_validated_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training scores of random draws do not compare across generations, so
    the restart trigger must only see validated scores."""
    config = EvolutionConfig(generations=3, popsize=4, seed=5, stall_generations=5,
                             randomization=Randomization(samples=1))
    fixed = validation_scenarios(config)
    original = EvaluationPool.evaluate

    def lucky_training(self: EvaluationPool, genomes, frictions=(), scenarios=()):  # noqa: ANN001, ANN202
        results = original(self, genomes, frictions, scenarios)
        if scenarios != fixed:  # a training draw: pretend it was very easy
            for result in results:
                result["fitness"] += 100.0
        return results

    monkeypatch.setattr(EvaluationPool, "evaluate", lucky_training)
    evolve(FLAT, config, tmp_path / "run")
    state = pickle.loads((tmp_path / "run" / "checkpoint.pkl").read_bytes())  # noqa: S301
    assert state.history[0]["best"] > 50  # training scores are inflated ...
    assert state.instance_best < 50  # ... but progress is measured on the fixed set
    assert state.instance_best <= state.history[-1]["champion"] + 1e-12


def test_randomised_evolution_is_reproducible(tmp_path: Path) -> None:
    config = EvolutionConfig(generations=2, popsize=4, seed=7,
                             randomization=Randomization(samples=2))
    first = evolve(FLAT, config, tmp_path / "a")
    second = evolve(FLAT, config, tmp_path / "b")
    assert first["genome"] == second["genome"]
    assert first["fitness"] == second["fitness"]


def test_randomised_run_survives_stop_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EvolutionConfig(generations=5, popsize=4, seed=4,
                             randomization=Randomization(samples=1))
    evolve(FLAT, config, tmp_path / "straight")
    calls = {"n": 0}
    original = EvaluationPool.evaluate

    def stop(self: EvaluationPool, *args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == 5:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(EvaluationPool, "evaluate", stop)
        evolve(FLAT, config, tmp_path / "split")
    resume(tmp_path / "split")

    def best_column(run: Path) -> list[str]:
        return [line.split(",")[2] for line in (run / "history.csv").read_text().splitlines()]

    assert best_column(tmp_path / "split") == best_column(tmp_path / "straight")


# --- branching --------------------------------------------------------------------- #


def test_branch_origin_from_champion_and_from_generation(parent: Path) -> None:
    champion = json.loads((parent / "best.json").read_text())
    genome, origin = branch_origin(parent)
    np.testing.assert_allclose(genome, champion["genome"])
    assert origin["start"] == "champion"
    assert origin["parent_fitness"] == champion["fitness"]

    assert origin["parent_fitness_kind"] == "training"  # deterministic parent

    genome0, origin0 = branch_origin(parent, from_generation=0)
    assert origin0["parent_generation"] == 0
    history = (parent / "history.csv").read_text().splitlines()
    best_gen0 = float(history[1].split(",")[2])
    assert origin0["parent_fitness"] == pytest.approx(best_gen0)
    assert genome0.shape == genome.shape
    with pytest.raises(ValueError, match="no evaluated gait"):
        branch_origin(parent, from_generation=-1)
    with pytest.raises(ValueError, match="no champion"):
        branch_origin(parent.parent)


def test_cli_branch_records_lineage_and_starts_from_the_parent(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    starts = []
    original = evolve_module._new_cma

    def record_start(x0, sigma0, popsize, seed, **options):  # noqa: ANN001, ANN003, ANN202
        starts.append((np.array(x0), sigma0))
        return original(x0, sigma0, popsize, seed, **options)

    monkeypatch.setattr(evolve_module, "_new_cma", record_start)
    args = ["--branch-from", str(parent), "--out", str(tmp_path), "--generations", "1",
            "--workers", "1", "--terrains", "linoleum", "--steering", "--min-clearance", "0.03"]
    assert evolve_module.main(args) == 0
    out = capsys.readouterr().out
    assert "Branching from" in out
    # CMA-ES starts at the parent's champion, not at the tripod prior.
    champion = np.array(json.loads((parent / "best.json").read_text())["genome"])
    np.testing.assert_array_equal(starts[0][0], np.clip(champion, -1, 1))
    assert not np.allclose(starts[0][0], evolve_module.GaitEncoding("bilateral").prior())
    assert starts[0][1] == 0.1
    branch = tmp_path / f"{parent.name}-branch"
    saved = json.loads((branch / "config.json").read_text())
    lineage = saved["branched_from"]
    assert lineage["run"] == str(parent)
    assert lineage["start"] == "champion"
    assert set(lineage["changes"]) >= {
        "spec.terrains", "spec.sim.steering_gain", "spec.sim.min_body_clearance",
        "evolution.sigma0", "evolution.generations",
    }
    assert saved["spec"]["sim"]["steering_gain"] == 2.0
    assert saved["evolution"]["sigma0"] == 0.1
    # Settings that were not given are copied from the parent.
    parent_saved = json.loads((parent / "config.json").read_text())
    assert saved["evolution"]["seed"] == parent_saved["evolution"]["seed"]
    assert saved["spec"]["morphology"] == parent_saved["spec"]["morphology"]

    # The branch keeps its lineage when it is resumed.
    resume(branch, generations=2)
    assert json.loads((branch / "config.json").read_text())["branched_from"] == lineage


def test_cli_branch_from_a_generation_and_a_new_body(
    parent: Path, tmp_path: Path,
) -> None:
    args = ["--branch-from", str(parent), "--from-generation", "1", "--name", "longer",
            "--out", str(tmp_path), "--generations", "1", "--workers", "1",
            "--morphology", "long_thigh"]
    assert evolve_module.main(args) == 0
    saved = json.loads((tmp_path / "longer" / "config.json").read_text())
    assert saved["branched_from"]["start"] == "best gait up to generation 1"
    assert saved["spec"]["morphology"] == MORPHOLOGIES["long_thigh"].to_dict()


def test_branch_inherits_restarts_and_can_switch_them_off(tmp_path: Path) -> None:
    restarting = tmp_path / "restarting"
    evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=2, stall_generations=7),
           restarting)
    common = ["--branch-from", str(restarting), "--out", str(tmp_path), "--generations", "1",
              "--workers", "1"]
    assert evolve_module.main([*common, "--name", "kept"]) == 0
    kept = json.loads((tmp_path / "kept" / "config.json").read_text())
    assert kept["evolution"]["stall_generations"] == 7
    assert evolve_module.main([*common, "--name", "off", "--stall-generations", "0"]) == 0
    off = json.loads((tmp_path / "off" / "config.json").read_text())
    assert off["evolution"]["stall_generations"] is None


def test_branch_cannot_overwrite_its_parent(
    parent: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    before = (parent / "best.json").read_text()
    args = ["--branch-from", str(parent), "--out", str(parent.parent), "--name", parent.name,
            "--overwrite", "--generations", "1", "--workers", "1"]
    assert evolve_module.main(args) == 2
    assert "cannot overwrite its own parent" in capsys.readouterr().err
    assert (parent / "best.json").read_text() == before


def test_branching_from_a_randomised_generation_rescores_the_candidates(
    tmp_path: Path,
) -> None:
    config = EvolutionConfig(generations=3, popsize=4, seed=6,
                             randomization=Randomization(samples=1))
    noisy = tmp_path / "noisy"
    evolve(FLAT, config, noisy)
    genome, origin = branch_origin(noisy, from_generation=1)
    assert origin["parent_fitness_kind"] == "validated"
    evaluator = Evaluator(FLAT)
    validated = evaluator.evaluate(genome, (), validation_scenarios(config))["fitness"]
    assert origin["parent_fitness"] == pytest.approx(validated, abs=1e-12)

    # It beats every other candidate on the validation set, whatever their
    # (randomly easy or hard) training scores were.
    with contextlib.closing(sqlite3.connect(noisy / "database.db")) as connection:
        rows = connection.execute(
            "SELECT genotype_ FROM individual WHERE fitness_ IS NOT NULL "
            "AND time_of_birth <= 1 ORDER BY fitness_ DESC LIMIT ?",
            (evolve_module.BRANCH_CANDIDATES,),
        ).fetchall()
    for (genotype,) in rows:
        other = evaluator.evaluate(np.array(json.loads(genotype)), (),
                                   validation_scenarios(config))
        assert other["fitness"] <= validated + 1e-12
    assert branch_origin(noisy)[1]["parent_fitness_kind"] == "validated"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--symmetry", "tripod"], "cannot change --symmetry"),
        (["--from-generation", "99"], "has no generation 99"),
    ],
)
def test_cli_branch_errors(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    extra: list[str], message: str,
) -> None:
    args = ["--branch-from", str(parent), "--out", str(tmp_path), "--generations", "1",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / f"{parent.name}-branch").exists()


def test_cli_from_generation_needs_branch_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert evolve_module.main(["--out", str(tmp_path), "--from-generation", "3"]) == 2
    assert "--branch-from" in capsys.readouterr().err


# --- command-line options ------------------------------------------------------------ #


def test_cli_real_robot_options_end_up_in_the_config(tmp_path: Path) -> None:
    calibration = tmp_path / "lab.json"
    calibration.write_text(json.dumps({
        "servo_kp": 8.0, "servo_kv": 0.4, "servo_torque_limit": 1.32,
        "terrain_friction": {"carpet": 0.7},
    }))
    args = ["--out", str(tmp_path), "--name", "real", "--generations", "1", "--popsize", "4",
            "--workers", "1", "--terrains", "carpet", "--calibration", str(calibration),
            "--randomize", "--randomize-samples", "1", "--soft-start", "1.5",
            "--steering", "3", "--measure-from", "1", "--symmetry", "tripod"]
    assert evolve_module.main(args) == 0
    saved = json.loads((tmp_path / "real" / "config.json").read_text())
    sim = saved["spec"]["sim"]
    assert (sim["servo_kp"], sim["servo_kv"], sim["servo_torque_limit"]) == (8.0, 0.4, 1.32)
    assert (sim["soft_start"], sim["steering_gain"], sim["measure_from"]) == (1.5, 3.0, 1.0)
    assert saved["spec"]["terrains"][0]["friction"] == 0.7
    assert saved["spec"]["symmetry"] == "tripod"
    assert saved["evolution"]["randomization"]["samples"] == 1
    record = json.loads((tmp_path / "real" / "best.json").read_text())
    assert len(record["genome"]) == 7


def test_cli_rejects_a_bad_calibration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"servo_gain": 3}))
    args = ["--out", str(tmp_path), "--name", "x", "--calibration", str(bad), "--workers", "1"]
    assert evolve_module.main(args) == 2
    assert "unknown calibration keys" in capsys.readouterr().err


def test_old_runs_without_the_new_settings_still_load(parent: Path, tmp_path: Path) -> None:
    saved = json.loads((parent / "config.json").read_text())
    for key in ("servo_kp", "servo_kv", "servo_torque_limit", "control_delay",
                "payload_mass", "soft_start", "steering_gain", "measure_from"):
        saved["spec"]["sim"].pop(key)
    saved["spec"].pop("calibration")
    saved["evolution"].pop("randomization")
    spec = EvalSpec.from_dict(saved["spec"])
    assert spec.sim == SimConfig()
    assert spec.calibration is None
    assert EvolutionConfig.from_dict(saved["evolution"]).randomization is None


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A run evolved on linoleum with a lab file that also measured carpet."""
    folder = tmp_path_factory.mktemp("calibrated")
    lab = folder / "lab.json"
    lab.write_text(json.dumps({
        "servo_kp": 6.0, "servo_kv": 0.4,
        "terrain_friction": {"linoleum": 0.2, "carpet": 0.5},
    }))
    args = ["--out", str(folder), "--name", "lino", "--generations", "1", "--popsize", "4",
            "--workers", "1", "--terrains", "linoleum", "--calibration", str(lab)]
    assert evolve_module.main(args) == 0
    return folder / "lino", lab


def test_the_calibration_is_stored_with_the_run(calibrated: tuple[Path, Path]) -> None:
    run, lab = calibrated
    spec, _ = replay.load_champion(run)
    assert spec.calibration is not None
    assert spec.calibration.source == str(lab)
    assert spec.calibration.terrain_friction == {"linoleum": 0.2, "carpet": 0.5}
    saved = json.loads((run / "config.json").read_text())
    assert EvalSpec.from_dict(saved["spec"]) == spec
    # Floors the run was not evolved on get the run's measured friction too.
    assert replay.terrain_for(spec, "linoleum").friction == 0.2
    assert replay.terrain_for(spec, "carpet").friction == 0.5
    assert replay.terrain_for(spec, "flat") == TERRAINS["flat"]


def test_a_branch_keeps_the_parents_calibration_on_new_floors(
    calibrated: tuple[Path, Path], tmp_path: Path,
) -> None:
    run, _ = calibrated
    args = ["--branch-from", str(run), "--out", str(tmp_path), "--name", "carpet",
            "--generations", "1", "--workers", "1", "--terrains", "linoleum", "carpet"]
    assert evolve_module.main(args) == 0
    spec = EvalSpec.from_dict(json.loads((tmp_path / "carpet" / "config.json").read_text())["spec"])
    assert [t.friction for t in spec.terrains] == [0.2, 0.5]
    assert (spec.sim.servo_kp, spec.sim.servo_kv) == (6.0, 0.4)
    assert spec.calibration == replay.load_champion(run)[0].calibration


def test_replay_and_report_use_the_runs_calibration(
    calibrated: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    run, lab = calibrated
    assert replay.main([str(run), "--terrains", "carpet"]) == 0
    out = capsys.readouterr().out
    assert f"calibration (the run's own): {lab}" in out
    own = next(line for line in out.splitlines() if line.split()[:1] == ["carpet"])

    # Overriding the carpet friction with another file changes the result.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"terrain_friction": {"carpet": 1.5}}))
    assert replay.main([str(run), "--terrains", "carpet", "--calibration", str(other)]) == 0
    out = capsys.readouterr().out
    assert f"calibration: {other}" in out
    overridden = next(line for line in out.splitlines() if line.split()[:1] == ["carpet"])
    assert overridden != own

    assert report.main([str(run), "--terrains", "carpet", "--calibration", str(other)]) == 0
    out = capsys.readouterr().out
    assert f"calibration: {other}" in out
    row = _report_row(out, run)
    assert f"calibrated ({lab})" in row
    expected = report.champion_results(run, ["carpet"], 15.0, load_calibration(other))
    assert f"{expected['carpet'].forward:+.3f}" in row


def test_report_shows_the_setup_that_was_simulated(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    feet = tmp_path / "feet.json"
    feet.write_text(json.dumps({"foot_friction_scale": 2.0}))
    assert report.main([str(parent), "--terrains", "flat", "--calibration", str(feet)]) == 0
    row = _report_row(capsys.readouterr().out, parent)
    assert "foot x2," in row


def test_cli_reports_malformed_calibration_values(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"servo_kp": None}))
    assert replay.main([str(parent), "--terrains", "flat", "--calibration", str(bad)]) == 2
    assert report.main([str(parent), "--terrains", "flat", "--calibration", str(bad)]) == 2
    assert "servo_kp must be a number" in capsys.readouterr().err


# --- replay and report ----------------------------------------------------------------- #


def _report_row(out: str, run: Path) -> str:
    """The report line of a run (not the header, which starts with 'run')."""
    return next(line for line in out.splitlines()
                if line.startswith(run.name) and "legs " in line)


def test_replay_race_and_calibration(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay.main([str(parent), "--terrains", "flat", "--race"]) == 0
    out = capsys.readouterr().out
    assert "rollouts of 30 simulated seconds" in out
    assert "3 m in" in out

    lab = tmp_path / "lab.json"
    lab.write_text(json.dumps({"servo_kp": 12.0, "servo_kv": 0.25,
                               "servo_torque_limit": 1.32}))
    assert replay.main([str(parent), "--terrains", "flat", "--calibration", str(lab)]) == 0
    calibrated = capsys.readouterr().out
    assert f"calibration: {lab}" in calibrated
    assert replay.main([str(parent), "--terrains", "flat"]) == 0
    plain = capsys.readouterr().out

    def flat_row(text: str) -> str:
        return next(line for line in text.splitlines() if line.split()[:1] == ["flat"])

    assert flat_row(calibrated) != flat_row(plain)


def test_replay_race_runs_30_s_even_for_long_runs(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    long_run = tmp_path / "long"
    shutil.copytree(parent, long_run)
    record = json.loads((long_run / "best.json").read_text())
    record["spec"]["duration"] = 40.0  # longer than rugged_carpet allows
    (long_run / "best.json").write_text(json.dumps(record))
    assert replay.main([str(long_run), "--terrains", "rugged_carpet", "--race"]) == 0
    assert "rollouts of 30 simulated seconds" in capsys.readouterr().out


@pytest.mark.parametrize("distance", [3.0, 0.05])
def test_report_race_mode(
    parent: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
    distance: float,
) -> None:
    monkeypatch.setattr(simulation, "RACE_DISTANCE", distance)
    assert report.main([str(parent), "--terrains", "flat", "--race"]) == 0
    out = capsys.readouterr().out
    assert "time to cover 3 m" in out
    row = _report_row(out, parent)
    cell = row[len(parent.name):len(parent.name) + 16].strip()  # the flat column
    # The 3-generation parent cannot walk 3 m in 30 s, but it does cover 5 cm.
    expected = r"DNF\*?" if distance == 3.0 else r"\d+\.\d s\*?"
    assert re.fullmatch(expected, cell), cell


def test_percentages_never_hide_a_violation() -> None:
    assert evolve_module.percent(0.0) == "0.0%"
    assert evolve_module.percent(0.0004) == "<0.1%"
    assert evolve_module.percent(0.004) == "0.4%"
    assert evolve_module.percent(0.25) == "25.0%"


# --- T41: the champion check runs one scenario per worker ---------------------- #

COURSE_FLAT = EvalSpec(
    morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["course"], TERRAINS["flat"]),
)


def _count_submitted_jobs(pool: EvaluationPool) -> list[int]:
    """Record how many jobs every call of the pool hands to its workers.

    ``_evaluate_job`` itself runs inside the worker processes, so a spy on it
    in this process would never be called; the job count is taken where the
    pool submits them.
    """
    submitted: list[int] = []
    original = pool._executor.map  # noqa: SLF001

    def spy(fn, jobs, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        jobs = list(jobs)
        submitted.append(len(jobs))
        return original(fn, jobs, *args, **kwargs)

    pool._executor.map = spy  # noqa: SLF001
    return submitted


@pytest.mark.parametrize("aggregate", ["mean", "min"])
def test_split_champion_check_is_bit_identical(aggregate: str) -> None:
    """A champion check (one genome, several scenarios, no random frictions)
    is split into one job per scenario; the merged result is exactly what one
    Evaluator returns. Anything else still goes to the workers unsplit."""
    spec = replace(COURSE_FLAT, aggregate=aggregate)
    config = EvolutionConfig(
        seed=3,
        randomization=Randomization(samples=1, validation_samples=3, course=CourseRandomization()),
    )
    scenarios = validation_scenarios(config)
    assert len(scenarios) == 4 and scenarios[0] == NOMINAL
    genome = Evaluator(spec).encoding.prior()
    serial = Evaluator(spec).evaluate(genome, (), scenarios)

    pool = EvaluationPool(spec, workers=3)
    try:
        submitted = _count_submitted_jobs(pool)
        (pooled,) = pool.evaluate([genome], (), scenarios)
        (with_frictions,) = pool.evaluate([genome], (0.8,), scenarios)
        two = pool.evaluate([genome, genome], (), scenarios)
        (one_scenario,) = pool.evaluate([genome], (), scenarios[:1])
    finally:
        pool.close()
    assert submitted == [len(scenarios), 1, 2, 1]

    # Bit-identical merge: fitness to 0 ulp, terrains dict order and values,
    # the command range of every joint.
    assert pooled["fitness"] == serial["fitness"]
    expected_keys = [f"{name}#{i}" for name in ("course", "flat") for i in range(len(scenarios))]
    assert list(serial["terrains"]) == expected_keys
    assert list(pooled["terrains"]) == expected_keys
    assert pooled["terrains"] == serial["terrains"]
    assert pooled["command_range"] == serial["command_range"]
    assert set(pooled["command_range"]) == set(serial["command_range"])
    assert any(r is not None for r in pooled["command_range"].values())
    assert pooled == serial
    if aggregate == "mean":
        assert pooled["fitness"] == np.mean([r["fitness"] for r in pooled["terrains"].values()])
    else:
        assert pooled["fitness"] == min(r["fitness"] for r in pooled["terrains"].values())

    # The unsplit paths give the same rollouts for the same work.
    assert two == [serial, serial]
    assert one_scenario["terrains"] == {k: v for k, v in serial["terrains"].items() if k.endswith("#0")}
    assert with_frictions["terrains"].keys() > serial["terrains"].keys()
    assert all(with_frictions["terrains"][k] == v for k, v in serial["terrains"].items())


# --- T58: a branch of the generic hardening run onto the real course (S4) --------- #


def test_branch_of_course_fl_onto_the_lab_course(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """``--branch-from runs/course-fl --terrains lab`` (surface_design.md 5.4):
    the lab course with the inherited course block, ``spec.terrains`` in the
    lineage changes, the parent's ``ramp_at`` band kept and ignored (the lab
    course ties its ramp to the turf), the parent untouched."""
    parent = Path(__file__).resolve().parents[1] / "runs" / "course-fl"
    if not (parent / "best.json").is_file() or not (parent / "config.json").is_file():
        pytest.skip(f"{parent} is not available")
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in parent.iterdir()}
    parent_saved = json.loads((parent / "config.json").read_text())
    parent_record = json.loads((parent / "best.json").read_text())
    parent_block = parent_saved["evolution"]["randomization"]["course"]
    assert parent_block["ramp_probability"] == 1.0
    assert parent_block["ramp_at"] == [1.0, 2.0]

    args = ["--branch-from", str(parent), "--out", str(tmp_path), "--name", "lab-fl",
            "--terrains", "lab", "--generations", "1", "--popsize", "2", "--workers", "1",
            "--randomize-samples", "1", "--validation-samples", "2"]
    assert evolve_module.main(args) == 0
    out = capsys.readouterr().out
    assert "Branching from" in out
    assert "ramp_at" in out and "ignored" in out and "turf" in out
    assert {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in parent.iterdir()} == before

    saved = json.loads((tmp_path / "lab-fl" / "config.json").read_text())
    assert saved["spec"]["terrains"] == [TERRAINS["lab"].to_dict()]
    assert saved["spec"]["terrains"][0]["ramp_in"] == "turf"
    assert saved["spec"]["terrains"][0]["sections"][2]["bumps"] == "sparse"
    assert EvalSpec.from_dict(saved["spec"]).terrains == (TERRAINS["lab"],)
    randomization = saved["evolution"]["randomization"]
    assert randomization["course"] == parent_block  # inherited, ramp_at band included
    assert randomization == {**parent_saved["evolution"]["randomization"], "samples": 1,
                             "validation_samples": 2}
    assert saved["spec"]["sim"] == parent_saved["spec"]["sim"]
    assert saved["spec"]["morphology"] == parent_saved["spec"]["morphology"]
    lineage = saved["branched_from"]
    assert lineage["run"] == str(parent)
    assert lineage["start"] == "champion"
    assert lineage["parent_fitness"] == parent_record["fitness"]
    assert lineage["parent_fitness_kind"] == "validated"
    changes = lineage["changes"]
    assert changes["spec.terrains"] == [parent_saved["spec"]["terrains"], saved["spec"]["terrains"]]
    assert set(changes) <= {"spec.terrains", "evolution.generations", "evolution.popsize",
                            "evolution.workers", "evolution.randomization.samples",
                            "evolution.randomization.validation_samples"}
    assert not any(key.startswith("evolution.randomization.course") for key in changes)

    record = json.loads((tmp_path / "lab-fl" / "best.json").read_text())
    scenarios = [Scenario.from_dict(s) for s in record["validation_scenarios"]]
    assert len(scenarios) == 3
    assert scenarios[0] == NOMINAL
    assert scenarios == list(validation_scenarios(EvolutionConfig.from_dict(saved["evolution"])))
    for scenario in scenarios[1:]:
        assert 1.0 <= scenario.ramp_at <= 2.0  # drawn as the parent's block says ...
        assert 8.0 <= scenario.ramp_angle_deg <= 12.0
        layout = course_layout(TERRAINS["lab"], scenario)
        assert layout.ramp[2] == layout.slot_of(1) * 1.0  # ... and ignored: the foot is the turf's
        assert layout.ramp[2] != scenario.ramp_at
        assert (scenario.ramp_offset, scenario.ramp_top, scenario.bump_shift,
                scenario.bump_softness) == (None, None, (), None)
    assert list(record["terrains"]) == ["lab#0", "lab#1", "lab#2"]
    assert all("lane" in r for r in record["terrains"].values())
