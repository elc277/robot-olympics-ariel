"""End-to-end evolution runs (tiny budgets) and the replay tooling."""

import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod import replay
from hexapod.controller import GaitEncoding
from hexapod.evolve import (
    EvalSpec,
    EvaluationPool,
    Evaluator,
    EvolutionConfig,
    evolve,
    validation_frictions,
)
from hexapod.morphology import MORPHOLOGIES
from hexapod.simulation import MIN_EVAL_SECONDS
from hexapod.terrain import DEFAULT_TABLE_TERRAINS, TERRAINS

FLAT = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))


def _durations(record: dict) -> list[float]:
    return [result["duration"] for result in record["terrains"].values()]


def test_eval_spec_rejects_short_evaluations() -> None:
    with pytest.raises(ValueError, match="at least 15 s"):
        EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],), duration=10)


def test_eval_spec_round_trips_through_json() -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["long"],
        terrains=(TERRAINS["linoleum"], TERRAINS["rugged_carpet"]),
        controller="nacpg",
        symmetry="none",
        duration=20.0,
        aggregate="min",
    )
    assert EvalSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_evolution_config_rejects_seed_zero() -> None:
    with pytest.raises(ValueError, match="seed"):
        EvolutionConfig(seed=0)


def test_evaluator_runs_every_terrain_for_at_least_fifteen_seconds() -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"],
        terrains=(TERRAINS["flat"], TERRAINS["linoleum"]),
    )
    evaluator = Evaluator(spec)
    result = evaluator.evaluate(evaluator.encoding.prior(), random_frictions=(0.3, 1.1))

    assert set(result["terrains"]) == {
        "flat", "linoleum", "friction[0]=0.300", "friction[1]=1.100",
    }
    assert all(d >= MIN_EVAL_SECONDS - 1e-9 for d in _durations(result))
    fitnesses = [r["fitness"] for r in result["terrains"].values()]
    assert result["fitness"] == pytest.approx(np.mean(fitnesses))


def test_min_aggregate_takes_the_worst_terrain() -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"],
        terrains=(TERRAINS["flat"], TERRAINS["linoleum"]),
        aggregate="min",
    )
    evaluator = Evaluator(spec)
    result = evaluator.evaluate(evaluator.encoding.prior())
    assert result["fitness"] == min(r["fitness"] for r in result["terrains"].values())


def test_evolution_improves_on_the_tripod_prior(tmp_path: Path) -> None:
    config = EvolutionConfig(generations=6, popsize=8, seed=3)
    record = evolve(FLAT, config, tmp_path / "run")
    run_dir = tmp_path / "run"

    prior = Evaluator(FLAT)
    prior_fitness = prior.evaluate(prior.encoding.prior())["fitness"]
    assert record["fitness"] > prior_fitness
    assert record["terrains"]["flat"]["body_too_low"] == 0  # no scraping
    assert record["terrains"]["flat"]["min_clearance"] >= FLAT.sim.min_body_clearance
    assert all(d >= MIN_EVAL_SECONDS - 1e-9 for d in _durations(record))
    assert len(record["genome"]) == GaitEncoding("bilateral").size
    assert np.all(np.abs(record["genome"]) <= 1)

    # The champion in best.json reproduces exactly when evaluated again.
    saved = json.loads((run_dir / "best.json").read_text())
    again = Evaluator(EvalSpec.from_dict(saved["spec"])).evaluate(np.array(saved["genome"]))
    assert again["fitness"] == pytest.approx(saved["fitness"], abs=1e-12)

    with (run_dir / "history.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["generation"]) for row in rows] == list(range(6))
    assert int(rows[-1]["evaluations"]) == 6 * 8
    best_ever = [float(row["best_ever"]) for row in rows]
    assert best_ever == sorted(best_ever)
    assert (run_dir / "fitness.png").stat().st_size > 0

    # ARIEL's EA engine logged every individual with its generation.
    with sqlite3.connect(run_dir / "database.db") as db:
        born = db.execute(
            "SELECT time_of_birth, COUNT(*), SUM(alive), MAX(fitness_) "
            "FROM individual GROUP BY time_of_birth ORDER BY time_of_birth",
        ).fetchall()
    assert [(generation, count) for generation, count, _, _ in born] == [
        (generation, 8) for generation in range(6)
    ]
    assert [alive for _, _, alive, _ in born] == [0, 0, 0, 0, 0, 8]
    assert max(fitness for *_, fitness in born) == pytest.approx(best_ever[-1])


def test_evolution_is_reproducible_for_a_seed(tmp_path: Path) -> None:
    config = EvolutionConfig(generations=3, popsize=6, seed=11)
    first = evolve(FLAT, config, tmp_path / "a")
    second = evolve(FLAT, config, tmp_path / "b")
    assert first["genome"] == second["genome"]
    assert first["fitness"] == second["fitness"]


def test_worker_processes_give_the_same_result_as_in_process(tmp_path: Path) -> None:
    serial = evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=5), tmp_path / "s")
    parallel = evolve(
        FLAT, EvolutionConfig(generations=2, popsize=4, seed=5, workers=2), tmp_path / "p",
    )
    assert serial["genome"] == parallel["genome"]
    assert serial["fitness"] == pytest.approx(parallel["fitness"], abs=1e-12)


def test_randomised_friction_evolution(tmp_path: Path) -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=())
    config = EvolutionConfig(
        generations=2, popsize=4, seed=7, friction_range=(0.3, 1.2), friction_samples=2,
    )
    record = evolve(spec, config, tmp_path / "run")

    assert validation_frictions(config) == (0.3, 0.75, 1.2)
    assert set(record["terrains"]) == {
        "friction[0]=0.300", "friction[1]=0.750", "friction[2]=1.200",
    }
    assert all(d >= MIN_EVAL_SECONDS - 1e-9 for d in _durations(record))
    assert record["source"] in record["candidate_fitness"]
    assert record["fitness"] == max(record["candidate_fitness"].values())


def test_evolve_needs_something_to_walk_on(tmp_path: Path) -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=())
    with pytest.raises(ValueError, match="terrain"):
        evolve(spec, EvolutionConfig(generations=1, popsize=4), tmp_path / "run")


def test_nacpg_controller_can_be_evaluated() -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],), controller="nacpg",
    )
    pool = EvaluationPool(spec, workers=1)
    try:
        prior = GaitEncoding("bilateral").prior()
        first, second = pool.evaluate([prior, prior])
    finally:
        pool.close()
    assert first == second
    assert first["terrains"]["flat"]["duration"] >= MIN_EVAL_SECONDS - 1e-9
    assert first["terrains"]["flat"]["upright"]


def test_cli_refuses_short_durations_and_existing_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    common = ["--out", str(tmp_path), "--name", "cli", "--generations", "1",
              "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--duration", "10"]) == 2
    assert "at least 15 s" in capsys.readouterr().err
    assert not (tmp_path / "cli").exists()

    assert evolve_module.main(common) == 0
    assert evolve_module.main(common) == 2
    assert "--overwrite" in capsys.readouterr().err
    assert evolve_module.main([*common, "--overwrite"]) == 0


def test_cli_morphology_overrides(tmp_path: Path) -> None:
    args = ["--out", str(tmp_path), "--name", "legs", "--generations", "1", "--popsize", "4",
            "--workers", "1", "--morphology", "short", "--lower-leg-bricks", "2",
            "--terrains", "linoleum", "--foot-friction-scale", "1.5"]
    assert evolve_module.main(args) == 0
    spec = json.loads((tmp_path / "legs" / "config.json").read_text())["spec"]
    assert spec["sim"]["min_body_clearance"] == 0.02
    assert spec["morphology"]["lower_leg_bricks"] == 2
    assert spec["terrains"][0]["name"] == "linoleum"
    assert spec["sim"]["foot_friction_scale"] == 1.5


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("runs") / "replay"
    evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=2), run_dir)
    return run_dir


def test_replay_reports_every_terrain(
    finished_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay.main([str(finished_run)]) == 0
    out = capsys.readouterr().out
    for name in DEFAULT_TABLE_TERRAINS:
        assert name in out

    saved = json.loads((finished_run / "best.json").read_text())
    flat_line = next(line for line in out.splitlines() if line.split()[0] == "flat")
    assert float(flat_line.split()[1]) == pytest.approx(saved["fitness"], abs=5e-4)


def test_replay_rejects_short_durations_and_missing_runs(
    finished_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay.main([str(finished_run), "--duration", "5"]) == 2
    assert "at least 15 s" in capsys.readouterr().err
    assert replay.main([str(tmp_path / "nope")]) == 2
    assert "best.json" in capsys.readouterr().err


def test_replay_writes_a_video_of_the_full_rollout(finished_run: Path) -> None:
    spec, genome = replay.load_champion(finished_run)
    assert replay.main([str(finished_run), "--terrains", "flat", "--video"]) == 0
    video = finished_run / "flat.mp4"
    assert video.stat().st_size > 10_000

    import cv2  # noqa: PLC0415

    capture = cv2.VideoCapture(str(video))
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert frames / fps == pytest.approx(spec.duration, abs=2 / fps)
    assert len(genome) == GaitEncoding(spec.symmetry).size


# --- regression tests for defects found in review --------------------------- #


def test_champion_record_describes_what_was_executed(finished_run: Path) -> None:
    record = json.loads((finished_run / "best.json").read_text())
    assert record["interrupted"] is False
    assert record["generations_completed"] == 2
    assert record["validation_frictions"] == []
    executed = record["executed_command_range"]
    assert len(executed) == 12
    for low, high in executed.values():
        assert -np.pi / 2 - 1e-9 <= low <= high <= np.pi / 2 + 1e-9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sigma0": 0.0},
        {"workers": 0},
        {"friction_range": (1.2, 0.3)},
        {"friction_range": (-0.5, 0.2)},
        {"friction_range": (0.3, 1.2), "friction_samples": 0},
    ],
)
def test_evolution_config_rejects_nonsense(kwargs: dict) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - message differs per field
        EvolutionConfig(**kwargs)


def test_eval_spec_rejects_nan_duration() -> None:
    with pytest.raises(ValueError, match="at least 15 s"):
        EvalSpec(
            morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],),
            duration=float("nan"),
        )


@pytest.mark.parametrize(
    "extra",
    [
        ["--terrains"],
        ["--knee-rotation", "0"],
        ["--hip-rotation", "90"],
        ["--terrains", "--randomize-friction", "1.2", "0.3"],
        ["--terrains", "--randomize-friction", "0.3", "1.2", "--friction-samples", "0"],
        ["--sigma0", "0"],
        ["--foot-friction-scale", "0"],
        ["--duration", "nan"],
        ["--workers", "0"],
        ["--seed", "0"],
    ],
)
def test_cli_rejects_bad_settings_before_writing_anything(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str],
) -> None:
    args = ["--out", str(tmp_path), "--name", "bad", "--generations", "1", "--popsize", "4",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not (tmp_path / "bad").exists()


def test_overwriting_a_run_removes_the_old_champion_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    config = EvolutionConfig(generations=2, popsize=4, seed=2)
    evolve(FLAT, config, run_dir)
    (run_dir / "flat.mp4").write_bytes(b"old video")
    assert (run_dir / "best.json").exists()

    def crash(*_args: object, **_kwargs: object) -> None:
        msg = "worker died"
        raise RuntimeError(msg)

    monkeypatch.setattr(EvaluationPool, "evaluate", crash)
    with pytest.raises(RuntimeError, match="worker died"):
        evolve(FLAT, config, run_dir)
    assert not (run_dir / "best.json").exists()
    assert not (run_dir / "fitness.png").exists()
    assert not (run_dir / "flat.mp4").exists()
    assert replay.main([str(run_dir)]) == 2


def test_interrupted_run_saves_history_and_the_best_gait_so_far(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}
    original = EvaluationPool.evaluate

    def interrupt_third_generation(self: EvaluationPool, *args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EvaluationPool, "evaluate", interrupt_third_generation)
    run_dir = tmp_path / "run"
    record = evolve(FLAT, EvolutionConfig(generations=10, popsize=4, seed=2), run_dir)

    assert record["interrupted"] is True
    assert record["generations_completed"] == 2
    with (run_dir / "history.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2
    saved = json.loads((run_dir / "best.json").read_text())
    assert saved["fitness"] == record["fitness"]
    assert all(d >= MIN_EVAL_SECONDS - 1e-9 for d in _durations(saved))


def test_interrupt_before_the_first_generation_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(EvaluationPool, "evaluate", interrupt)
    with pytest.raises(KeyboardInterrupt):
        evolve(FLAT, EvolutionConfig(generations=3, popsize=4), tmp_path / "run")
    assert not (tmp_path / "run" / "best.json").exists()


def test_replay_uses_the_duration_the_run_was_evolved_with(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],), duration=17.0,
    )
    record = evolve(spec, EvolutionConfig(generations=1, popsize=4, seed=4), tmp_path / "run")
    capsys.readouterr()

    assert replay.main([str(tmp_path / "run"), "--terrains", "flat"]) == 0
    out = capsys.readouterr().out
    assert "rollouts of 17 simulated seconds" in out
    flat_line = next(line for line in out.splitlines() if line.split()[0] == "flat")
    assert float(flat_line.split()[1]) == pytest.approx(record["fitness"], abs=5e-4)

    assert replay.main([str(tmp_path / "run"), "--terrains", "flat", "--duration", "15"]) == 0
    assert "rollouts of 15 simulated seconds" in capsys.readouterr().out


def _flat_fitness(out: str) -> float:
    return float(next(line for line in out.splitlines() if line.split()[0] == "flat").split()[1])


def test_replay_friction_override(
    finished_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    common = [str(finished_run), "--terrains", "flat"]
    assert replay.main(common) == 0
    default = _flat_fitness(capsys.readouterr().out)
    assert replay.main([*common, "--friction", str(TERRAINS["flat"].friction)]) == 0
    assert _flat_fitness(capsys.readouterr().out) == default
    assert replay.main([*common, "--friction", "0.05"]) == 0
    assert _flat_fitness(capsys.readouterr().out) != default
    assert replay.main([*common, "--friction", "0"]) == 2
    assert "positive" in capsys.readouterr().err


@pytest.mark.parametrize(
    "content",
    ["not json", "{}", '{"spec": {}, "genome": []}'],
)
def test_replay_reports_broken_champion_files_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str,
) -> None:
    (tmp_path / "best.json").write_text(content)
    assert replay.main([str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_replay_rejects_a_champion_file_edited_to_a_short_duration(
    finished_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    record = json.loads((finished_run / "best.json").read_text())
    record["spec"]["duration"] = 5.0
    (tmp_path / "best.json").write_text(json.dumps(record))
    assert replay.main([str(tmp_path)]) == 2
    assert "at least 15 s" in capsys.readouterr().err


def test_replay_viewer_and_video_are_mutually_exclusive(finished_run: Path) -> None:
    with pytest.raises(SystemExit):
        replay.main([str(finished_run), "--viewer", "--video"])


@pytest.mark.parametrize("control_hz", [50.0, 40.0, 20.0])
def test_video_plays_in_real_time_at_any_control_rate(
    finished_run: Path, tmp_path: Path, control_hz: float,
) -> None:
    import cv2  # noqa: PLC0415

    from hexapod.controller import make_controller  # noqa: PLC0415
    from hexapod.simulation import HexapodSim, SimConfig  # noqa: PLC0415

    spec, genome = replay.load_champion(finished_run)
    sim = HexapodSim(spec.morphology, TERRAINS["flat"], SimConfig(control_hz=control_hz))
    params = GaitEncoding(spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    video = tmp_path / "clip.mp4"
    recorded = replay.record_video(sim, controller, MIN_EVAL_SECONDS, video)
    # Videos report the legs and the lane of any run (replay's table).
    assert recorded == sim.rollout(controller, MIN_EVAL_SECONDS, measure_legs=True, measure_lane=True)
    assert recorded.min_leg_gap is not None
    assert recorded.lane is not None

    capture = cv2.VideoCapture(str(video))
    seconds = capture.get(cv2.CAP_PROP_FRAME_COUNT) / capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert seconds == pytest.approx(recorded.duration, abs=2 / replay.VIDEO_FPS)


def test_report_tabulates_runs(
    finished_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import report  # noqa: PLC0415

    assert report.main([str(finished_run), "--terrains", "flat", "linoleum"]) == 0
    out = capsys.readouterr().out
    assert "forward distance in 15 s" in out
    row = next(line for line in out.splitlines() if line.startswith(finished_run.name))
    saved = json.loads((finished_run / "best.json").read_text())
    assert float(row.split()[1]) == pytest.approx(
        saved["terrains"]["flat"]["forward"], abs=5e-4,
    )
    assert report.champion_results(finished_run, ["flat"], 15.0)["flat"].forward == pytest.approx(
        saved["terrains"]["flat"]["forward"],
    )

    assert report.main([str(finished_run), "--duration", "5"]) == 2
    assert report.main([str(finished_run.parent / "missing")]) == 2


def test_identical_random_frictions_are_all_counted() -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["linoleum"],))
    evaluator = Evaluator(spec)
    result = evaluator.evaluate(evaluator.encoding.prior(), random_frictions=(0.5, 0.5, 0.5))
    assert len(result["terrains"]) == 4
    fitnesses = [r["fitness"] for r in result["terrains"].values()]
    assert result["fitness"] == pytest.approx(np.mean(fitnesses))


def test_command_range_spans_all_rollouts_and_skips_the_ramp() -> None:
    evaluator = Evaluator(FLAT)
    result = evaluator.evaluate(evaluator.encoding.prior())
    params = evaluator.encoding.decode(evaluator.encoding.prior())
    for i, (low, high) in enumerate(result["command_range"].values()):
        leg, joint = divmod(i, 2)
        nominal_low = params.offset[leg, joint] - params.amplitude[leg, joint]
        nominal_high = params.offset[leg, joint] + params.amplitude[leg, joint]
        assert low == pytest.approx(max(nominal_low, -np.pi / 2), abs=0.02)
        assert high == pytest.approx(min(nominal_high, np.pi / 2), abs=0.02)


def test_eval_spec_rejects_rollouts_that_could_leave_the_rugged_terrain() -> None:
    with pytest.raises(ValueError, match="at most"):
        EvalSpec(
            morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["rugged_carpet"],),
            duration=500.0,
        )
    EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],), duration=500.0)


@pytest.mark.parametrize("seed", [2**32, 5_000_000_000])
def test_seeds_that_pycma_cannot_use_are_rejected(seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        EvolutionConfig(seed=seed)


def test_ctrl_c_during_final_validation_still_saves_a_champion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(evolve_module, "_select_champion", interrupt)
    run_dir = tmp_path / "run"
    record = evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=2), run_dir)
    assert record["interrupted"] is True
    assert record["source"] == "generation 1"  # the running champion kept during the run
    saved = json.loads((run_dir / "best.json").read_text())
    assert saved["fitness"] == saved["best_training_fitness"]
    assert saved["in_progress"] is False
    again = Evaluator(EvalSpec.from_dict(saved["spec"])).evaluate(np.array(saved["genome"]))
    assert again["fitness"] == pytest.approx(saved["fitness"], abs=1e-12)
    assert (run_dir / "fitness.png").exists()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record["spec"]["morphology"].update(upper_leg_bricks=1.5),
        lambda record: record["spec"]["morphology"].update(knee_rotation_deg=0),
    ],
)
def test_replay_and_report_reject_invalid_bodies_cleanly(
    finished_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], mutate,  # noqa: ANN001
) -> None:
    from hexapod import report  # noqa: PLC0415

    record = json.loads((finished_run / "best.json").read_text())
    mutate(record)
    (tmp_path / "best.json").write_text(json.dumps(record))
    assert replay.main([str(tmp_path)]) == 2
    assert report.main([str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_replay_reports_an_unreadable_champion_file_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "best.json").mkdir()
    assert replay.main([str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_replay_rejects_durations_that_could_leave_the_rugged_terrain(
    finished_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay.main([str(finished_run), "--terrains", "rugged_carpet", "--duration", "500"]) == 2
    assert "at most" in capsys.readouterr().err


@pytest.mark.parametrize("seed", [1.5, True])
def test_seed_must_be_an_integer(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        EvolutionConfig(seed=seed)


def test_duplicate_terrains_are_rejected() -> None:
    with pytest.raises(ValueError, match="distinct"):
        EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"], TERRAINS["flat"]))


@pytest.mark.parametrize(
    "extra",
    [["--duration", "1e308"], ["--hip-rotation", "9" * 400], ["--terrains", "flat", "flat"]],
)
def test_cli_rejects_extreme_values_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str],
) -> None:
    args = ["--out", str(tmp_path), "--name", "bad", "--generations", "1", "--popsize", "4",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not (tmp_path / "bad").exists()


def test_cli_reports_an_unusable_output_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    blocker = tmp_path / "a_file"
    blocker.write_text("not a folder")
    args = ["--out", str(blocker), "--name", "x", "--generations", "1", "--popsize", "4",
            "--workers", "1"]
    assert evolve_module.main(args) == 2
    assert "cannot create" in capsys.readouterr().err


def test_interrupted_nacpg_record_reports_the_frequency_it_ran_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hexapod.controller import NaCPGController  # noqa: PLC0415

    def interrupt(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(evolve_module, "_select_champion", interrupt)
    encoding = GaitEncoding("bilateral")
    fast = encoding.prior()
    fast[encoding.gene_names.index("frequency")] = 1.0  # 2 Hz requested
    monkeypatch.setattr(GaitEncoding, "prior", lambda self: fast)
    spec = EvalSpec(
        morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],), controller="nacpg",
    )
    record = evolve(spec, EvolutionConfig(generations=1, popsize=2, sigma0=1e-6), tmp_path / "r")
    assert record["interrupted"] is True
    assert record["gait"]["frequency_hz"] == NaCPGController.MAX_LOCKED_HZ


def test_cli_min_clearance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*args, "--name", "c", "--min-clearance", "0.05"]) == 0
    spec = json.loads((tmp_path / "c" / "config.json").read_text())["spec"]
    assert spec["sim"]["min_body_clearance"] == 0.05
    assert evolve_module.main([*args, "--name", "bad", "--min-clearance", "-1"]) == 2
    assert "min_body_clearance" in capsys.readouterr().err


# --- running until stopped, restarts, resume -------------------------------- #

from hexapod.evolve import (  # noqa: E402
    CHECKPOINT,
    DEFAULT_STALL_GENERATIONS,
    RunState,
    resume,
)


def _stop_on_call(monkeypatch: pytest.MonkeyPatch, call: int) -> None:
    """Raise KeyboardInterrupt (a Ctrl-C) on the given EvaluationPool.evaluate call."""
    calls = {"n": 0}
    original = EvaluationPool.evaluate

    def evaluate(self: EvaluationPool, *args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == call:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EvaluationPool, "evaluate", evaluate)


def _history(run_dir: Path) -> list[dict]:
    with (run_dir / "history.csv").open() as handle:
        return list(csv.DictReader(handle))


FITNESS_COLUMNS = ("generation", "evaluations", "best", "mean", "worst", "best_ever",
                   "champion", "sigma", "restart", "popsize")


def test_running_until_stopped_needs_restarts() -> None:
    with pytest.raises(ValueError, match="restarts"):
        EvolutionConfig(generations=None)
    with pytest.raises(ValueError, match="stall_generations"):
        EvolutionConfig(generations=None, stall_generations=2)
    EvolutionConfig(generations=None, stall_generations=DEFAULT_STALL_GENERATIONS)


def test_run_until_stopped_keeps_going_and_saves_on_ctrl_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stop_on_call(monkeypatch, 13)  # Ctrl-C during the 13th generation
    run_dir = tmp_path / "forever"
    config = EvolutionConfig(generations=None, stall_generations=5, popsize=4, seed=3)
    record = evolve(FLAT, config, run_dir)

    assert record["interrupted"] is True
    assert record["generations_completed"] == 12
    assert len(_history(run_dir)) == 12
    saved = json.loads((run_dir / "best.json").read_text())
    assert saved["in_progress"] is False
    assert saved["fitness"] == record["fitness"]
    assert (run_dir / CHECKPOINT).exists()
    # The champion is the best gait seen, re-checkable from its own record.
    again = Evaluator(EvalSpec.from_dict(saved["spec"])).evaluate(np.array(saved["genome"]))
    assert again["fitness"] == pytest.approx(saved["fitness"], abs=1e-12)
    assert saved["fitness"] >= max(float(row["best"]) for row in _history(run_dir))


def test_stalled_cma_es_restarts_with_a_doubled_population(tmp_path: Path) -> None:
    config = EvolutionConfig(generations=40, stall_generations=5, popsize=4, seed=3)
    record = evolve(FLAT, config, tmp_path / "run")
    rows = _history(tmp_path / "run")
    restarts = [int(row["restart"]) for row in rows]
    popsizes = [int(row["popsize"]) for row in rows]
    assert record["restarts"] == restarts[-1] >= 1
    assert restarts == sorted(restarts)
    for restart, popsize in zip(restarts, popsizes, strict=True):
        assert popsize == min(4 * 2**restart, 4 * 8)
    # Each generation evaluated exactly its population.
    evaluations = [int(row["evaluations"]) for row in rows]
    assert np.diff(evaluations).tolist() == popsizes[1:]
    # The champion never gets worse across restarts.
    champions = [float(row["champion"]) for row in rows]
    assert champions == sorted(champions)
    assert record["fitness"] >= champions[-1]


def test_best_json_is_updated_while_the_run_is_going(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    snapshots = []
    original = EvaluationPool.evaluate

    def evaluate(self: EvaluationPool, *args: object, **kwargs: object):  # noqa: ANN202
        if (run_dir / "best.json").exists():
            snapshots.append(json.loads((run_dir / "best.json").read_text()))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EvaluationPool, "evaluate", evaluate)
    evolve(FLAT, EvolutionConfig(generations=4, popsize=4, seed=2), run_dir)
    assert snapshots, "best.json should exist before the run ends"
    assert all(snapshot["in_progress"] for snapshot in snapshots)
    fitnesses = [snapshot["fitness"] for snapshot in snapshots]
    assert fitnesses == sorted(fitnesses)


def test_stop_and_resume_reproduces_an_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EvolutionConfig(generations=14, stall_generations=5, popsize=4, seed=5)
    straight = evolve(FLAT, config, tmp_path / "straight")

    with monkeypatch.context() as patch:
        _stop_on_call(patch, 7)  # Ctrl-C during generation 6
        stopped = evolve(FLAT, config, tmp_path / "split")
    assert stopped["interrupted"] is True
    resumed = resume(tmp_path / "split")

    assert resumed["interrupted"] is False
    assert resumed["restarts"] == straight["restarts"]
    assert resumed["generations_completed"] == straight["generations_completed"] == 14
    split_rows = _history(tmp_path / "split")
    straight_rows = _history(tmp_path / "straight")
    # The search continues exactly where it stopped ...
    search = [c for c in FITNESS_COLUMNS if c != "champion"]
    assert [{k: row[k] for k in search} for row in split_rows] == [
        {k: row[k] for k in search} for row in straight_rows
    ]
    # ... and the champion is never worse: the check made at the stop can
    # only add a candidate (for example the CMA-ES mean at that moment).
    for split, plain in zip(split_rows, straight_rows, strict=True):
        assert float(split["champion"]) >= float(plain["champion"])
    assert resumed["fitness"] >= straight["fitness"]
    assert resumed["fitness"] >= stopped["fitness"]
    assert (tmp_path / "split" / "database-2.db").exists()


def test_resume_can_extend_a_finished_run_or_run_it_until_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    evolve(FLAT, EvolutionConfig(generations=3, popsize=4, seed=2), run_dir)
    with pytest.raises(ValueError, match="already has 3 generations"):
        resume(run_dir)

    extended = resume(run_dir, generations=5)
    assert extended["generations_completed"] == 5
    assert len(_history(run_dir)) == 5

    _stop_on_call(monkeypatch, 4)
    forever = resume(run_dir, generations=None)
    assert forever["interrupted"] is True
    assert forever["generations_completed"] == 8
    saved = json.loads((run_dir / "config.json").read_text())["evolution"]
    assert saved["generations"] is None
    assert saved["stall_generations"] == DEFAULT_STALL_GENERATIONS


def test_randomised_friction_champion_is_validated_during_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
    config = EvolutionConfig(
        generations=None, stall_generations=5, popsize=4, seed=4,
        friction_range=(0.3, 1.2), friction_samples=2,
    )
    _stop_on_call(monkeypatch, 12)
    record = evolve(spec, config, tmp_path / "run")
    assert record["interrupted"] is True
    assert set(record["terrains"]) == {
        "flat", "friction[0]=0.300", "friction[1]=0.750", "friction[2]=1.200",
    }
    again = Evaluator(spec).evaluate(np.array(record["genome"]), (0.3, 0.75, 1.2))
    assert again["fitness"] == pytest.approx(record["fitness"], abs=1e-12)


def test_checkpoint_holds_the_state_after_the_last_generation(tmp_path: Path) -> None:
    import pickle  # noqa: PLC0415

    run_dir = tmp_path / "run"
    evolve(FLAT, EvolutionConfig(generations=3, popsize=4, seed=2), run_dir)
    state = pickle.loads((run_dir / CHECKPOINT).read_bytes())  # noqa: S301
    assert isinstance(state, RunState)
    assert state.generation == 2
    assert len(state.asked) == len(state.fitnesses) == 4
    assert state.champion["fitness"] == json.loads((run_dir / "best.json").read_text())["fitness"]


def test_cli_forever_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "marathon"
    base = ["--out", str(tmp_path), "--name", "marathon", "--popsize", "4", "--workers", "1"]
    with monkeypatch.context() as patch:
        _stop_on_call(patch, 4)
        assert evolve_module.main([*base, "--forever"]) == 130
    out = capsys.readouterr().out
    assert "until Ctrl-C" in out
    assert f"--resume {run_dir}" in out
    saved = json.loads((run_dir / "config.json").read_text())["evolution"]
    assert saved["generations"] is None
    assert saved["stall_generations"] == DEFAULT_STALL_GENERATIONS

    with monkeypatch.context() as patch:
        _stop_on_call(patch, 3)
        assert evolve_module.main(["--resume", str(run_dir), "--workers", "1"]) == 130
    assert "Resuming after generation 2" in capsys.readouterr().out
    assert len(_history(run_dir)) == 5

    assert evolve_module.main(["--resume", str(tmp_path / "missing")]) == 2
    assert "nothing to resume" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # argparse: --forever and --generations exclude each other
        evolve_module.main([*base, "--name", "x", "--forever", "--generations", "5"])
    assert evolve_module.main([*base, "--name", "y", "--forever", "--stall-generations", "2"]) == 2
    assert "stall_generations" in capsys.readouterr().err
