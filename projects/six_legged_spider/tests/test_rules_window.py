"""The rules window (``SimConfig.rules_until_m``, user request 31 Oct): the body
and leg rules judged on the race, not on the whole 15 s rollout.

With the setting off nothing changes, on stored champions and in every record.
With it on, the fractions are of the steps from the start of each rule up to
the first step the core is that far ahead along the t = 0 heading (the race
clock's projection; the whole rollout if it never gets there), and the
whole-rollout values stay what they always were next to the window values.

The window tests use a controlled rollout: physics is replaced by a script of
core positions, clearances and leg gaps, so every number is computed by hand.
"""

import importlib.util
import json
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod import replay, report
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import (
    CHECKPOINT,
    EvalSpec,
    EvaluationPool,
    EvolutionConfig,
    evolve,
    resume,
)
from hexapod.morphology import MORPHOLOGIES
from hexapod.ppo import FitnessReward
from hexapod.replay import load_champion
from hexapod.simulation import (
    DEFAULT_RULES_PENALTY,
    FAILURE_FITNESS,
    LATERAL_WEIGHT,
    LEG_GAP_PENALTY,
    LEG_GAP_WEIGHT,
    LOW_BODY_PENALTY,
    LOW_BODY_WEIGHT,
    MIN_EVAL_SECONDS,
    NOMINAL,
    RULES_BODY_FROM_SECONDS,
    STAND_UP_SECONDS,
    WORST_RULES_COST,
    HexapodSim,
    RolloutResult,
    SimConfig,
    _WINDOW_RESULT_FIELDS,
)
from hexapod.terrain import TERRAINS

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
FLAT = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
STEPS = 750  # 15 s at 50 Hz
DT = 0.02
# The script's core moves 1 cm per control step, so after step k it is at
# 0.01 (k + 1) m; this line (just under 3 m, so rounding cannot move the
# crossing) is first reached after step 299.
LINE = 2.995
CROSSING_STEP = 299
WINDOW_STEPS = CROSSING_STEP + 1
BODY_FROM = round(RULES_BODY_FROM_SECONDS / DT) - 1  # step k reads the state at (k + 1) dt
OLD_RESULT_KEYS = {
    "duration", "forward", "lateral", "yaw", "mean_height", "min_clearance", "body_too_low",
    "upright", "diverged", "off_terrain", "time_to_3m", "measured_from", "min_leg_gap",
    "legs_too_close", "lane", "fitness", "speed",
}


class Still:
    """A controller that commands nothing (the script moves the robot)."""

    def reset(self) -> None:
        pass

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002
        return np.zeros(12)


def scripted(  # noqa: PLR0913
    monkeypatch: pytest.MonkeyPatch,
    *,
    until: float | None = LINE,
    penalty: float = DEFAULT_RULES_PENALTY,
    per_step: float = 0.01,
    low: tuple[int, ...] = (),
    close: tuple[int, ...] = (),
    from_start: bool = True,
    leg_rule: float | None = 0.01,
    lateral: float = 0.0,
) -> RolloutResult:
    """A 15 s rollout without physics: after control step k the core is
    ``per_step * (k + 1)`` ahead of its start, the body is at 1 cm in the steps
    ``low`` (5 cm otherwise), the closest legs at 0.5 cm in ``close`` (5 cm
    otherwise)."""
    sim = HexapodSim(MORPHOLOGIES["short"], TERRAINS["flat"], SimConfig(
        min_leg_gap=leg_rule, leg_gap_from_start=from_start,
        **({} if until is None else {"rules_until_m": until, "rules_penalty": penalty}),
    ))
    origin = sim.model.qpos0[:2].copy()
    forward, left = sim._heading()  # noqa: SLF001

    def advance(segments: object) -> None:  # noqa: ARG001
        k = sim._control_step  # noqa: SLF001
        sim.data.qpos[:2] = origin + per_step * (k + 1) * forward[:2] + lateral * left[:2]
        mujoco.mj_forward(sim.model, sim.data)
        sim.data.time = (k + 1) * sim.control_dt

    monkeypatch.setattr(sim, "_advance", advance)
    monkeypatch.setattr(sim, "body_clearance",
                        lambda: 0.01 if sim._control_step in low else 0.05)  # noqa: SLF001
    monkeypatch.setattr(sim, "leg_gap",
                        lambda: 0.005 if sim._control_step in close else 0.05)  # noqa: SLF001
    return sim.rollout(Still())


# --- with the setting off, nothing changes -------------------------------------------- #


def test_the_settings_are_written_only_when_the_rules_window_is_on() -> None:
    assert "rules_until_m" not in SimConfig().to_dict()
    assert "rules_penalty" not in SimConfig().to_dict()
    assert SimConfig(rules_until_m=3.0).to_dict()["rules_until_m"] == 3.0
    # The strength goes with the window, default or not: a later change of the
    # default cannot change what a stored run was scored with.
    assert SimConfig(rules_until_m=3.0).to_dict()["rules_penalty"] == DEFAULT_RULES_PENALTY
    assert SimConfig(rules_until_m=3.0, rules_penalty=7.0).to_dict()["rules_penalty"] == 7.0


def test_a_config_round_trips(tmp_path: Path) -> None:
    on = replace(FLAT, sim=SimConfig(rules_until_m=3.0, rules_penalty=7.0))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(on.to_dict()))
    assert EvalSpec.from_dict(json.loads(path.read_text())) == on
    assert EvalSpec.from_dict(FLAT.to_dict()) == FLAT
    assert set(FLAT.to_dict()["sim"]).isdisjoint({"rules_until_m", "rules_penalty"})


def test_old_files_load(tmp_path: Path) -> None:
    """A config written before the setting has neither key; a stored best.json
    loads and its records have exactly the old keys."""
    old = FLAT.to_dict()
    assert EvalSpec.from_dict(old).sim.rules_until_m is None
    run = RUNS / "fast-l-robust"
    if not (run / "best.json").exists():
        pytest.skip("stored run absent")
    spec, genome = load_champion(run)
    assert spec.sim.rules_until_m is None
    assert len(genome) > 0
    record = json.loads((run / "best.json").read_text())
    assert "rules_until_m" not in record["spec"]["sim"]
    assert spec.to_dict()["sim"] == record["spec"]["sim"]


def test_old_pickles_read_the_plain_defaults() -> None:
    """Checkpoints pickled before the fields existed: the instance has no such
    attribute, the class default answers, and nothing compares or writes
    differently."""
    old_config, old_result = SimConfig(), HexapodSim().rollout(Still())
    for instance, names in ((old_config, ("rules_until_m", "rules_penalty")),
                            (old_result, _WINDOW_RESULT_FIELDS)):
        for name in names:
            del instance.__dict__[name]
    config, result = pickle.loads(pickle.dumps((old_config, old_result)))  # noqa: S301
    assert config == SimConfig()
    assert config.rules_until_m is None
    assert config.to_dict() == SimConfig().to_dict()
    assert result.rules_until_m is None
    assert set(result.to_dict()) == OLD_RESULT_KEYS
    assert result.fitness == HexapodSim().rollout(Still()).fitness


def test_a_result_without_the_window_keeps_its_record() -> None:
    result = HexapodSim().rollout(Still())
    assert result.rules_until_m is None
    assert set(result.to_dict()) == OLD_RESULT_KEYS


@pytest.mark.parametrize("run", ["race-ds-legs", "fast-l-robust"])
def test_stored_champions_replay_bit_identically_with_the_setting_off(run: str) -> None:
    path = RUNS / run / "best.json"
    if not path.exists():
        pytest.skip(f"{run} absent")
    record = json.loads(path.read_text())
    spec = EvalSpec.from_dict(record["spec"])
    assert spec.sim.rules_until_m is None
    genome = np.asarray(record["genome"], dtype=float)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    scenarios = record["validation_scenarios"]
    key = next(iter(record["terrains"]))
    name, _, index = key.partition("#")
    scenario = evolve_module.Scenario.from_dict(scenarios[int(index)]) if index else NOMINAL
    sim = HexapodSim(spec.morphology, spec.terrain(name), spec.sim)
    result = sim.rollout(make_controller(spec.controller, params, sim.control_dt), spec.duration,
                         scenario=scenario)
    stored = record["terrains"][key]
    fresh = result.to_dict()
    assert set(fresh) - set(stored) <= {"lane"}  # the field of 29 Oct, older records lack it
    assert set(stored) <= set(fresh)
    for field, value in stored.items():
        assert fresh[field] == value, (run, key, field)


def test_the_window_only_reads_the_robot() -> None:
    """Same physics with the setting on (bit for bit): forward, the race clock
    and the whole-rollout rule values; only the score and the window differ."""
    path = RUNS / "race-ds-legs" / "best.json"
    if not path.exists():
        pytest.skip("race-ds-legs absent")
    record = json.loads(path.read_text())
    spec = EvalSpec.from_dict(record["spec"])
    params = encoding_for(spec.controller, spec.symmetry).decode(np.asarray(record["genome"]))
    results = []
    # This early champion walks about 1.5 m in 15 s: the line is at 1 m.
    for config in (spec.sim, replace(spec.sim, rules_until_m=1.0)):
        sim = HexapodSim(spec.morphology, spec.terrain("race"), config)
        controller = make_controller(spec.controller, params, sim.control_dt)
        results.append(sim.rollout(controller, spec.duration))
    off, on = results
    for field in ("forward", "lateral", "yaw", "mean_height", "time_to_3m", "duration",
                  "min_clearance", "body_too_low", "min_leg_gap", "legs_too_close", "upright"):
        assert getattr(on, field) == getattr(off, field), field
    assert on.window_reached is True
    assert 0 < on.window_seconds < on.duration


# --- the arithmetic of the window ------------------------------------------------------ #


def test_the_window_ends_at_the_first_step_past_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    result = scripted(monkeypatch)
    assert result.window_reached is True
    assert result.window_seconds == pytest.approx(WINDOW_STEPS * DT)
    assert result.rules_until_m == LINE
    assert result.window_body_too_low == 0
    assert result.window_legs_too_close == 0
    assert result.window_min_clearance == 0.05
    assert result.window_min_leg_gap == 0.05
    # A rollout still lasts 15 s and distance still pays over all of it.
    assert result.duration == pytest.approx(MIN_EVAL_SECONDS)
    assert result.forward == pytest.approx(0.01 * STEPS)
    assert result.fitness == pytest.approx(0.01 * STEPS)


def test_fractions_are_of_the_window_and_the_whole_values_stay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    low = tuple(range(100, 105))  # 5 steps, inside the window and after the stand-up second
    close = tuple(range(200, 203))  # 3 steps
    result = scripted(monkeypatch, low=low, close=close, penalty=3.0)
    assert result.window_body_too_low == pytest.approx(5 / (WINDOW_STEPS - BODY_FROM))
    assert result.window_legs_too_close == pytest.approx(3 / WINDOW_STEPS)  # legs from t = 0
    assert result.body_too_low == pytest.approx(5 / (STEPS - round(STAND_UP_SECONDS / DT)))
    assert result.legs_too_close == pytest.approx(3 / STEPS)
    assert result.window_min_clearance == 0.01
    assert result.min_clearance == 0.01
    assert result.window_min_leg_gap == 0.005
    expected = 0.01 * STEPS - 3.0 * (
        LOW_BODY_PENALTY + LOW_BODY_WEIGHT * result.window_body_too_low
        + LEG_GAP_PENALTY + LEG_GAP_WEIGHT * result.window_legs_too_close
    )
    assert result.fitness == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "counted"),
    [
        ({"low": (CROSSING_STEP,)}, True),  # the crossing step is the window's last
        ({"low": (CROSSING_STEP + 1,)}, False),
        ({"low": (400, 500, 749)}, False),
        ({"low": (BODY_FROM,)}, True),  # the body rule's first step
        ({"close": (CROSSING_STEP,)}, True),
        ({"close": (CROSSING_STEP + 1,)}, False),
        ({"close": (0,)}, True),  # from t = 0 with leg_gap_from_start
    ],
)
def test_a_breach_before_the_line_counts_and_one_after_does_not(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, counted: bool,  # noqa: FBT001
) -> None:
    result = scripted(monkeypatch, **kwargs)
    window = result.window_body_too_low + result.window_legs_too_close
    assert (window > 0) is counted
    assert (result.fitness < 0.01 * STEPS - 1e-9) is counted


def test_a_breach_after_the_line_still_shows_in_the_whole_rollout_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = scripted(monkeypatch, low=(400,), close=(500,))
    assert result.body_too_low > 0
    assert result.legs_too_close > 0
    assert result.min_clearance == 0.01
    assert result.min_leg_gap == 0.005
    assert result.window_min_clearance == 0.05
    assert result.window_min_leg_gap == 0.05
    # The same breach under the old scoring would have cost something.
    assert replace(result, rules_until_m=None).fitness < result.fitness


def test_the_first_judged_state_is_at_the_stated_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step k reads the state after advancing, at (k + 1) dt: the constant says
    when the first judged state is, not which step."""
    times: list[float] = []
    sim = HexapodSim(MORPHOLOGIES["short"], TERRAINS["flat"], SimConfig(rules_until_m=LINE))
    original = sim.body_clearance

    def spy() -> float:
        times.append(float(sim.data.time))
        return original()

    monkeypatch.setattr(sim, "body_clearance", spy)
    sim.rollout(Still())
    assert times[0] == pytest.approx(RULES_BODY_FROM_SECONDS)


def test_the_settle_is_not_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    assert BODY_FROM > 0
    result = scripted(monkeypatch, low=tuple(range(BODY_FROM)))
    assert result.window_body_too_low == 0
    assert result.window_min_clearance == 0.05
    assert result.fitness == pytest.approx(0.01 * STEPS)


def test_the_body_rule_starts_before_the_stand_up_second(monkeypatch: pytest.MonkeyPatch) -> None:
    assert RULES_BODY_FROM_SECONDS < STAND_UP_SECONDS
    step = BODY_FROM + 1
    result = scripted(monkeypatch, low=(step,))
    assert result.window_body_too_low > 0
    # The whole-rollout value keeps its old start: this step is before it.
    assert result.body_too_low == 0


def test_the_leg_rule_follows_leg_gap_from_start(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_up = round(STAND_UP_SECONDS / DT)
    late = scripted(monkeypatch, from_start=False, close=(stand_up - 1,))
    assert late.window_legs_too_close == 0
    assert late.fitness == pytest.approx(0.01 * STEPS)
    judged = scripted(monkeypatch, from_start=False, close=(stand_up,))
    assert judged.window_legs_too_close == pytest.approx(1 / (WINDOW_STEPS - stand_up))
    early = scripted(monkeypatch, from_start=True, close=(0,))
    assert early.window_legs_too_close == pytest.approx(1 / WINDOW_STEPS)


def test_never_reaching_the_line_uses_the_whole_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    result = scripted(monkeypatch, per_step=0.001, low=(600,), close=(700,), penalty=2.0)
    assert result.window_reached is False
    assert result.window_seconds == pytest.approx(MIN_EVAL_SECONDS)
    assert result.window_body_too_low == pytest.approx(1 / (STEPS - BODY_FROM))
    assert result.window_legs_too_close == pytest.approx(1 / STEPS)
    assert result.window_min_clearance == 0.01
    assert result.window_min_leg_gap == 0.005
    assert result.fitness == pytest.approx(0.001 * STEPS - 2.0 * (
        LOW_BODY_PENALTY + LOW_BODY_WEIGHT * result.window_body_too_low
        + LEG_GAP_PENALTY + LEG_GAP_WEIGHT * result.window_legs_too_close
    ))


def test_a_line_passed_before_the_rule_starts_leaves_an_empty_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = scripted(monkeypatch, until=0.005, from_start=False, low=(0, 300), close=(0, 300))
    assert result.window_reached is True
    assert result.window_body_too_low == 0
    assert result.window_legs_too_close == 0
    assert result.window_min_clearance is None
    assert result.window_min_leg_gap is None
    assert result.fitness == pytest.approx(0.01 * STEPS)


def test_the_window_uses_the_projection_on_the_start_heading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sideways motion does not move the line (as the race clock), and the
    other fitness terms are untouched."""
    result = scripted(monkeypatch, lateral=5.0)
    assert result.window_seconds == pytest.approx(WINDOW_STEPS * DT)
    assert result.fitness == pytest.approx(0.01 * STEPS - LATERAL_WEIGHT * 5.0)


def test_the_leg_rule_can_be_off_and_still_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    result = scripted(monkeypatch, leg_rule=None, close=(5,))
    assert result.window_legs_too_close == 0
    assert result.window_min_leg_gap is None  # not measured: nothing asked for it
    assert result.fitness == pytest.approx(0.01 * STEPS)
    sim = HexapodSim(config=SimConfig(rules_until_m=0.5))
    measured = sim.rollout(Still(), measure_legs=True)
    assert measured.window_legs_too_close == 0
    assert measured.window_min_leg_gap is not None


def test_a_failed_rollout_scores_below_the_worst_breach(monkeypatch: pytest.MonkeyPatch) -> None:
    sim = HexapodSim(MORPHOLOGIES["short"], TERRAINS["flat"], SimConfig(rules_until_m=LINE))

    def advance(segments: object) -> None:  # noqa: ARG001
        sim.data.qvel[0] = 1e6

    monkeypatch.setattr(sim, "_advance", advance)
    result = sim.rollout(Still())
    assert result.failed
    assert result.fitness == FAILURE_FITNESS - DEFAULT_RULES_PENALTY * WORST_RULES_COST
    assert result.to_dict()["fitness"] == result.fitness
    json.dumps(result.to_dict())


def test_without_the_window_a_failure_still_scores_the_old_constant() -> None:
    fallen = RolloutResult(
        duration=2.0, forward=0.0, lateral=0.0, yaw=0.0, mean_height=0.0, min_clearance=0.0,
        body_too_low=1.0, upright=False, diverged=False,
    )
    assert fallen.fitness == FAILURE_FITNESS == -1.0


def _fallen(penalty: float) -> RolloutResult:
    return RolloutResult(
        duration=2.0, forward=0.0, lateral=0.0, yaw=0.0, mean_height=0.0, min_clearance=0.0,
        body_too_low=1.0, upright=False, diverged=False, rules_until_m=3.0, rules_penalty=penalty,
    )


def test_a_robot_that_keeps_walking_beats_one_that_falls() -> None:
    """The ordering the score must not invert: however badly a robot breaks the
    rules, falling over never pays, as long as it does not walk backwards or
    spin past the old failure score (the same limit as without the window)."""
    for penalty in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 100.0):
        for low, close, forward in product((0.0, 0.01, 0.5, 1.0), (0.0, 0.01, 0.5, 1.0),
                                           (-1.0, 0.0, 0.5, 17.0)):
            walking = replace(_clean(forward), rules_penalty=penalty, window_body_too_low=low,
                              window_legs_too_close=close)
            assert walking.fitness >= _fallen(penalty).fitness


def test_every_record_stays_json_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    result = scripted(monkeypatch, until=0.005, from_start=False)
    json.dumps(result.to_dict(), allow_nan=False)
    record = result.to_dict()
    assert record["rules_until_m"] == 0.005
    assert record["rules_penalty"] == DEFAULT_RULES_PENALTY


# --- a knock must cost more than a little speed ---------------------------------------- #


def _clean(forward: float) -> RolloutResult:
    return RolloutResult(
        duration=15.0, forward=forward, lateral=0.0, yaw=0.0, mean_height=0.2,
        min_clearance=0.05, body_too_low=0.0, upright=True, diverged=False,
        min_leg_gap=0.05, rules_until_m=3.0, rules_penalty=DEFAULT_RULES_PENALTY,
        window_reached=True, window_seconds=3.0, window_min_clearance=0.05,
        window_min_leg_gap=0.05,
    )


def test_one_knock_loses_to_a_clean_gait_five_percent_slower() -> None:
    """At the speed of the fastest run (about 17 m in 15 s), a single knock of
    one control step in a 3 s race loses to a clean gait 5 % slower."""
    forward = 17.0
    knock = replace(_clean(forward), window_min_leg_gap=-0.001,
                    window_legs_too_close=1 / 150)
    assert knock.fitness < _clean(0.95 * forward).fitness


def test_more_breaches_cost_more() -> None:
    """The gradient: within one rule the fraction term still orders the gaits."""
    few = replace(_clean(17.0), window_legs_too_close=0.02)
    many = replace(_clean(17.0), window_legs_too_close=0.04)
    assert many.fitness < few.fitness < _clean(17.0).fitness


# --- evolution with the setting on ------------------------------------------------------ #

RULES = replace(FLAT, sim=SimConfig(min_leg_gap=0.01, leg_gap_from_start=True,
                                    rules_until_m=0.3, rules_penalty=3.0))
RESTARTING = EvolutionConfig(generations=16, stall_generations=5, popsize=4, seed=5)


def _search(run_dir: Path) -> list[str]:
    return (run_dir / "history.csv").read_text().splitlines()


def _searched(run_dir: Path) -> list[tuple[str, ...]]:
    rows = [line.split(",") for line in _search(run_dir)]
    header = rows[0]
    keep = [header.index(c) for c in ("generation", "evaluations", "best", "mean", "worst",
                                      "best_ever", "sigma", "restart", "popsize")]
    return [tuple(row[i] for i in keep) for row in rows]


@pytest.fixture(scope="module")
def straight(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("rules-straight") / "run"
    evolve(RULES, RESTARTING, run_dir)
    return run_dir


def _stop_on_nth(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, n: int) -> None:
    original = getattr(owner, name)
    calls = {"n": 0}

    def wrapped(*args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == n:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, wrapped)


def test_a_run_stores_the_setting_and_its_records_say_so(straight: Path) -> None:
    saved = json.loads((straight / "config.json").read_text())
    assert saved["spec"]["sim"]["rules_until_m"] == 0.3
    assert saved["spec"]["sim"]["rules_penalty"] == 3.0
    record = json.loads((straight / "best.json").read_text())
    terrain = next(iter(record["terrains"].values()))
    assert terrain["rules_until_m"] == 0.3
    assert "window_legs_too_close" in terrain


def test_resume_is_exact_in_this_process(
    straight: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, EvaluationPool, "evaluate", 9)
        stopped = evolve(RULES, RESTARTING, run_dir)
    assert stopped["interrupted"] is True
    assert resume(run_dir)["finished"] is True
    assert _searched(run_dir) == _searched(straight)


def test_resume_is_exact_in_a_new_process(
    straight: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "split"
    with monkeypatch.context() as patch:
        _stop_on_nth(patch, EvaluationPool, "evaluate", 13)
        evolve(RULES, RESTARTING, run_dir)
    code = (f"from pathlib import Path; from hexapod.evolve import resume; "
            f"resume(Path({str(run_dir)!r}))")
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(PROJECT)}
    assert (run_dir / CHECKPOINT).exists()
    subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, check=True,
                   capture_output=True)
    assert _searched(run_dir) == _searched(straight)


@pytest.fixture(scope="module")
def parent(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("rules-parent") / "run"
    evolve(FLAT, EvolutionConfig(generations=2, popsize=4, seed=2), run_dir)
    return run_dir


@pytest.fixture(scope="module")
def rules_parent(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("rules-parent-on") / "run"
    evolve(RULES, EvolutionConfig(generations=2, popsize=4, seed=2), run_dir)
    return run_dir


def _branch(parent_dir: Path, out: Path, *extra: str) -> dict:
    args = ["--branch-from", str(parent_dir), "--out", str(out), "--generations", "1",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 0
    return json.loads((out / f"{parent_dir.name}-branch" / "config.json").read_text())


def test_a_branch_inherits_the_setting(rules_parent: Path, tmp_path: Path) -> None:
    saved = _branch(rules_parent, tmp_path)
    assert saved["spec"]["sim"]["rules_until_m"] == 0.3
    assert saved["spec"]["sim"]["rules_penalty"] == 3.0
    assert not any("rules" in key for key in saved["branched_from"]["changes"])


def test_a_branch_can_set_it_on_a_parent_without_it(parent: Path, tmp_path: Path) -> None:
    saved = _branch(parent, tmp_path, "--rules-until", "3", "--rules-penalty", "4")
    assert saved["spec"]["sim"]["rules_until_m"] == 3.0
    assert saved["spec"]["sim"]["rules_penalty"] == 4.0
    assert saved["branched_from"]["changes"]["spec.sim.rules_until_m"] == [None, 3.0]


def test_a_branch_can_change_or_drop_it(rules_parent: Path, tmp_path: Path) -> None:
    changed = _branch(rules_parent, tmp_path / "a", "--rules-penalty", "5")
    assert changed["spec"]["sim"]["rules_penalty"] == 5.0
    assert changed["spec"]["sim"]["rules_until_m"] == 0.3
    dropped = _branch(rules_parent, tmp_path / "b", "--rules-until", "off")
    assert "rules_until_m" not in dropped["spec"]["sim"]
    assert "rules_penalty" not in dropped["spec"]["sim"]


# --- validation ------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rules_until_m": 0.0},
        {"rules_until_m": -1.0},
        {"rules_until_m": float("nan")},
        {"rules_until_m": float("inf")},
        {"rules_until_m": True},
        {"rules_until_m": "3"},
        {"rules_until_m": 1000.0},
        {"rules_until_m": 3.0, "rules_penalty": 0.0},
        {"rules_until_m": 3.0, "rules_penalty": -1.0},
        {"rules_until_m": 3.0, "rules_penalty": float("nan")},
        {"rules_until_m": 3.0, "rules_penalty": True},
        {"rules_until_m": 3.0, "rules_penalty": 1e6},
        {"rules_penalty": 7.0},  # a strength without a window does nothing: refused
    ],
)
def test_bad_settings_are_refused(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="rules_"):
        SimConfig(**kwargs)


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--rules-until", "0"], "rules_until_m"),
        (["--rules-until", "-3"], "rules_until_m"),
        (["--rules-until", "3", "--rules-penalty", "0"], "rules_penalty"),
        (["--rules-penalty", "3"], "--rules-until"),
    ],
)
def test_the_cli_refuses_them_before_writing_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str], message: str,
) -> None:
    args = ["--name", "bad", "--out", str(tmp_path), "--generations", "1", "--workers", "1",
            "--terrains", "flat", *flags]
    assert evolve_module.main(args) == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


def test_the_cli_refuses_a_word_that_is_not_a_distance(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        evolve_module.main(["--name", "bad", "--out", str(tmp_path), "--rules-until", "far"])
    assert stop.value.code == 2
    assert not (tmp_path / "bad").exists()


def _branch_args(parent: Path, tmp_path: Path, *flags: str) -> list[str]:
    return ["--branch-from", str(parent), "--out", str(tmp_path), "--name", "kid",
            "--generations", "1", "--workers", "1", *flags]


def test_a_window_without_legs_from_start_says_so(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A branch of a run with the leg rule from 1 s inherits that: the window then
    leaves the legs unjudged for about a quarter of a race, and the CLI says so."""
    assert not json.loads((parent / "config.json").read_text())["spec"]["sim"]["leg_gap_from_start"]
    assert evolve_module.main(_branch_args(
        parent, tmp_path, "--rules-until", "0.3", "--min-leg-gap", "0.01")) == 0
    assert "--legs-from-start" in capsys.readouterr().out
    saved = json.loads((tmp_path / "kid" / "config.json").read_text())["spec"]["sim"]
    assert saved["rules_until_m"] == 0.3


def test_legs_from_start_on_a_branch_silences_the_note_and_is_stored(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert evolve_module.main(_branch_args(
        parent, tmp_path, "--rules-until", "0.3", "--min-leg-gap", "0.01", "--legs-from-start")) == 0
    assert "--legs-from-start" not in capsys.readouterr().out
    saved = json.loads((tmp_path / "kid" / "config.json").read_text())["spec"]["sim"]
    assert saved["leg_gap_from_start"] is True


def test_no_window_no_note(
    parent: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert evolve_module.main(_branch_args(parent, tmp_path)) == 0
    assert "--legs-from-start" not in capsys.readouterr().out


def test_the_ppo_reward_refuses_a_window_it_cannot_telescope() -> None:
    with pytest.raises(ValueError, match="rules_until_m"):
        FitnessReward(HexapodSim(config=SimConfig(rules_until_m=3.0)))


# --- what replay, report and heldout say ------------------------------------------------ #


def _after_the_line_only() -> RolloutResult:
    """Clean up to the line, breaking both rules after it."""
    return replace(_clean(17.0), min_clearance=0.005, body_too_low=0.1, min_leg_gap=-0.01,
                   legs_too_close=0.1, time_to_3m=3.0)


def _inside_the_window() -> RolloutResult:
    return replace(_clean(17.0), window_min_clearance=0.005, window_body_too_low=0.1,
                   window_min_leg_gap=-0.01, window_legs_too_close=0.1, time_to_3m=3.0)


def test_the_judged_values_are_the_window_values() -> None:
    after, inside = _after_the_line_only(), _inside_the_window()
    assert after.judged_body_too_low == 0
    assert after.judged_legs_too_close == 0
    assert after.judged_min_clearance == 0.05
    assert after.judged_min_leg_gap == 0.05
    assert inside.judged_body_too_low == 0.1
    assert inside.judged_min_leg_gap == -0.01
    old = replace(after, rules_until_m=None)
    assert old.judged_body_too_low == old.body_too_low
    assert old.judged_min_clearance == old.min_clearance
    assert old.judged_legs_too_close == old.legs_too_close
    assert old.judged_min_leg_gap == old.min_leg_gap


def test_report_marks_only_what_the_window_judged() -> None:
    assert "*" not in report._cell(_after_the_line_only(), race=True)  # noqa: SLF001
    assert "!" not in report._cell(_after_the_line_only(), race=True)  # noqa: SLF001
    assert "*" in report._cell(_inside_the_window(), race=True)  # noqa: SLF001
    assert "!" in report._cell(_inside_the_window(), race=True)  # noqa: SLF001
    old = replace(_after_the_line_only(), rules_until_m=None)
    assert "*!" in report._cell(old, race=True)  # noqa: SLF001


def test_report_describes_the_window(rules_parent: Path, parent: Path) -> None:
    assert "rules until 0.3 m" in report._describe(rules_parent)  # noqa: SLF001
    assert "rules until" not in report._describe(parent)  # noqa: SLF001


def test_replay_says_what_the_columns_cover(
    rules_parent: Path, parent: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    assert replay.main([str(rules_parent), "--terrains", "flat"]) == 0
    out = capsys.readouterr().out
    assert "from 0.26 s up to 0.3 m" in out
    assert "after the first 1 s" not in out.splitlines()[0]
    assert "whole rollout" in out
    assert replay.main([str(parent), "--terrains", "flat"]) == 0
    old = capsys.readouterr().out
    assert "whole rollout" not in old
    assert "after the first 1 s" in old


def replace_label(row: tuple, label: str) -> tuple:
    return (label, *row[1:])


def _heldout():  # noqa: ANN202
    path = PROJECT / "experiments" / "heldout.py"
    spec = importlib.util.spec_from_file_location("heldout_for_rules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_heldout_rows_carry_the_judged_values(rules_parent: Path, parent: Path) -> None:
    heldout = _heldout()
    job = ("x", str(rules_parent), {}, "flat", NOMINAL)
    row = heldout.evaluate(job)
    spec, genome = load_champion(rules_parent)
    sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    result = sim.rollout(make_controller(spec.controller, params, sim.control_dt),
                         heldout.DURATION, measure_legs=True)
    assert row[2] == result.judged_body_too_low
    assert row[3] == result.judged_min_clearance
    assert row[7] == result.judged_min_leg_gap
    assert len(row) == 9  # the row shape tests/test_course_evolve.py pins
    assert heldout.evaluate(("x", str(parent), {}, "flat", NOMINAL))[2] >= 0


def test_heldout_says_which_runs_are_judged_on_the_window(
    rules_parent: Path, parent: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heldout = _heldout()
    monkeypatch.setattr(heldout, "LAB_RUNS", {"on": (str(rules_parent), {}),
                                              "off": (str(parent), {})})
    assert heldout._rules_window("on") == 0.3  # noqa: SLF001
    assert heldout._rules_window("off") is None  # noqa: SLF001
    row = ("on", "flat", 0.0, 0.05, 0.0, 3.0, False, 0.05, 1.0)
    heldout._print_course_table(  # noqa: SLF001
        [row], ["on"], [], TERRAINS["race"], "test",
    )
    assert "cover the rules window" in capsys.readouterr().out
    heldout._print_course_table(  # noqa: SLF001
        [replace_label(row, "off")], ["off"], [], TERRAINS["race"], "test",
    )
    assert "cover the rules window" not in capsys.readouterr().out


def test_heldout_old_block_says_which_runs_are_judged_on_the_window(
    rules_parent: Path, parent: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heldout = _heldout()
    monkeypatch.setattr(heldout, "RUNS", {"on": (str(rules_parent), {}),
                                          "off": (str(parent), {})})

    def rows(label: str) -> list[tuple]:
        return [(label, terrain, 0.0, 0.05, 0.0, 3.0, False, 0.05, None)
                for terrain in heldout.TERRAIN_NAMES for _ in range(13)]

    heldout._print_old_block(rows("on"), ["on"])  # noqa: SLF001
    out = capsys.readouterr().out
    assert "cover the rules window" in out
    assert "on (up to 0.3 m)" in out
    heldout._print_old_block(rows("off"), ["off"])  # noqa: SLF001
    assert "cover the rules window" not in capsys.readouterr().out


def test_the_champion_printout_says_the_window(
    straight: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    record = json.loads((straight / "best.json").read_text())
    evolve_module._print_champion(record, straight)  # noqa: SLF001
    out = capsys.readouterr().out
    assert "up to 0.3 m" in out


# --- the settle ------------------------------------------------------------------------- #


def test_the_settle_constant_is_pinned() -> None:
    """Changing it changes the score of every run made with the window: see
    METHODOLOGY 9.18 for the measurement behind it."""
    assert RULES_BODY_FROM_SECONDS == 0.26


def _stand(terrain: str, knee: float) -> RolloutResult:
    """A robot holding one pose on the datasheet servo, 15 s, the window at 3 m."""
    body = replace(MORPHOLOGIES["short"], knee_rotation_deg=45, upper_leg_bricks=2,
                   spine_spacer_bricks=2)  # the race body (runs/race-ds-legs)
    sim = HexapodSim(body, TERRAINS[terrain], SimConfig(
        min_leg_gap=0.01, leg_gap_from_start=True, servo_kp=13.0, servo_kv=0.23,
        servo_torque_limit=1.32, rules_until_m=3.0,
    ))
    return sim.rollout(_Pose(knee))


class _Pose:
    """Holds every hip at 0 and every knee at ``knee``."""

    def __init__(self, knee: float) -> None:
        self.target = np.tile([0.0, knee], 6)

    def reset(self) -> None:
        pass

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002
        return self.target


@pytest.mark.parametrize("terrain", ["race", "flat"])
def test_a_robot_standing_on_its_legs_is_not_flagged(terrain: str) -> None:
    """Standing still does not trip the settle. (The all-zero pose is another
    matter on the mat: METHODOLOGY 9.18; it sits about 1 cm above the bump
    tops for the whole rollout, whichever step the rule starts at.)"""
    result = _stand(terrain, -0.2)
    assert result.window_reached is False
    assert result.window_body_too_low == 0
    assert result.window_legs_too_close == 0
    assert result.fitness == pytest.approx(
        result.forward - LATERAL_WEIGHT * abs(result.lateral) - 0.2 * abs(result.yaw),
    )
