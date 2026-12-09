"""The leg-gap rule: neighbouring legs must not hit each other."""

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod import replay
from hexapod.controller import GaitEncoding, OscillatorController
from hexapod.evolve import EvalSpec, EvolutionConfig, evolve
from hexapod.morphology import MORPHOLOGIES
from hexapod.simulation import (
    FAILURE_FITNESS,
    LEG_GAP_PENALTY,
    LEG_GAP_RANGE,
    LEG_GAP_WEIGHT,
    STAND_UP_SECONDS,
    HexapodSim,
    SimConfig,
)
from hexapod.terrain import TERRAINS


def _gene(value: float, low: float, high: float) -> float:
    return 2 * (value - low) / (high - low) - 1


@pytest.fixture(scope="module")
def big_strides() -> OscillatorController:
    """The tripod prior with the widest hip swing: neighbouring legs collide."""
    encoding = GaitEncoding("bilateral")
    genome = encoding.prior()
    for row in ("row1", "row2", "row3"):
        genome[encoding.gene_names.index(f"hip_amp_{row}")] = _gene(1.3, 0, 1.3)
    return OscillatorController(encoding.decode(genome))


def _rest(sim: HexapodSim) -> None:
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)


def test_leg_gap_at_rest_is_the_space_between_the_feet() -> None:
    sim = HexapodSim()
    _rest(sim)
    # Leg rows 0.15 m apart, foot bricks 0.10 m wide.
    assert sim.leg_gap() == pytest.approx(0.05, abs=1e-3)
    wide = HexapodSim(MORPHOLOGIES["short_wide_spine"])
    _rest(wide)
    assert wide.leg_gap() == pytest.approx(LEG_GAP_RANGE)  # 0.15 m, capped


def test_leg_gap_is_the_smallest_distance_between_legs_of_one_side(
    big_strides: OscillatorController,
) -> None:
    sim = HexapodSim()
    names = {g: sim.model.geom(g).name for g in range(sim.model.ngeom)}
    checked = []

    def brute_force(s: HexapodSim) -> None:
        if len(checked) >= 5 or s.data.time < 3.0:
            return
        best = np.inf
        for a, b in (("L1", "L2"), ("L2", "L3"), ("L1", "L3"),
                     ("R1", "R2"), ("R2", "R3"), ("R1", "R3")):
            for ga, name_a in names.items():
                for gb, name_b in names.items():
                    if (name_a.startswith(f"robot1_{a}_") and name_b.startswith(f"robot1_{b}_")
                            and not (name_a.endswith("hip_stator")
                                     and name_b.endswith("hip_stator"))):
                        best = min(best, mujoco.mj_geomDistance(
                            s.model, s.data, ga, gb, LEG_GAP_RANGE, np.zeros(6)))
        checked.append((s.leg_gap(), best))

    sim.rollout(big_strides, on_step=brute_force)
    assert len(checked) == 5
    for fast, slow in checked:
        assert fast == pytest.approx(slow, abs=1e-12)


def test_measuring_the_legs_does_not_change_the_walk(big_strides: OscillatorController) -> None:
    sim = HexapodSim()
    plain = sim.rollout(big_strides)
    measured = sim.rollout(big_strides, measure_legs=True)
    assert plain.min_leg_gap is None
    assert measured.min_leg_gap is not None
    assert replace(measured, min_leg_gap=None) == plain


def test_legs_too_close_cost_like_a_low_body(big_strides: OscillatorController) -> None:
    sim = HexapodSim(config=SimConfig(min_leg_gap=0.01))
    gaps = []
    ruled = sim.rollout(big_strides, on_step=lambda s: gaps.append(s.leg_gap()))
    free = HexapodSim().rollout(big_strides)

    after_stand_up = np.array(gaps[round(STAND_UP_SECONDS / sim.control_dt):])
    assert ruled.legs_too_close == pytest.approx(np.mean(after_stand_up < 0.01))
    assert ruled.legs_too_close > 0  # wide strides make neighbouring legs collide
    assert ruled.min_leg_gap == pytest.approx(after_stand_up.min())
    assert ruled.forward == free.forward  # the rule only scores, it changes no physics
    assert free.fitness - ruled.fitness == pytest.approx(
        LEG_GAP_PENALTY + LEG_GAP_WEIGHT * ruled.legs_too_close)


def test_a_wider_spine_keeps_the_legs_apart(big_strides: OscillatorController) -> None:
    narrow = HexapodSim(config=SimConfig(min_leg_gap=0.01)).rollout(big_strides)
    wide = HexapodSim(MORPHOLOGIES["short_wide_spine"],
                      config=SimConfig(min_leg_gap=0.01)).rollout(big_strides)
    assert wide.min_leg_gap > narrow.min_leg_gap
    assert wide.legs_too_close < narrow.legs_too_close


@pytest.mark.parametrize("value", [-0.01, 0.5, True, float("nan")])
def test_min_leg_gap_is_validated(value: object) -> None:
    with pytest.raises(ValueError, match="min_leg_gap"):
        SimConfig(min_leg_gap=value)
    with pytest.raises(ValueError, match="leg_gap_from_start"):
        SimConfig(leg_gap_from_start=1)


# --- command line, old runs, replay ---------------------------------------------------- #


def test_new_runs_check_the_legs_by_default(tmp_path: Path) -> None:
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "default"]) == 0
    assert evolve_module.main([*common, "--name", "wider", "--min-leg-gap", "0.03"]) == 0
    assert evolve_module.main([*common, "--name", "off", "--min-leg-gap", "off"]) == 0

    def rule(name: str) -> float | None:
        return json.loads((tmp_path / name / "config.json").read_text())["spec"]["sim"][
            "min_leg_gap"]

    assert rule("default") == evolve_module.DEFAULT_MIN_LEG_GAP
    assert rule("wider") == 0.03
    assert rule("off") is None
    best = json.loads((tmp_path / "default" / "best.json").read_text())
    assert all(r["min_leg_gap"] is not None for r in best["terrains"].values())


def test_cli_rejects_a_bad_leg_gap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        evolve_module.main(["--out", str(tmp_path), "--min-leg-gap", "wide"])
    assert "expected metres or 'off'" in capsys.readouterr().err
    assert evolve_module.main(["--out", str(tmp_path), "--min-leg-gap", "0.5",
                               "--workers", "1"]) == 2
    assert "min_leg_gap" in capsys.readouterr().err


def test_old_runs_keep_their_scores_and_branches_keep_the_parents_rule(tmp_path: Path) -> None:
    old = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
    record = evolve(old, EvolutionConfig(generations=2, popsize=4, seed=3), tmp_path / "old")
    saved = json.loads((tmp_path / "old" / "config.json").read_text())
    saved["spec"]["sim"].pop("min_leg_gap")  # as written before the rule existed
    assert EvalSpec.from_dict(saved["spec"]).sim.min_leg_gap is None
    assert all(r["min_leg_gap"] is None for r in record["terrains"].values())

    args = ["--branch-from", str(tmp_path / "old"), "--out", str(tmp_path), "--name", "branch",
            "--generations", "1", "--workers", "1"]
    assert evolve_module.main(args) == 0
    branch = json.loads((tmp_path / "branch" / "config.json").read_text())
    assert branch["spec"]["sim"]["min_leg_gap"] is None


def test_replay_reports_the_leg_gap_of_any_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    old = EvalSpec(morphology=MORPHOLOGIES["short"], terrains=(TERRAINS["flat"],))
    evolve(old, EvolutionConfig(generations=1, popsize=4, seed=3), tmp_path / "old")
    assert replay.main([str(tmp_path / "old"), "--terrains", "flat"]) == 0
    out = capsys.readouterr().out
    assert "legs cm" in out
    assert "not checked when this run was evolved" in out
    row = next(line for line in out.splitlines() if line.split()[:1] == ["flat"])
    assert row.split()[8] != "-"  # measured even though the run did not check it


def test_the_leg_rule_can_include_the_stand_up(big_strides: OscillatorController) -> None:
    gaps = []
    sim = HexapodSim(config=SimConfig(min_leg_gap=0.01, leg_gap_from_start=True))
    whole = sim.rollout(big_strides, on_step=lambda s: gaps.append(s.leg_gap()))
    late = HexapodSim(config=SimConfig(min_leg_gap=0.01)).rollout(big_strides)
    gaps = np.array(gaps)
    assert whole.legs_too_close == pytest.approx(np.mean(gaps < 0.01))
    assert whole.min_leg_gap == pytest.approx(gaps.min())
    stand_up = round(STAND_UP_SECONDS / sim.control_dt)
    assert late.legs_too_close == pytest.approx(np.mean(gaps[stand_up:] < 0.01))
    assert whole.forward == late.forward  # scoring only


def test_new_runs_check_the_legs_from_the_start(tmp_path: Path) -> None:
    common = ["--out", str(tmp_path), "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main([*common, "--name", "new"]) == 0
    assert evolve_module.main([*common, "--name", "late", "--no-legs-from-start"]) == 0

    def flag(name: str) -> bool:
        return json.loads((tmp_path / name / "config.json").read_text())["spec"]["sim"][
            "leg_gap_from_start"]

    assert flag("new") is True
    assert flag("late") is False
    saved = json.loads((tmp_path / "late" / "config.json").read_text())
    saved["spec"]["sim"].pop("leg_gap_from_start")  # runs made before the option
    assert EvalSpec.from_dict(saved["spec"]).sim.leg_gap_from_start is False


def test_an_unflagged_blow_up_counts_as_diverged(big_strides: OscillatorController) -> None:
    def kick(s: HexapodSim) -> None:
        if s.data.time > 2.0:
            s.data.qvel[0] = 1e4  # what an unstable integrator does, without a warning

    result = HexapodSim().rollout(big_strides, on_step=kick)
    assert result.diverged
    assert result.fitness == FAILURE_FITNESS
