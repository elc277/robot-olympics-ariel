"""Compatibility guards for the course model (experiments/course_design.md, 7)
and for the real-course surfaces (experiments/surface_design.md, 5.3).

Everything here pins behaviour of the code *before* the course model
(terrain sections, course scenarios, course randomisation) was added, with
literals and stored champions: old runs' validation sets, the default draw
stream, old config files, stored champion replays, the ``Scenario`` pickle
shape and the held-out seed-2026 rows must stay bit-identical. Written and
run green on the untouched code (task 0); every later task keeps it green.

The stored-run checks read ``runs/`` and skip when a run is absent; nothing
here writes to ``runs/``. The attribute lookups with defaults
(``getattr(terrain, "sections", ())`` ...) name fields that later tasks add,
so the same assertions hold before and after them.

Task S0 of the surfaces design (surface_design.md 8) adds T42: the two
hardening runs evolved on the generic course (``runs/course-fl``,
``runs/course-legs``, 29 Oct) replay their validation records bit for bit,
so the generic course world and its per-scenario spawn shift stay what they
are while the real-surface presets, the bump-mat body and the plateau box
are added (S1-S5); and it prepares T5's field list for the surface fields
of task S3 (``SURFACE_SCENARIO_FIELDS``).
"""

import dataclasses
import importlib.util
import json
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hexapod import evolve
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import (
    EvalSpec, EvolutionConfig, Evaluator, Randomization, validation_scenarios,
)
from hexapod.simulation import NOMINAL, HexapodSim, Scenario
from hexapod.terrain import TERRAINS, Terrain

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "runs"
DRAWS_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "randomization_draws_seed1.json"

# The six fields ``Scenario`` had before the course model, in order.
OLD_SCENARIO_FIELDS = (
    "friction_scale", "servo_scale", "extra_delay", "extra_payload", "phase", "bump_seed",
)
# The six course fields it gained with task 4 (course_design.md 3.2), in
# order, and their plain defaults.
NEW_SCENARIO_FIELDS = (
    "course_order", "course_friction", "course_torsional", "ramp_angle_deg", "ramp_run", "ramp_at",
)
NEW_SCENARIO_DEFAULTS = ((), (), (), None, None, None)
# The surface fields task S3 of experiments/surface_design.md adds after
# them (5.3): when they exist, fill these two tuples, in field order, with
# ("ramp_offset", "ramp_top", "bump_shift", "bump_softness") and
# (None, None, (), None) (filled by S3); T5 checks the concatenation and its
# assertions (plain defaults, old-pickle shape, ``from_dict``) stay as they are.
SURFACE_SCENARIO_FIELDS: tuple[str, ...] = (
    "ramp_offset", "ramp_top", "bump_shift", "bump_softness",
)
SURFACE_SCENARIO_DEFAULTS: tuple[object, ...] = (None, None, (), None)
# The foot-switch fields task S9 appends after them (surface_design.md 6),
# in field order, with the ideal switch as their defaults: every stored
# ``-contact`` record and validation set reads them as before.
SWITCH_SCENARIO_FIELDS: tuple[str, ...] = (
    "switch_delay_steps", "switch_threshold", "switch_gap", "switch_flip", "switch_debounce",
    "switch_seed",
)
SWITCH_SCENARIO_DEFAULTS: tuple[object, ...] = (0, 0.0, 0.0, 0.0, 1, None)
# The eight keys a ``Terrain`` serialised to before the course model, in order.
OLD_TERRAIN_KEYS = (
    "name", "friction", "torsional", "rolling", "condim", "relief", "feature_size", "seed",
)

# runs/fast-l-robust/config.json (the reference champion, 13 Oct), so the
# literal checks run without the run directory; the file is compared to it
# when present.
FAST_L_ROBUST_CONFIG = {
    "spec": {
        "morphology": {"upper_leg_bricks": 2, "lower_leg_bricks": 1, "hip_rotation_deg": 0,
                       "knee_rotation_deg": 45, "spine_spacer_bricks": 2},
        "terrains": [
            {"name": "linoleum", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001,
             "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
            {"name": "carpet", "friction": 0.9, "torsional": 0.02, "rolling": 0.0001,
             "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0},
            {"name": "rugged_carpet", "friction": 0.9, "torsional": 0.02, "rolling": 0.0001,
             "condim": 4, "relief": 0.03, "feature_size": 0.4, "seed": 0},
            {"name": "flat", "friction": 1.0, "torsional": 0.005, "rolling": 0.0001,
             "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
        ],
        "sim": {"control_hz": 50.0, "max_joint_speed": 5.817764173314432,
                "foot_friction_scale": 1.0, "min_body_clearance": 0.02, "min_leg_gap": 0.01,
                "leg_gap_from_start": True, "servo_kp": 1.0, "servo_kv": 1.0,
                "servo_torque_limit": None, "servo_armature": 0.0, "servo_frictionloss": 0.0,
                "control_delay": 0.0, "payload_mass": 0.0, "soft_start": 0.0,
                "steering_gain": 2.0, "measure_from": 0.0},
        "controller": "oscillator", "symmetry": "bilateral", "duration": 15.0,
        "aggregate": "mean", "calibration": None,
    },
    "evolution": {
        "generations": 80, "popsize": 24, "sigma0": 0.1, "seed": 1, "workers": 16,
        "friction_range": None, "friction_samples": 2, "stall_generations": None,
        "randomization": {"samples": 3, "friction": 0.2, "servo_strength": 0.15,
                          "delay": 0.03, "payload": 0.2, "start_phase": True, "bump_seeds": 3},
    },
}
# Its fixed validation draws: best.json["validation_scenarios"][1:], which
# are Randomization().draw(default_rng([seed 1, 2]), 3).
FAST_L_ROBUST_DRAWS = (
    Scenario(friction_scale=0.9793660573329088, servo_scale=0.9792645962633013,
             extra_delay=0.012599973881765765, extra_payload=0.055404675338626364,
             phase=0.8219126082983387, bump_seed=0),
    Scenario(friction_scale=0.8371895764149256, servo_scale=1.1124764546979475,
             extra_delay=0.019837047851779737, extra_payload=0.04119804737950843,
             phase=0.5201158465892175, bump_seed=0),
    Scenario(friction_scale=1.1951681975320951, servo_scale=1.1162427528452474,
             extra_delay=0.009980223292851722, extra_payload=0.036974230831740916,
             phase=0.16600336797105375, bump_seed=1),
)
# experiments/heldout.py: the first of the 12 seed-2026 rows.
HELDOUT_FIRST_ROW = Scenario(
    friction_scale=0.8394674068377181, servo_scale=1.0419739497145464,
    extra_delay=0.018690736045739405, extra_payload=0.09262513177701201,
    phase=0.3549173343096512, bump_seed=26,
)


def _old_keys(scenario: Scenario) -> dict:
    """A scenario's dict projected on the six pre-course keys."""
    data = scenario.to_dict()
    return {key: data[key] for key in OLD_SCENARIO_FIELDS}


def _scenario_from_dict(data: dict) -> Scenario:
    """``Scenario.from_dict`` once it exists (task 4), else the constructor."""
    from_dict = getattr(Scenario, "from_dict", None)
    return Scenario(**data) if from_dict is None else from_dict(data)


def _stored_run(name: str) -> tuple[dict, dict] | None:
    """(config.json, best.json) of a stored run, or None if absent (read-only)."""
    run = RUNS / name
    if not (run / "config.json").exists() or not (run / "best.json").exists():
        return None
    return (
        json.loads((run / "config.json").read_text()),
        json.loads((run / "best.json").read_text()),
    )


def _stored_run_or_skip(name: str) -> tuple[dict, dict]:
    stored = _stored_run(name)
    if stored is None:
        pytest.skip(f"{RUNS / name} is not available")
    return stored


# --- T1 ---------------------------------------------------------------------


def test_old_run_validation_scenarios_are_bit_identical() -> None:
    draws = Randomization().draw(np.random.default_rng([1, 2]), 3)
    assert draws == FAST_L_ROBUST_DRAWS
    config = EvolutionConfig.from_dict(FAST_L_ROBUST_CONFIG["evolution"])
    assert validation_scenarios(config) == (NOMINAL, *FAST_L_ROBUST_DRAWS)

    stored = _stored_run("fast-l-robust")
    if stored is not None:
        stored_config, record = stored
        assert stored_config["evolution"] == FAST_L_ROBUST_CONFIG["evolution"]
        config = EvolutionConfig.from_dict(stored_config["evolution"])
        validation = validation_scenarios(config)
        assert [_old_keys(s) for s in validation] == record["validation_scenarios"]


# --- T2 ---------------------------------------------------------------------


def test_default_draws_match_the_pre_change_fixture() -> None:
    assert DRAWS_FIXTURE.exists(), (
        f"{DRAWS_FIXTURE} is missing: run tests/fixtures/capture.py on the pre-change code"
    )
    fixture = json.loads(DRAWS_FIXTURE.read_text())
    assert len(fixture) == 50
    assert all(tuple(entry) == OLD_SCENARIO_FIELDS for entry in fixture)
    draws = Randomization(samples=5).draw(np.random.default_rng(1), 50)
    assert [_old_keys(s) for s in draws] == fixture
    # Scenario(**entry) leaves every field added later at its default, so
    # the draws must too: without a course block there are no course draws.
    assert draws == tuple(Scenario(**entry) for entry in fixture)


def test_course_draws_keep_the_old_fields_of_the_default_draws() -> None:
    """T2, second half: course draws are appended after the old ones."""
    course_randomization = getattr(evolve, "CourseRandomization", None)
    if course_randomization is None:
        pytest.skip("CourseRandomization arrives with task 5 of the course design")
    with_course = Randomization(course=course_randomization()).draw(np.random.default_rng(1), 4)
    without = Randomization().draw(np.random.default_rng(1), 4)
    assert [_old_keys(s) for s in with_course] == [_old_keys(s) for s in without]


# --- T3 ---------------------------------------------------------------------


def _check_old_config_loads_unchanged(config: dict) -> None:
    spec = EvalSpec.from_dict(config["spec"])
    evolution = EvolutionConfig.from_dict(config["evolution"])
    assert [t.name for t in spec.terrains] == ["linoleum", "carpet", "rugged_carpet", "flat"]
    for terrain in spec.terrains:
        assert getattr(terrain, "sections", ()) == ()
        assert getattr(terrain, "height", 0.0) == 0
        assert getattr(terrain, "ramp_angle_deg", 0.0) == 0
        assert tuple(terrain.to_dict()) == OLD_TERRAIN_KEYS
    assert [t.to_dict() for t in spec.terrains] == config["spec"]["terrains"]
    assert EvalSpec.from_dict(spec.to_dict()) == spec
    randomization = evolution.randomization
    assert randomization is not None
    assert getattr(randomization, "course", None) is None
    assert getattr(randomization, "validation_samples", None) is None
    assert EvolutionConfig.from_dict(evolution.to_dict()) == evolution

    unknown = {**config["spec"]["terrains"][0], "bumpiness": 1.0}
    with pytest.raises(TypeError):
        Terrain(**unknown)
    with pytest.raises(TypeError):
        EvalSpec.from_dict({**config["spec"], "terrains": [unknown]})


def test_old_config_loads_unchanged() -> None:
    _check_old_config_loads_unchanged(FAST_L_ROBUST_CONFIG)
    stored = _stored_run("fast-l-robust")
    if stored is not None:
        stored_config, _ = stored
        assert stored_config["spec"] == FAST_L_ROBUST_CONFIG["spec"]
        _check_old_config_loads_unchanged(stored_config)


# --- T4 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("run", "expected_keys"),
    [
        ("fast-l-robust", {f"{name}#{i}" for i in range(4)
                           for name in ("flat", "linoleum", "carpet", "rugged_carpet")}),
        ("fast-k45t1s1", {"linoleum", "carpet", "rugged_carpet"}),
    ],
    ids=["fast-l-robust", "fast-k45t1s1"],
)
def test_stored_champions_replay_bit_identically(run: str, expected_keys: set[str]) -> None:
    _, record = _stored_run_or_skip(run)
    spec = EvalSpec.from_dict(record["spec"])
    assert spec.duration == 15
    assert set(record["terrains"]) == expected_keys
    genome = np.asarray(record["genome"], dtype=float)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    scenarios = [_scenario_from_dict(d) for d in record["validation_scenarios"]]
    sims: dict[tuple[str, int], HexapodSim] = {}

    def sim_for(name: str, bump_seed: int | None) -> HexapodSim:
        # Evaluator._sim_for: another bump layout on rugged terrains only.
        terrain = spec.terrain(name)
        if bump_seed and terrain.relief > 0:
            terrain = replace(terrain, seed=terrain.seed + bump_seed)
        key = (name, terrain.seed)
        if key not in sims:
            sims[key] = HexapodSim(spec.morphology, terrain, spec.sim)
        return sims[key]

    for key, stored in record["terrains"].items():
        name, _, index = key.partition("#")
        scenario = scenarios[int(index)] if index else NOMINAL
        sim = sim_for(name, scenario.bump_seed)
        controller = make_controller(spec.controller, params, sim.control_dt)
        result = sim.rollout(controller, spec.duration, scenario=scenario)
        for field in ("fitness", "forward", "min_clearance", "min_leg_gap"):
            assert getattr(result, field) == stored[field], (run, key, field)


# --- T5 ---------------------------------------------------------------------


def test_scenario_fields_have_plain_defaults_and_survive_old_pickles() -> None:
    fields = dataclasses.fields(Scenario)
    assert tuple(f.name for f in fields[:6]) == OLD_SCENARIO_FIELDS
    for field in fields:
        # An instance unpickled from an older definition reads the class
        # attribute; a default_factory would leave the attribute missing.
        assert field.default is not dataclasses.MISSING, field.name
        assert field.default_factory is dataclasses.MISSING, field.name
    assert Scenario() == NOMINAL

    values = dict(zip(OLD_SCENARIO_FIELDS, (0.9, 1.1, 0.02, 0.1, 0.3, 2), strict=True))
    old = object.__new__(Scenario)  # the six-field shape of a pre-course pickle
    for name, value in values.items():
        object.__setattr__(old, name, value)
    fresh = Scenario(**values)
    assert old == fresh
    assert pickle.loads(pickle.dumps(old)) == fresh
    assert old.to_dict() == fresh.to_dict()
    assert {k: old.to_dict()[k] for k in OLD_SCENARIO_FIELDS} == values
    for field in fields[6:]:
        # section_heights (S14) is on disk only when set; every other key always.
        assert old.to_dict().get(field.name, field.default) == field.default, field.name
    assert "section_heights" not in old.to_dict()

    # Task 4: the six course fields, their defaults and ``from_dict``, the
    # inverse of ``to_dict`` through JSON (tuples come back as lists); task
    # S3 of the surfaces design appends its fields (SURFACE_SCENARIO_FIELDS),
    # task S9 the foot-switch fields (SWITCH_SCENARIO_FIELDS).
    new_fields = (*NEW_SCENARIO_FIELDS, *SURFACE_SCENARIO_FIELDS, *SWITCH_SCENARIO_FIELDS,
                  "section_heights")  # S14, last so nothing moves
    new_defaults = (*NEW_SCENARIO_DEFAULTS, *SURFACE_SCENARIO_DEFAULTS, *SWITCH_SCENARIO_DEFAULTS,
                    None)
    assert tuple(f.name for f in fields[6:]) == new_fields
    assert tuple(f.default for f in fields[6:]) == new_defaults
    assert tuple(getattr(old, name) for name in new_fields) == new_defaults
    course = Scenario(
        **values, course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7),
        course_torsional=(0.05, 0.01, 0.02), ramp_angle_deg=12.0, ramp_run=0.4, ramp_at=1.3,
    )
    through_json = json.loads(json.dumps(course.to_dict()))
    assert through_json["course_order"] == [2, 0, 1]
    restored = Scenario.from_dict(through_json)
    assert restored == course
    assert isinstance(restored.course_order, tuple)
    assert isinstance(restored.course_friction, tuple)
    assert restored.to_dict() == course.to_dict()
    # A list given to the constructor is a tuple too, so equality and
    # hashing never depend on how the scenario was built.
    assert Scenario(course_order=[2, 0, 1]) == Scenario(course_order=(2, 0, 1))
    assert hash(Scenario(course_friction=[0.3, 1.2, 0.7])) == hash(Scenario(course_friction=(0.3, 1.2, 0.7)))
    assert Scenario.from_dict(values) == fresh  # a pre-course record: six keys
    assert Scenario.from_dict(old.to_dict()) == fresh
    assert Scenario.from_dict({}) == NOMINAL
    with pytest.raises(ValueError, match="friction"):
        Scenario.from_dict({**values, "friction": 0.5})
    assert pickle.loads(pickle.dumps(course)) == course


# --- T6 ---------------------------------------------------------------------


def _import_heldout():
    location = PROJECT / "experiments" / "heldout.py"
    module_spec = importlib.util.spec_from_file_location("heldout", location)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_heldout_seed_2026_rows_are_untouched() -> None:
    rows = _import_heldout().held_out_scenarios()
    assert len(rows) == 12
    assert rows[0] == HELDOUT_FIRST_ROW


# --- T42 --------------------------------------------------------------------


# The two hardening runs evolved on the generic course on 29 Oct (branches
# of fast-l-robust and race24-legs-forever, CLAUDE.md "Status"), whose
# validation records the real-course work must keep reproducing. They are
# not experiments/heldout.py's ``COURSE_RUNS`` (the three zero-shot
# champions): surface_design.md 5.3 keeps the two apart (``LAB_RUNS``).
HARDENING_RUNS = ("course-fl", "course-legs")
REPLAY_FIELDS = ("fitness", "forward", "min_clearance", "min_leg_gap")


@pytest.mark.parametrize("run", HARDENING_RUNS)
def test_stored_course_champions_replay_bit_identically(run: str) -> None:
    """surface_design.md 5.3: the generic course world must stay geom for
    geom what it is (no bump body, no third ramp box) and the per-scenario
    ``qpos0`` shift must give the same floats (3.3), so every validation
    record of the run replays ``==`` through ``Evaluator.evaluate``, the
    path that wrote it (one simulator per terrain, the scenarios in record
    order; ``_merge_scenario_parts`` rebuilds its answer bit-identically),
    and so does the champion's validated ``fitness`` (``np.mean`` over
    ``course#0..n-1``). The records are whatever ``best.json`` holds at
    test time; skip without the run."""
    _, record = _stored_run_or_skip(run)
    spec = EvalSpec.from_dict(record["spec"])
    assert spec.duration == 15
    assert spec.aggregate == "mean"
    assert [t.name for t in spec.terrains] == ["course"]
    # The stored dict still loads to the preset (5.1: the preset never changes).
    assert spec.terrain("course") == TERRAINS["course"]
    scenarios = [Scenario.from_dict(d) for d in record["validation_scenarios"]]
    assert scenarios[0] == NOMINAL  # a validation set: the nominal course, then the draws
    assert len(scenarios) > 1
    assert set(record["terrains"]) == {f"course#{i}" for i in range(len(scenarios))}
    genome = np.asarray(record["genome"], dtype=float)
    result = Evaluator(spec).evaluate(
        genome, tuple(record["validation_frictions"]), tuple(scenarios),
    )
    assert set(result["terrains"]) == set(record["terrains"])
    for key, stored in record["terrains"].items():
        for field in REPLAY_FIELDS:
            assert result["terrains"][key][field] == stored[field], (run, key, field)
    assert result["fitness"] == record["fitness"], run
