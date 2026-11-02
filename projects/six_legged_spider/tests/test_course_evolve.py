"""Course model, part 2: everything above the simulator (experiments/
course_design.md, 3.4-3.6, 4-5, 7).

T37 (calibration) from the design's test list arrived with task 2; T26-T33
(task 5: ``CourseRandomization``, the course draws appended after the old
ones, systematic ramp sampling, the validation set, ``random_course``,
``preflight`` on a course, the Evaluator keys and exact resume) are here,
with the ``random_course`` half of T39; T34-T36 (task 6: the course flags of
``hexapod.evolve`` and what a branch inherits) at the end. T38 (task 7: replay ``--scenario`` / ``--random-course`` / ``--ramp``
and the ``lane m`` column, report ``--random-course`` / ``--ramp`` and
``champion_results(..., scenario=, ramp=)``) follows T36. The heldout half
of T39 (task 8: ``experiments/heldout.py``'s course block) is in T39 itself
and T40 (one course job of the heldout block) is at the end; T41 arrives with
task 9. The real-surface randomisation and flags of task S4
(experiments/surface_design.md 8: T45, T55-T57) follow at the very end; T58
(a branch of ``runs/course-fl`` onto ``lab``) is in ``tests/test_branching.py``.
Task S5 (replay / report / heldout on the real course: T59, T60) follows; then
the foot-switch draws of task S9 (surface_design.md 6; the evolve half of T62:
``SwitchRandomization``, the tail after the course draws, ``preflight``); the
race course's randomisation and tools (surface_design.md S14: T75-T87, T89-T91) close
the file.
"""

import collections
import contextlib
import hashlib
import io
import itertools
import json
import pickle
import re
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from hexapod import evolve as evolve_module
from hexapod.calibration import Calibration, calibratable_floors, load_calibration
from hexapod.evolve import (
    COURSE_BLOCKS,
    LAB_COURSE_BLOCK,
    CourseRandomization,
    EvalSpec,
    EvaluationPool,
    Evaluator,
    EvolutionConfig,
    Randomization,
    SwitchRandomization,
    evolve,
    preflight,
    random_course,
    resume,
    validation_scenarios,
)
from hexapod.morphology import MORPHOLOGIES, HexapodConfig
from hexapod.simulation import (
    MAX_SWITCH_DEBOUNCE,
    MAX_SWITCH_DELAY_STEPS,
    MAX_SWITCH_FLIP,
    MAX_SWITCH_GAP_M,
    MAX_SWITCH_THRESHOLD_N,
    MIN_EVAL_SECONDS,
    NOMINAL,
    HexapodSim,
    Scenario,
)
from hexapod.terrain import (
    BUMP_RIGID_SOLIMP,
    BUMP_RIGID_SOLREF,
    COURSE_END_M,
    DEFAULT_TABLE_TERRAINS,
    MAX_BUMP_SOFTNESS_MM,
    MAX_RAMP_TOP_M,
    TERRAINS,
    Terrain,
    bump_contact_params,
    course_layout,
    max_rollout_seconds,
)

import importlib.util  # noqa: E402 - experiments/heldout.py is a script, not a package module

PROJECT = Path(__file__).resolve().parents[1]
SHORT = MORPHOLOGIES["short"]
FLAT = EvalSpec(morphology=SHORT, terrains=(TERRAINS["flat"],))
COURSE = EvalSpec(morphology=SHORT, terrains=(TERRAINS["course"],))
# The six fields a Scenario had before the course model.
OLD_SCENARIO_FIELDS = (
    "friction_scale", "servo_scale", "extra_delay", "extra_payload", "phase", "bump_seed",
)
COURSE_SCENARIO_FIELDS = (
    "course_order", "course_friction", "course_torsional", "ramp_angle_deg", "ramp_run", "ramp_at",
)


def _stepped_course(**course_fields: object) -> Terrain:
    """(linoleum, carpet 3 mm high, flat) with the given course settings."""
    carpet = replace(TERRAINS["carpet"], height=0.003)
    return Terrain.as_course(
        "course", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]), **course_fields,
    )


# --- T37 --------------------------------------------------------------------


def test_calibration_reaches_the_course_sections() -> None:
    course = TERRAINS["course"]
    calibration = Calibration.from_dict({"terrain_friction": {"carpet": 0.7}})
    calibrated = calibration.apply_to_terrain(course)
    assert calibrated.is_course
    assert calibrated.name == "course"
    assert calibrated.sections[1].friction == 0.7
    assert calibrated.sections[1] == replace(TERRAINS["carpet"], friction=0.7)
    assert calibrated.sections[0] == TERRAINS["linoleum"]
    assert calibrated.sections[2] == TERRAINS["flat"]
    # The course's own surface fields keep describing slot 0.
    assert calibrated.friction == calibrated.sections[0].friction == 0.4
    assert (calibrated.torsional, calibrated.rolling, calibrated.condim) == (
        course.torsional, course.rolling, course.condim,
    )
    assert (calibrated.section_length, calibrated.ramp_angle_deg,
            calibrated.ramp_run, calibrated.ramp_at) == (1.0, 0.0, 0.4, 1.0)
    assert calibrated == Terrain.as_course(
        "course", (TERRAINS["linoleum"], replace(TERRAINS["carpet"], friction=0.7), TERRAINS["flat"]),
    )
    # A measured first section moves the course's own fields with it.
    first = Calibration.from_dict({"terrain_friction": {"linoleum": 0.35}})
    assert first.apply_to_terrain(course).friction == 0.35
    assert first.apply_to_terrain(course).sections[0].friction == 0.35
    assert first.apply_to_terrain(course).to_dict()["friction"] == 0.35
    # Course settings (step, ramp, section length) survive the calibration.
    stepped = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.3, ramp_at=1.2, section_length=1.5)
    both = Calibration.from_dict({"terrain_friction": {"carpet": 0.7, "flat": 0.95}})
    calibrated_stepped = both.apply_to_terrain(stepped)
    assert calibrated_stepped == Terrain.as_course(
        "course",
        (TERRAINS["linoleum"], replace(TERRAINS["carpet"], friction=0.7, height=0.003),
         replace(TERRAINS["flat"], friction=0.95)),
        ramp_angle_deg=10.0, ramp_run=0.3, ramp_at=1.2, section_length=1.5,
    )
    assert calibrated_stepped.sections[1].height == 0.003
    # A calibration that names none of the sections leaves the course alone.
    assert Calibration.from_dict(
        {"terrain_friction": {"rugged_carpet": 0.8}},
    ).apply_to_terrain(course) == course

    # The course has no friction of its own to calibrate: its sections do.
    with pytest.raises(ValueError, match="sections"):
        Calibration.from_dict({"terrain_friction": {"course": 0.5}})
    with pytest.raises(ValueError, match="course"):
        Calibration.from_dict({"terrain_friction": {"carpet": 0.7, "course": 0.5}})
    with pytest.raises(ValueError, match="unknown terrains"):
        Calibration.from_dict({"terrain_friction": {"ice": 0.1}})
    Calibration.from_dict({"terrain_friction": {
        "linoleum": 0.3, "carpet": 0.8, "rugged_carpet": 0.8, "flat": 1.0,
    }})

    # A run with a stored calibration calibrates the course preset too.
    spec = EvalSpec(HexapodConfig(), (TERRAINS["flat"],), calibration=calibration)
    assert spec.terrain("course") == calibrated
    assert spec.terrain("course").sections[1].friction == 0.7
    assert spec.terrain("carpet").friction == 0.7
    assert spec.terrain("flat") == TERRAINS["flat"]
    own = EvalSpec(HexapodConfig(), (calibrated_stepped,), calibration=both)
    assert own.terrain("course") == calibrated_stepped  # the run's own version wins
    # ... and the course round-trips through config.json with its calibration.
    stored = EvalSpec.from_dict(json.loads(json.dumps(own.to_dict())))
    assert stored == own
    assert stored.terrain("course").sections[1].friction == 0.7
    assert stored.calibration == both

    # The example file leaves every preset equal, the course included.
    example = load_calibration(PROJECT / "calibration.example.json")
    for terrain in TERRAINS.values():
        assert example.apply_to_terrain(terrain) == terrain
    assert example.apply_to_terrain(TERRAINS["course"]) == TERRAINS["course"]
    assert "_course" in json.loads((PROJECT / "calibration.example.json").read_text()).get(
        "terrain_friction", {},
    )


# --- randomisation (task 5) ---------------------------------------------------


def _old(scenario: Scenario) -> dict:
    """A scenario's six pre-course fields."""
    return {name: getattr(scenario, name) for name in OLD_SCENARIO_FIELDS}


def _course_fields(scenario: Scenario) -> dict:
    return {name: getattr(scenario, name) for name in COURSE_SCENARIO_FIELDS}


def _ramps(scenarios: tuple[Scenario, ...] | list[Scenario]) -> int:
    """Scenarios with a ramp (an angle that is neither the terrain's nor 0)."""
    return sum(s.ramp_angle_deg not in (None, 0.0) for s in scenarios)


def _replay_draw(
    randomization: Randomization, rng: np.random.Generator, count: int,
) -> tuple[Scenario, ...]:
    """The design's numbered draw recipe (course_design.md 4.1), written out
    independently of ``Randomization.draw``: step A for every scenario, then
    the gated course block."""
    scenarios = []
    for _ in range(count):
        friction_scale = float(1 + rng.uniform(-randomization.friction, randomization.friction))
        servo_scale = float(
            1 + rng.uniform(-randomization.servo_strength, randomization.servo_strength),
        )
        extra_delay = float(rng.uniform(0, randomization.delay))
        extra_payload = float(rng.uniform(0, randomization.payload))
        phase = float(rng.uniform(0, 1)) if randomization.start_phase else 0.0
        bump_seed = int(rng.integers(randomization.bump_seeds))
        scenarios.append(Scenario(friction_scale, servo_scale, extra_delay, extra_payload,
                                  phase, bump_seed))
    course = randomization.course
    if course is None:
        return tuple(scenarios)
    n = course.sections
    u_ramp = float(rng.uniform()) if course.ramp_probability > 0 else None
    base: tuple[int, ...] = ()
    for i, scenario in enumerate(scenarios):
        fields: dict = {}
        if course.shuffle:
            if i % n == 0:
                base = tuple(int(k) for k in rng.permutation(n))
            fields["course_order"] = tuple(base[(k + i % n) % n] for k in range(n))
        for name, band in (("course_friction", course.friction),
                           ("course_torsional", course.torsional)):
            if band is None:
                continue
            if isinstance(band[0], tuple):  # one (lo, hi) pair per surface index
                values = rng.uniform([lo for lo, _ in band], [hi for _, hi in band])
            else:
                values = rng.uniform(*band, n)
            fields[name] = tuple(float(v) for v in values)
        if course.ramp_probability > 0:
            angle = float(rng.uniform(*course.ramp_angle))
            run = float(rng.uniform(*course.ramp_run))
            at = float(rng.uniform(*course.ramp_at))
            on = ((u_ramp + i / count) % 1.0) < course.ramp_probability
            fields.update(ramp_angle_deg=angle if on else 0.0, ramp_run=run, ramp_at=at)
        # Steps 12-15 (surface_design.md 3.2, 4.4, 4.6): each only when configured.
        if course.ramp_offset is not None:
            fields["ramp_offset"] = float(rng.uniform(*course.ramp_offset))
        if course.ramp_top is not None:
            fields["ramp_top"] = float(rng.uniform(*course.ramp_top))
        if course.bump_shift:
            u, v = (float(x) for x in rng.uniform(0, 1, 2))
            fields["bump_shift"] = (u, v, int(rng.integers(2)))
        if course.bump_softness is not None:
            fields["bump_softness"] = float(rng.uniform(*course.bump_softness))
        scenarios[i] = replace(scenario, **fields)
    return tuple(scenarios)


class _CountingRng:
    """A generator that records every call ``draw`` makes on it (method name
    and the number of values drawn)."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.calls: list[tuple[str, int]] = []

    def __getattr__(self, name: str):  # noqa: ANN204
        method = getattr(self._rng, name)

        def wrapped(*args: object, **kwargs: object):  # noqa: ANN202
            result = method(*args, **kwargs)
            self.calls.append((name, int(np.size(result))))
            return result

        return wrapped


# --- T26 --------------------------------------------------------------------


def test_course_draws_follow_the_old_ones_and_only_when_enabled() -> None:
    every_ramp = Randomization(course=CourseRandomization(ramp_probability=1.0))
    draws = every_ramp.draw(np.random.default_rng(3), 3)
    assert len(draws) == 3
    for scenario in draws:
        assert sorted(scenario.course_order) == [0, 1, 2]
        assert all(type(k) is int for k in scenario.course_order)
        assert len(scenario.course_friction) == 3
        assert all(0.3 <= f <= 1.2 for f in scenario.course_friction)
        assert len(scenario.course_torsional) == 3
        assert all(0.005 <= t <= 0.05 for t in scenario.course_torsional)
        assert 5.0 <= scenario.ramp_angle_deg <= 15.0
        assert 0.3 <= scenario.ramp_run <= 0.5
        assert 1.0 <= scenario.ramp_at <= 2.0
        for name in ("course_friction", "course_torsional"):
            assert all(type(v) is float for v in getattr(scenario, name)), name
        assert all(type(getattr(scenario, name)) is float
                   for name in ("ramp_angle_deg", "ramp_run", "ramp_at"))
        # JSON-clean, like the old fields (best.json stores the validation set).
        json.dumps(scenario.to_dict())
    # Scenarios 0-2 are the rotations of one permutation: every surface sits
    # in every slot exactly once per three scenarios.
    base = draws[0].course_order
    for i, scenario in enumerate(draws):
        assert scenario.course_order == tuple(base[(k + i) % 3] for k in range(3))
    for slot in range(3):
        assert sorted(scenario.course_order[slot] for scenario in draws) == [0, 1, 2]
    # The fourth scenario starts a new permutation block (step A draws all
    # K scenarios first, so a draw of 4 is not a draw of 3 plus one).
    four = every_ramp.draw(np.random.default_rng(3), 4)
    base = four[0].course_order
    assert [s.course_order for s in four[:3]] == [
        tuple(base[(k + i) % 3] for k in range(3)) for i in range(3)
    ]
    assert sorted(four[3].course_order) == [0, 1, 2]
    assert [_old(s) for s in four] == [_old(s) for s in Randomization().draw(
        np.random.default_rng(3), 4,
    )]

    # Every switch off: the course fields keep their defaults and the stream
    # is exactly the course-less one (no course draw is made at all).
    off = Randomization(course=CourseRandomization(
        shuffle=False, friction=None, torsional=None, ramp_probability=0.0,
    ))
    off_draws = off.draw(np.random.default_rng(3), 3)
    for scenario in off_draws:
        assert _course_fields(scenario) == dict(zip(
            COURSE_SCENARIO_FIELDS, ((), (), (), None, None, None), strict=True,
        ))
    without = Randomization().draw(np.random.default_rng(3), 3)
    assert off_draws == without
    # One switch at a time leaves the others' fields at their defaults.
    only_shuffle = Randomization(course=CourseRandomization(
        friction=None, torsional=None, ramp_probability=0.0,
    )).draw(np.random.default_rng(3), 3)
    assert all(sorted(s.course_order) == [0, 1, 2] for s in only_shuffle)
    assert all((s.course_friction, s.course_torsional, s.ramp_angle_deg) == ((), (), None)
               for s in only_shuffle)
    only_ramp = Randomization(course=CourseRandomization(
        shuffle=False, friction=None, torsional=None, ramp_probability=1.0,
    )).draw(np.random.default_rng(3), 3)
    assert all((s.course_order, s.course_friction, s.course_torsional) == ((), (), ())
               for s in only_ramp)
    assert all(5.0 <= s.ramp_angle_deg <= 15.0 for s in only_ramp)

    # The course draws come after all the old ones: the six old fields of
    # the same seed are identical with and without any course block.
    for with_course in (draws, off_draws, only_shuffle, only_ramp):
        assert [_old(s) for s in with_course] == [_old(s) for s in without]

    # The vectorised band draw (one call per band per scenario) is pinned by
    # numpy's seed-3 values, and the course draws sit at the design's place
    # in the stream: the recipe of course_design.md 4.1, written out
    # independently, gives the same scenarios for every configuration.
    literal = (0.3770842504292619, 0.5131294559364897, 1.0211470186857572)
    assert tuple(np.random.default_rng(3).uniform(0.3, 1.2, 3)) == literal
    friction_only = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=CourseRandomization(shuffle=False, torsional=None, ramp_probability=0.0),
    )
    rng = np.random.default_rng(3)
    for _ in range(4):  # step A: friction, servo, delay, payload (zero-width, still drawn)
        rng.uniform(0, 0)
    expected = tuple(float(v) for v in rng.uniform(0.3, 1.2, 3))
    assert friction_only.draw(np.random.default_rng(3), 1)[0].course_friction == expected
    assert friction_only.draw(np.random.default_rng(3), 1)[0].course_friction != literal
    four_sections = Terrain.as_course(
        "four", (TERRAINS["linoleum"], TERRAINS["carpet"], TERRAINS["flat"],
                 replace(TERRAINS["carpet"], name="rubber", friction=1.1)),
    )
    assert len(four_sections.sections) == 4
    for randomization in (
        Randomization(course=CourseRandomization()),
        every_ramp,
        off,
        friction_only,
        Randomization(samples=4, bump_seeds=1, start_phase=False,
                      course=CourseRandomization(ramp_probability=0.25)),
        Randomization(course=CourseRandomization(sections=4, torsional=None)),
        Randomization(course=CourseRandomization(sections=2, shuffle=False)),
        Randomization(),
    ):
        for seed, count in ((1, 1), (3, 3), (7, 4), (11, 12)):
            assert randomization.draw(np.random.default_rng(seed), count) == _replay_draw(
                randomization, np.random.default_rng(seed), count,
            ), (randomization, seed, count)


# --- T27 --------------------------------------------------------------------


def test_ramp_sampling_is_systematic() -> None:
    half = Randomization(course=CourseRandomization(ramp_probability=0.5))
    quarter = Randomization(course=CourseRandomization(ramp_probability=0.25))
    for seed in range(25):
        assert _ramps(half.draw(np.random.default_rng(seed), 12)) == 6
        assert _ramps(half.draw(np.random.default_rng(seed), 4)) == 2
        assert _ramps(quarter.draw(np.random.default_rng(seed), 4)) == 1
        assert _ramps(quarter.draw(np.random.default_rng(seed), 12)) == 3
    # floor(K p) or ceil(K p) when K p is not whole
    for seed in range(25):
        assert _ramps(quarter.draw(np.random.default_rng(seed), 6)) in (1, 2)
        assert _ramps(half.draw(np.random.default_rng(seed), 5)) in (2, 3)
    # Single draws are Bernoulli(p) across calls.
    rng = np.random.default_rng(7)
    singles = [half.draw(rng, 1)[0] for _ in range(400)]
    assert 0.4 <= _ramps(singles) / 400 <= 0.6
    # A scenario without a ramp still carries its run/at draws (angle 0.0,
    # not None: 0.0 switches the terrain's nominal ramp off too).
    for scenario in singles:
        assert scenario.ramp_angle_deg == 0.0 or 5.0 <= scenario.ramp_angle_deg <= 15.0
        assert 0.3 <= scenario.ramp_run <= 0.5
        assert 1.0 <= scenario.ramp_at <= 2.0
    # The draw count per call depends on the configuration only, never on
    # which scenarios got a ramp.
    outcomes = {}
    for seed in range(8):
        counting = _CountingRng(seed)
        scenario = half.draw(counting, 1)[0]
        outcomes[seed] = (tuple(counting.calls), scenario.ramp_angle_deg != 0.0)
    assert {on for _, on in outcomes.values()} == {True, False}
    assert len({calls for calls, _ in outcomes.values()}) == 1
    # ... and p = 0 makes no ramp draw at all, while any p > 0 makes them all.
    counting_off = _CountingRng(1)
    Randomization(course=CourseRandomization(ramp_probability=0.0)).draw(counting_off, 4)
    counting_on = _CountingRng(1)
    Randomization(course=CourseRandomization(ramp_probability=0.01)).draw(counting_on, 4)
    assert len(counting_on.calls) == len(counting_off.calls) + 1 + 3 * 4
    assert _ramps(Randomization(course=CourseRandomization(ramp_probability=0.0)).draw(
        np.random.default_rng(1), 12,
    )) == 0
    assert _ramps(Randomization(course=CourseRandomization(ramp_probability=1.0)).draw(
        np.random.default_rng(1), 12,
    )) == 12


# --- T28 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"friction": (1.2, 0.3)}, {"friction": (0.0, 1.0)}, {"friction": (0.3, 3.5)},
        {"friction": (0.3,)}, {"friction": "wide"},
        {"torsional": (-0.1, 0.05)}, {"torsional": (0.05, 1.5)},
        {"ramp_probability": 1.5}, {"ramp_probability": -0.1},
        {"ramp_angle": (5, 40)}, {"ramp_angle": (15, 5)}, {"ramp_angle": (-1, 5)},
        {"ramp_run": (0.01, 0.4)}, {"ramp_run": (0.3, 6)},
        {"ramp_at": (0.5, 2)}, {"ramp_at": (2, 1)}, {"ramp_at": (1.0, COURSE_END_M)},
        {"sections": 0}, {"sections": True}, {"sections": 2.0},
        {"shuffle": 1}, {"shuffle": None},
    ],
)
def test_course_randomization_validates(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="randomization course"):
        CourseRandomization(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validation_samples": 0}, {"validation_samples": 51}, {"validation_samples": True},
        {"validation_samples": 4.0}, {"course": 3}, {"course": "yes"},
        {"course": {"sections": 0}},
    ],
)
def test_randomization_validates_the_course_keys(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="randomization"):
        Randomization(**kwargs)


def test_course_randomization_validates_and_round_trips() -> None:
    course = CourseRandomization(friction=[0.4, 1.1], ramp_angle=[5, 10], ramp_at=[1.0, 2.0])
    assert course.friction == (0.4, 1.1)
    assert isinstance(course.friction, tuple)
    assert course.ramp_angle == (5.0, 10.0)
    assert all(type(v) is float for v in (*course.friction, *course.ramp_angle, *course.ramp_at))
    assert course == CourseRandomization(friction=(0.4, 1.1), ramp_angle=(5.0, 10.0))
    assert hash(course) == hash(CourseRandomization(friction=(0.4, 1.1), ramp_angle=(5.0, 10.0)))
    assert CourseRandomization() == CourseRandomization(
        sections=3, shuffle=True, friction=(0.3, 1.2), torsional=(0.005, 0.05),
        ramp_probability=0.5, ramp_angle=(5.0, 15.0), ramp_run=(0.3, 0.5), ramp_at=(1.0, 2.0),
    )
    # The widest allowed bands.
    CourseRandomization(friction=(0.01, 3.0), torsional=(0.0, 1.0), ramp_angle=(0.0, 30.0),
                        ramp_run=(0.05, 5.0), ramp_at=(1.0, COURSE_END_M - 10.0),
                        ramp_probability=0.0, sections=1, shuffle=False)
    assert course.to_dict() == {
        "sections": 3, "shuffle": True, "friction": [0.4, 1.1], "torsional": [0.005, 0.05],
        "ramp_probability": 0.5, "ramp_angle": [5.0, 10.0], "ramp_run": [0.3, 0.5],
        "ramp_at": [1.0, 2.0],
    }
    assert course.to_dict() == json.loads(json.dumps(course.to_dict()))
    assert CourseRandomization.from_dict(json.loads(json.dumps(course.to_dict()))) == course
    off = CourseRandomization(friction=None, torsional=None)
    assert off.to_dict()["friction"] is None
    assert CourseRandomization.from_dict(json.loads(json.dumps(off.to_dict()))) == off
    with pytest.raises(TypeError):
        CourseRandomization.from_dict({**course.to_dict(), "rolling": [0, 1]})

    randomization = Randomization(samples=4, validation_samples=12, course=course)
    data = randomization.to_dict()
    assert tuple(data) == ("samples", "friction", "servo_strength", "delay", "payload",
                           "start_phase", "bump_seeds", "course", "validation_samples")
    assert data["validation_samples"] == 12
    assert data["course"] == course.to_dict()
    assert Randomization().to_dict()["course"] is None
    assert Randomization().to_dict()["validation_samples"] is None
    # A nested dict (JSON) becomes the dataclass; lists become tuples.
    through_json = json.loads(json.dumps(data))
    assert Randomization(**through_json) == randomization
    assert isinstance(Randomization(**through_json).course, CourseRandomization)
    config = EvolutionConfig(seed=3, randomization=randomization)
    assert EvolutionConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    # A dict without the two keys (every old config) loads with None.
    old_keys = {k: v for k, v in data.items() if k not in ("course", "validation_samples")}
    assert len(old_keys) == 7
    old = Randomization(**old_keys)
    assert old.course is None
    assert old.validation_samples is None
    assert old == replace(randomization, course=None, validation_samples=None)
    assert EvolutionConfig.from_dict({**config.to_dict(), "randomization": old_keys}) == replace(
        config, randomization=old,
    )
    # validation_samples does not need a course block.
    assert Randomization(validation_samples=1).validation_samples == 1
    assert Randomization(validation_samples=50).course is None


# --- T29 --------------------------------------------------------------------


def test_validation_set_size() -> None:
    randomization = Randomization(samples=2, validation_samples=12, course=CourseRandomization())
    config = EvolutionConfig(seed=5, randomization=randomization)
    scenarios = validation_scenarios(config)
    assert len(scenarios) == 13
    assert scenarios[0] == NOMINAL
    assert scenarios == validation_scenarios(config)
    assert _ramps(scenarios) == 6
    assert _ramps(scenarios[1:]) == 6
    # 4 base permutations x 3 rotations: every surface in every slot once per block.
    for block in range(4):
        rotations = scenarios[1 + 3 * block: 4 + 3 * block]
        base = rotations[0].course_order
        assert [s.course_order for s in rotations] == [
            tuple(base[(k + i) % 3] for k in range(3)) for i in range(3)
        ]
    assert sum(len(s.course_friction) for s in scenarios[1:]) == 36
    assert scenarios[1:] == randomization.draw(np.random.default_rng([5, 2]), 12)
    # Another seed is another set; the samples count does not enter.
    assert validation_scenarios(replace(config, seed=6)) != scenarios
    assert validation_scenarios(
        EvolutionConfig(seed=5, randomization=replace(randomization, samples=7)),
    ) == scenarios
    # validation_samples None = samples, as before.
    plain = EvolutionConfig(seed=5, randomization=Randomization(samples=2, course=CourseRandomization()))
    assert len(validation_scenarios(plain)) == 3
    assert validation_scenarios(plain)[0] == NOMINAL
    assert len(validation_scenarios(
        EvolutionConfig(seed=5, randomization=Randomization(samples=2, validation_samples=5)),
    )) == 6
    assert validation_scenarios(EvolutionConfig(seed=5)) == ()


def test_recipe_validation_set_has_three_ramps() -> None:
    # The recommended course run (README section 5): 4 training courses, 12
    # validation courses, a ramp in a quarter of the draws, so the validation
    # set holds exactly floor/ceil(12 x 0.25) = 3 ramps (6 at the default 0.5).
    recipe = Randomization(
        samples=4, validation_samples=12,
        course=CourseRandomization(ramp_probability=0.25, ramp_angle=(5.0, 10.0)),
    )
    scenarios = validation_scenarios(EvolutionConfig(seed=5, randomization=recipe))
    assert len(scenarios) == 13
    assert scenarios[0] == NOMINAL
    assert _ramps(scenarios) == 3
    assert all(5.0 <= s.ramp_angle_deg <= 10.0 for s in scenarios[1:] if s.ramp_angle_deg)
    for block in range(4):
        rotations = scenarios[1 + 3 * block: 4 + 3 * block]
        base = rotations[0].course_order
        assert [s.course_order for s in rotations] == [
            tuple(base[(k + i) % 3] for k in range(3)) for i in range(3)
        ]
    for seed in (1, 42, 2026):
        assert _ramps(validation_scenarios(EvolutionConfig(seed=seed, randomization=recipe))) == 3
    half = replace(recipe, course=replace(recipe.course, ramp_probability=0.5))
    assert _ramps(validation_scenarios(EvolutionConfig(seed=5, randomization=half))) == 6


# --- T39 ----------------------------------------------------------------------


def _heldout():
    """``experiments/heldout.py`` imported from its file (it is a script)."""
    location = PROJECT / "experiments" / "heldout.py"
    module_spec = importlib.util.spec_from_file_location("heldout_course", location)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_random_course_is_fixed_and_course_only() -> None:
    scenario = random_course(7)
    assert scenario == random_course(7)
    assert scenario != random_course(8)
    assert isinstance(scenario, Scenario)
    assert _old(scenario) == {
        "friction_scale": 1.0, "servo_scale": 1.0, "extra_delay": 0.0, "extra_payload": 0.0,
        "phase": 0.0, "bump_seed": None,
    }
    assert sorted(scenario.course_order) == [0, 1, 2]
    assert len(scenario.course_friction) == 3
    assert all(0.3 <= f <= 1.2 for f in scenario.course_friction)
    assert all(0.005 <= t <= 0.05 for t in scenario.course_torsional)
    assert scenario.ramp_angle_deg == 0.0 or 5.0 <= scenario.ramp_angle_deg <= 15.0
    assert 0.3 <= scenario.ramp_run <= 0.5
    assert 1.0 <= scenario.ramp_at <= 2.0
    # The default course block on its own generator, [seed, 3].
    expected = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=CourseRandomization(),
    ).draw(np.random.default_rng([7, 3]), 1)[0]
    assert scenario == replace(expected, bump_seed=None)
    # Over many seeds about half carry a ramp, and the seed-7 draw is pinned.
    assert 30 <= _ramps([random_course(seed) for seed in range(100)]) <= 70
    assert Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))) == scenario

    # The heldout block (experiments/heldout.py): 12 fixed random courses from
    # their own generator (seed 2027), exactly 6 with a ramp, every old field
    # nominal, and the seed-2026 rows (T6) untouched.
    heldout = _heldout()
    courses = heldout.course_scenarios()
    assert len(courses) == 12
    assert courses == heldout.course_scenarios()
    assert len(set(courses)) == 12
    assert _ramps(courses) == 6
    nominal_old = {
        "friction_scale": 1.0, "servo_scale": 1.0, "extra_delay": 0.0, "extra_payload": 0.0,
        "phase": 0.0, "bump_seed": None,
    }
    assert all(_old(course) == nominal_old for course in courses)
    assert all(sorted(course.course_order) == [0, 1, 2] for course in courses)
    assert all(len(course.course_friction) == 3 for course in courses)
    assert all(1.0 <= course.ramp_at <= 2.0 for course in courses)
    # The same block as random_course, drawn 12 at a time from default_rng(2027).
    drawn = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=CourseRandomization(),
    ).draw(np.random.default_rng(2027), 12)
    assert courses == [replace(course, bump_seed=None) for course in drawn]
    assert courses[0] != random_course(2027)
    # The seed-2026 rows keep their own generator and their count.
    assert len(heldout.held_out_scenarios()) == 12
    assert heldout.held_out_scenarios()[0].bump_seed == 26
    assert heldout.COURSE_RUNS == ("fast-l-robust", "race24-cpg", "race24-legs-forever")
    assert set(heldout.COURSE_RUNS) <= set(heldout.RUNS)


# --- T32 --------------------------------------------------------------------


def test_evaluator_keys_on_course_and_flat() -> None:
    spec = EvalSpec(morphology=SHORT, terrains=(TERRAINS["course"], TERRAINS["flat"]))
    evaluator = Evaluator(spec)
    genome = evaluator.encoding.prior()
    scenarios = Randomization(
        samples=2, course=CourseRandomization(ramp_probability=1.0),
    ).draw(np.random.default_rng(1), 2)
    assert all(s.course_order != (0, 1, 2) or s.course_friction for s in scenarios)
    result = evaluator.evaluate(genome, (), scenarios)
    assert list(result["terrains"]) == ["course#0", "course#1", "flat#0", "flat#1"]
    fitnesses = [r["fitness"] for r in result["terrains"].values()]
    assert result["fitness"] == float(np.mean(fitnesses))
    assert all(r["duration"] >= MIN_EVAL_SECONDS - 1e-9 for r in result["terrains"].values())
    assert all("lane" in r for r in result["terrains"].values())
    # The flat floor ignores the course fields; the course does not.
    stripped = tuple(Scenario(**_old(s)) for s in scenarios)
    plain = evaluator.evaluate(genome, (), stripped)
    assert plain["terrains"]["flat#0"] == result["terrains"]["flat#0"]
    assert plain["terrains"]["flat#1"] == result["terrains"]["flat#1"]
    assert plain["terrains"]["course#0"] != result["terrains"]["course#0"]
    # The min aggregate works the same way over the four keys.
    worst = Evaluator(replace(spec, aggregate="min")).evaluate(genome, (), scenarios)
    assert worst["fitness"] == min(r["fitness"] for r in worst["terrains"].values())
    assert worst["terrains"] == result["terrains"]


# --- T33 --------------------------------------------------------------------


def test_preflight_builds_every_spec_terrain_and_checks_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = EvolutionConfig(randomization=Randomization(course=CourseRandomization()))
    preflight(COURSE, config)
    preflight(EvalSpec(morphology=SHORT, terrains=(TERRAINS["course"], TERRAINS["flat"])), config)
    preflight(COURSE, EvolutionConfig(randomization=Randomization()))  # old-style draws on a course
    preflight(COURSE, EvolutionConfig())
    four = EvolutionConfig(randomization=Randomization(course=CourseRandomization(sections=4)))
    with pytest.raises(ValueError, match="sections"):
        preflight(COURSE, four)
    two = EvalSpec(morphology=SHORT, terrains=(
        Terrain.as_course("course", (TERRAINS["linoleum"], TERRAINS["carpet"])),
    ))
    with pytest.raises(ValueError, match="sections"):
        preflight(two, config)
    preflight(two, EvolutionConfig(randomization=Randomization(course=CourseRandomization(sections=2))))
    with pytest.raises(ValueError, match="--terrains course"):
        preflight(FLAT, config)
    with pytest.raises(ValueError, match="--terrains course"):
        preflight(EvalSpec(morphology=SHORT, terrains=()),
                  replace(config, friction_range=(0.3, 1.2)))

    # Every course terrain of the spec is built (the morphology check on the
    # default floor stays).
    built: list[Terrain | None] = []
    real = HexapodSim

    def spy(morphology: HexapodConfig | None = None, terrain: Terrain | None = None,
            config: object = None) -> HexapodSim:
        built.append(terrain)
        return real(morphology, terrain, config)

    monkeypatch.setattr(evolve_module, "HexapodSim", spy)
    other = Terrain.as_course("other", (TERRAINS["flat"], TERRAINS["carpet"], TERRAINS["linoleum"]),
                              ramp_angle_deg=10.0, ramp_at=1.5)
    preflight(EvalSpec(morphology=SHORT, terrains=(TERRAINS["course"], TERRAINS["flat"], other)), config)
    assert [t.name for t in built if t is not None] == ["course", "other"]
    assert None in built
    monkeypatch.undo()

    # A course the simulator cannot build fails in preflight, so nothing is
    # written: evolve() leaves no directory and the CLI exits 2 with error:.
    def broken(morphology: HexapodConfig | None = None, terrain: Terrain | None = None,
               config: object = None) -> HexapodSim:
        if terrain is not None and terrain.is_course:
            msg = "cannot build the course world"
            raise ValueError(msg)
        return real(morphology, terrain, config)

    monkeypatch.setattr(evolve_module, "HexapodSim", broken)
    with pytest.raises(ValueError, match="cannot build"):
        preflight(COURSE, config)
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="cannot build"):
        evolve(COURSE, replace(config, generations=1, popsize=4), run_dir)
    assert not run_dir.exists()
    args = ["--out", str(tmp_path), "--name", "cli", "--terrains", "course", "--generations", "1",
            "--popsize", "4", "--workers", "1"]
    assert evolve_module.main(args) == 2
    assert capsys.readouterr().err.startswith("error: cannot build")
    assert not (tmp_path / "cli").exists()


# --- T30 --------------------------------------------------------------------


def _best_column(run: Path) -> list[str]:
    return [line.split(",")[2] for line in (run / "history.csv").read_text().splitlines()]


def _search_columns(run: Path) -> list[list[str]]:
    rows = (run / "history.csv").read_text().splitlines()
    header = rows[0].split(",")
    keep = [header.index(k) for k in ("generation", "evaluations", "best", "mean", "worst",
                                      "best_ever", "champion", "sigma", "restart", "popsize")]
    return [[row.split(",")[i] for i in keep] for row in rows[1:]]


def test_course_run_is_reproducible_and_survives_stop_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = EvolutionConfig(
        generations=3, popsize=4, seed=4,
        randomization=Randomization(samples=2, course=CourseRandomization()),
    )
    first = evolve(COURSE, config, tmp_path / "a")
    second = evolve(COURSE, config, tmp_path / "b")
    assert _search_columns(tmp_path / "a") == _search_columns(tmp_path / "b")
    assert first["fitness"] == second["fitness"]
    assert first["terrains"] == second["terrains"]
    assert set(first["terrains"]) == {"course#0", "course#1", "course#2"}
    validation = [Scenario.from_dict(d) for d in first["validation_scenarios"]]
    assert validation == list(validation_scenarios(config))
    assert validation[0] == NOMINAL
    assert all(sorted(s.course_order) == [0, 1, 2] for s in validation[1:])
    assert all(len(s.course_friction) == 3 for s in validation[1:])
    on_disk = json.loads((tmp_path / "a" / "best.json").read_text())
    assert on_disk["validation_scenarios"][1]["course_order"] == list(validation[1].course_order)
    # best.json holds Scenario.to_dict() through JSON (tuples as lists).
    assert on_disk["validation_scenarios"][0] == json.loads(json.dumps(NOMINAL.to_dict()))
    assert [Scenario.from_dict(d) for d in on_disk["validation_scenarios"]] == validation
    assert all("lane" in r for r in on_disk["terrains"].values())
    saved = json.loads((tmp_path / "a" / "config.json").read_text())
    assert saved["evolution"]["randomization"]["course"] == CourseRandomization().to_dict()
    assert saved["evolution"]["randomization"]["validation_samples"] is None
    assert EvolutionConfig.from_dict(saved["evolution"]) == config

    calls = {"n": 0}
    original = EvaluationPool.evaluate

    def stop(self: EvaluationPool, *args: object, **kwargs: object):  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == 5:  # the rollouts of generation 2
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(EvaluationPool, "evaluate", stop)
        stopped = evolve(COURSE, config, tmp_path / "split")
    assert stopped["interrupted"] is True
    assert len(_best_column(tmp_path / "split")) == 3  # header + generations 0 and 1
    resumed = resume(tmp_path / "split")
    assert resumed["finished"] is True
    assert _best_column(tmp_path / "split") == _best_column(tmp_path / "a")
    assert _search_columns(tmp_path / "split") == _search_columns(tmp_path / "a")
    assert resumed["fitness"] == first["fitness"]
    assert resumed["terrains"] == first["terrains"]


# --- T34 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        ["--randomize-course"],  # no course terrain to act on
        ["--ramp", "20", "0.4", "1.0"],  # a ramp needs a course
        ["--ramp", "10", "0.4", "0.5"],
        ["--course-step", "0.02"],
        ["--course-step", "0.003"],  # the step needs a course too
        ["--course-friction", "1.2", "0.3"],
        ["--ramp-probability", "1.5"],
        ["--ramp-at", "0.5", "2"],
        ["--validation-samples", "0"],
        ["--validation-samples", "4"],  # without --randomize
        ["--terrains", "course", "--duration", "40"],
        # The same ranges with a course, so the checks themselves are exercised.
        ["--terrains", "course", "--ramp", "31", "0.4", "1.0"],
        ["--terrains", "course", "--ramp", "10", "0.4", "0.5"],
        ["--terrains", "course", "--ramp", "10", "5", "40"],
        ["--terrains", "course", "--course-step", "0.02"],
        ["--terrains", "course", "--course-step", "-0.001"],
        ["--terrains", "course", "--course-friction", "1.2", "0.3"],
        ["--terrains", "course", "--course-friction", "0.5"],
        ["--terrains", "course", "--course-friction", "none"],
        ["--terrains", "course", "--course-torsional", "0.1", "0.01"],
        ["--terrains", "course", "--ramp-probability", "1.5"],
        ["--terrains", "course", "--ramp-angle", "5", "40"],
        ["--terrains", "course", "--ramp-run", "0.01", "0.5"],
        ["--terrains", "course", "--ramp-at", "0.5", "2"],
        ["--terrains", "course", "--ramp-at", "48", "49", "--ramp-run", "0.3", "0.5"],
        ["--terrains", "course", "--validation-samples", "0"],
        ["--terrains", "course", "--randomize", "--validation-samples", "51"],
        ["--terrains", "course", "--validation-samples", "4"],
        ["--terrains", "course", "--no-randomize-course", "--course-shuffle"],
        ["--terrains", "course", "--no-randomize-course", "--ramp-probability", "0.5"],
        ["--terrains", "course", "--randomize-course", "--randomize-samples", "0"],
        ["--terrains", "flat", "--randomize-course"],
        ["--terrains", "flat", "--course-friction", "0.3", "1.2"],
    ],
)
def test_cli_validates_the_course_flags_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str],
) -> None:
    args = ["--out", str(tmp_path), "--name", "bad", "--generations", "1", "--popsize", "4",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not (tmp_path / "bad").exists()
    assert list(tmp_path.iterdir()) == []


def test_course_step_needs_a_carpet_section() -> None:
    """The step is the carpet edge: a course without a carpet section
    (a user-built course in a parent's config.json) refuses it."""
    no_carpet = EvalSpec(morphology=SHORT, terrains=(
        Terrain.as_course("course", (TERRAINS["linoleum"], TERRAINS["flat"])),
    ))
    args = evolve_module._parse_args(["--course-step", "0.003"])
    with pytest.raises(ValueError, match="carpet"):
        evolve_module._spec_from_args(args, no_carpet)
    stepped = evolve_module._spec_from_args(args, COURSE)
    assert stepped.terrains[0].sections[1].height == 0.003
    assert stepped.terrains[0].sections[1].name == "carpet"
    assert stepped.terrains[0].with_sections(TERRAINS["course"].sections) == TERRAINS["course"]
    # A ramp of 0 deg is "no ramp" and leaves nothing new in the dict.
    flat_ramp = evolve_module._spec_from_args(
        evolve_module._parse_args(["--ramp", "0", "0.4", "1.0"]), COURSE,
    )
    assert flat_ramp.terrains[0] == TERRAINS["course"]
    assert flat_ramp.terrains[0].to_dict() == TERRAINS["course"].to_dict()


# --- T35 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def course_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A course + flat run made through the CLI with every course flag and
    no --name (T35); T36 branches from it. Returns the run and its stdout."""
    out = tmp_path_factory.mktemp("course-cli")
    args = ["--out", str(out), "--terrains", "course", "flat", "--ramp", "10", "0.4", "1.2",
            "--course-step", "0.003", "--randomize-course", "--course-friction", "0.4", "1.1",
            "--validation-samples", "4", "--randomize-samples", "2", "--generations", "1",
            "--popsize", "4", "--workers", "1"]
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert evolve_module.main(args) == 0
    runs = [path for path in out.iterdir() if (path / "config.json").exists()]
    assert len(runs) == 1
    return runs[0], stdout.getvalue()


def test_cli_records_the_course_in_config_json(course_run: tuple[Path, str]) -> None:
    run, stdout = course_run
    assert "course" in run.name
    saved = json.loads((run / "config.json").read_text())
    course, flat = saved["spec"]["terrains"]
    assert len(course["sections"]) == 3
    assert (course["ramp_angle_deg"], course["ramp_run"], course["ramp_at"]) == (10.0, 0.4, 1.2)
    assert [section["name"] for section in course["sections"]] == ["linoleum", "carpet", "flat"]
    assert course["sections"][1]["height"] == 0.003
    assert "height" not in course["sections"][0]
    assert len(flat) == 8  # a plain floor keeps exactly the old keys
    assert flat == TERRAINS["flat"].to_dict()
    randomization = saved["evolution"]["randomization"]
    assert randomization["course"]["friction"] == [0.4, 1.1]
    assert randomization["course"]["shuffle"] is True
    assert randomization["course"]["ramp_probability"] == 0.5
    assert randomization["course"]["torsional"] == list(CourseRandomization().torsional)
    assert randomization["validation_samples"] == 4
    assert randomization["samples"] == 2
    spec = EvalSpec.from_dict(saved["spec"])
    assert spec.terrains[0] == _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.2)
    assert spec.terrains[1] == TERRAINS["flat"]
    config = EvolutionConfig.from_dict(saved["evolution"])
    assert config.randomization == Randomization(
        samples=2, validation_samples=4, course=CourseRandomization(friction=(0.4, 1.1)),
    )

    record = json.loads((run / "best.json").read_text())
    scenarios = record["validation_scenarios"]
    assert len(scenarios) == 5
    assert scenarios[0] == json.loads(json.dumps(NOMINAL.to_dict()))
    assert all(sorted(s["course_order"]) == [0, 1, 2] for s in scenarios[1:])
    assert all(len(s["course_friction"]) == 3 for s in scenarios[1:])
    assert all(0.4 <= f <= 1.1 for s in scenarios[1:] for f in s["course_friction"])
    assert sum(s["ramp_angle_deg"] > 0 for s in scenarios[1:]) == 2
    assert [Scenario.from_dict(s) for s in scenarios] == list(validation_scenarios(config))
    assert list(record["terrains"]) == [f"course#{i}" for i in range(5)] + [
        f"flat#{i}" for i in range(5)]
    # The rollouts line counts the training rollouts and the champion check.
    assert "4 rollout(s) of 15 s per genome" in stdout
    assert "10 per champion check" in stdout


# --- T36 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def four_floor_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A fast-l-robust-style parent: four floors, --randomize, a calibration,
    no course block. Returns the run and the calibration file."""
    out = tmp_path_factory.mktemp("four-floors")
    lab = out / "lab.json"
    lab.write_text(json.dumps({"terrain_friction": {"carpet": 0.7, "linoleum": 0.35}}))
    args = ["--out", str(out), "--name", "robust", "--terrains", "flat", "linoleum", "carpet",
            "rugged_carpet", "--randomize", "--randomize-samples", "1", "--calibration", str(lab),
            "--generations", "1", "--popsize", "2", "--workers", "1"]
    assert evolve_module.main(args) == 0
    return out / "robust", lab


def _branch(parent: Path, out: Path, name: str, *extra: str) -> dict:
    args = ["--branch-from", str(parent), "--out", str(out), "--name", name, "--generations", "1",
            "--workers", "1", "--popsize", "2", *extra]
    assert evolve_module.main(args) == 0
    return json.loads((out / name / "config.json").read_text())


def test_branch_inherits_the_course_settings(
    course_run: tuple[Path, str], four_floor_run: tuple[Path, Path], tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parent, _ = course_run
    parent_saved = json.loads((parent / "config.json").read_text())
    parent_terrains = parent_saved["spec"]["terrains"]
    parent_randomization = parent_saved["evolution"]["randomization"]

    # No terrain flags: the course (ramp, step), the course block and the
    # validation set size are copied; only the given flags appear as changes.
    kept = _branch(parent, tmp_path, "kept")
    assert kept["spec"]["terrains"] == parent_terrains
    assert kept["evolution"]["randomization"] == parent_randomization
    assert kept["evolution"]["randomization"]["validation_samples"] == 4
    assert set(kept["branched_from"]["changes"]) == {"evolution.sigma0", "evolution.popsize"}

    # --ramp replaces the inherited ramp and nothing else.
    ramped = _branch(parent, tmp_path, "ramped", "--ramp", "5", "0.3", "1.5")
    course = ramped["spec"]["terrains"][0]
    assert (course["ramp_angle_deg"], course["ramp_run"], course["ramp_at"]) == (5.0, 0.3, 1.5)
    assert course["sections"] == parent_terrains[0]["sections"]
    assert ramped["spec"]["terrains"][1] == parent_terrains[1]
    assert ramped["evolution"]["randomization"] == parent_randomization
    changes = ramped["branched_from"]["changes"]
    assert "spec.terrains" in changes
    assert changes["spec.terrains"] == [parent_terrains, ramped["spec"]["terrains"]]
    assert not any(key.startswith("evolution.randomization") for key in changes)

    # --terrains course on a branch is the parent's own course, not the preset.
    base_spec = EvalSpec.from_dict(parent_saved["spec"])
    spec = evolve_module._spec_from_args(
        evolve_module._parse_args(["--terrains", "course"]), base_spec,
    )
    assert spec.terrains == (base_spec.terrains[0],)
    assert spec.terrains[0] != TERRAINS["course"]
    # ... and --course-step on top changes only the step.
    spec = evolve_module._spec_from_args(
        evolve_module._parse_args(["--terrains", "course", "--course-step", "0.006"]), base_spec,
    )
    assert spec.terrains[0].sections[1].height == 0.006
    assert spec.terrains[0].ramp_angle_deg == 10.0

    # --terrains flat alone: the inherited course block has no course to act on.
    args = ["--branch-from", str(parent), "--out", str(tmp_path), "--name", "flat",
            "--generations", "1", "--workers", "1", "--popsize", "2", "--terrains", "flat"]
    assert evolve_module.main(args) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert "--terrains course" in err
    assert not (tmp_path / "flat").exists()

    # --no-randomize-course drops the block and keeps the old randomisation.
    plain = _branch(parent, tmp_path, "plain", "--terrains", "flat", "--no-randomize-course")
    assert plain["spec"]["terrains"] == [TERRAINS["flat"].to_dict()]
    assert plain["evolution"]["randomization"] == {**parent_randomization, "course": None}
    assert plain["evolution"]["randomization"]["validation_samples"] == 4
    changes = plain["branched_from"]["changes"]
    assert changes["evolution.randomization.course"] == [parent_randomization["course"], None]
    assert "spec.terrains" in changes
    record = json.loads((tmp_path / "plain" / "best.json").read_text())
    assert len(record["validation_scenarios"]) == 5  # validation_samples kept
    assert all(s["course_order"] == [] for s in record["validation_scenarios"])

    # A branch of a four-floor randomised run onto the course: the course
    # comes under the parent's calibration, the course block is new.
    robust, lab = four_floor_run
    robust_saved = json.loads((robust / "config.json").read_text())
    assert robust_saved["evolution"]["randomization"]["course"] is None
    onto = _branch(robust, tmp_path, "onto", "--terrains", "course", "--randomize-course")
    course = onto["spec"]["terrains"][0]
    assert [s["name"] for s in course["sections"]] == ["linoleum", "carpet", "flat"]
    assert [s["friction"] for s in course["sections"]] == [0.35, 0.7, 1.0]
    assert course["friction"] == 0.35  # a course's own surface is slot 0's
    assert onto["spec"]["calibration"] == robust_saved["spec"]["calibration"]
    assert onto["evolution"]["randomization"]["course"] == CourseRandomization().to_dict()
    assert onto["evolution"]["randomization"]["samples"] == 1
    changes = onto["branched_from"]["changes"]
    assert {"spec.terrains", "evolution.randomization.course"} <= set(changes)
    assert changes["evolution.randomization.course"] == [None, CourseRandomization().to_dict()]
    assert not any(key.startswith("evolution.randomization.") and key != "evolution.randomization.course"
                   for key in changes)
    # Band flags imply the block and replace on top of its defaults.
    band = _branch(robust, tmp_path, "band", "--terrains", "course", "--course-friction", "off",
                   "--ramp-angle", "5", "10", "--ramp-probability", "0.25",
                   "--validation-samples", "8")
    block = band["evolution"]["randomization"]["course"]
    assert block == CourseRandomization(friction=None, ramp_angle=(5.0, 10.0),
                                        ramp_probability=0.25).to_dict()
    assert band["evolution"]["randomization"]["validation_samples"] == 8
    assert len(json.loads((tmp_path / "band" / "best.json").read_text())["validation_scenarios"]) == 9


# --- T38 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def replay_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A finished randomised course run: best.json carries a validation set
    of NOMINAL plus one course draw (``course#0`` / ``course#1``)."""
    run_dir = tmp_path_factory.mktemp("runs") / "course-rc"
    evolve(
        COURSE,
        EvolutionConfig(
            generations=1, popsize=4, seed=2,
            randomization=Randomization(samples=1, course=CourseRandomization()),
        ),
        run_dir,
    )
    return run_dir


def _row(out: str, terrain: str) -> list[str]:
    """The replay table row of ``terrain``: terrain, fitness, forward, ..."""
    return next(line for line in out.splitlines() if line.split()[:1] == [terrain]).split()


def _lane(row: list[str]) -> float:
    """The ``lane m`` column, last after ``3 m in`` ('-' or 'x.x s')."""
    return float(row[10] if row[9] == "-" else row[11])


def test_replay_and_report_accept_a_scenario(  # noqa: PLR0915 - one CLI walk-through
    replay_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay, report  # noqa: PLC0415

    run = str(replay_run)
    record = json.loads((replay_run / "best.json").read_text())
    assert len(record["validation_scenarios"]) == 2
    capsys.readouterr()

    # --scenario N: validation scenario N of best.json, named in the header;
    # the lane the robot needed is the last column, fitness stays column 1.
    assert replay.main([run, "--terrains", "course", "--scenario", "1"]) == 0
    out = capsys.readouterr().out
    header = next(line for line in out.splitlines() if line.split()[:1] == ["terrain"])
    assert header.split()[1] == "fitness"
    assert header.split()[-2:] == ["lane", "m"]
    assert "validation scenario 1" in out
    row = _row(out, "course")
    assert float(row[1]) == pytest.approx(record["terrains"]["course#1"]["fitness"], abs=5e-4)
    assert 0.5 < _lane(row) < 2.0
    # --scenario 0 is the nominal course, the record's course#0.
    assert replay.main([run, "--terrains", "course", "--scenario", "0"]) == 0
    nominal = capsys.readouterr().out
    assert float(_row(nominal, "course")[1]) == pytest.approx(
        record["terrains"]["course#0"]["fitness"], abs=5e-4,
    )
    assert _row(nominal, "course")[1:3] != row[1:3]
    # Out of range, or a run without a validation set: error exit 2, no table.
    assert replay.main([run, "--terrains", "course", "--scenario", "9"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "--scenario" in captured.err
    assert captured.out == ""
    assert replay.main([run, "--terrains", "course", "--scenario", "-1"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.out == ""
    plain = tmp_path / "plain"
    evolve(FLAT, EvolutionConfig(generations=1, popsize=4, seed=2), plain)
    capsys.readouterr()
    assert replay.main([str(plain), "--terrains", "course", "--scenario", "1"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.out == ""
    assert replay.main([str(plain), "--terrains", "course", "--scenario", "0"]) == 2
    assert capsys.readouterr().err.startswith("error:")

    # --random-course SEED: a fixed random course, named; identical twice.
    assert replay.main([run, "--terrains", "course", "--random-course", "3"]) == 0
    first = capsys.readouterr().out
    assert replay.main([run, "--terrains", "course", "--random-course", "3"]) == 0
    second = capsys.readouterr().out
    assert "random course 3" in first
    assert _row(first, "course") == _row(second, "course")
    assert _row(first, "course")[1:3] != _row(nominal, "course")[1:3]
    # ... on the plain floors of the same call it only applies its old
    # (nominal) fields, so the flat row is the plain flat row.
    assert replay.main([run, "--terrains", "flat", "course", "--random-course", "3"]) == 0
    both = capsys.readouterr().out
    assert _row(both, "course") == _row(first, "course")
    assert replay.main([run, "--terrains", "flat"]) == 0
    assert _row(both, "flat") == _row(capsys.readouterr().out, "flat")

    # --scenario and --random-course are mutually exclusive.
    with pytest.raises(SystemExit) as info:
        replay.main([run, "--terrains", "course", "--scenario", "1", "--random-course", "3"])
    assert info.value.code == 2
    capsys.readouterr()

    # --ramp DEG RUN AT: the nominal ramp of the course terrain (a 30 s race
    # rollout, so this gait reaches it); refused without a course or out of
    # range, before anything is printed.
    assert replay.main([run, "--terrains", "course", "--race"]) == 0
    level = _row(capsys.readouterr().out, "course")
    assert replay.main([run, "--terrains", "course", "--race", "--ramp", "10", "0.4", "1.2"]) == 0
    ramped = capsys.readouterr().out
    assert "ramp" in ramped
    assert _row(ramped, "course")[1:3] != level[1:3]
    assert replay.main([run, "--terrains", "flat", "--ramp", "10", "0.4", "1.2"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "course" in captured.err
    assert captured.out == ""
    assert replay.main([run, "--terrains", "course", "--ramp", "40", "0.4", "1.2"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.out == ""

    # report --race with a random course: the race table, a course column.
    assert report.main([run, "--race", "--terrains", "flat", "course", "--random-course", "3"]) == 0
    table = capsys.readouterr().out
    assert "time to cover 3 m" in table
    assert "random course 3" in table
    columns = next(line for line in table.splitlines() if line.startswith("run")).split()
    assert columns[1:3] == ["flat", "course"]
    # report measures the lane (champion_results below) but keeps its
    # one-column-per-floor table: only replay prints ``lane m``.
    assert columns == ["run", "flat", "course", "setup"]
    assert "lane" not in table
    # champion_results keeps its positional signature and takes the scenario
    # and ramp as keywords; the scenario gives the replay row.
    results = report.champion_results(replay_run, ["course"], 15.0, None, scenario=random_course(3))
    assert float(_row(first, "course")[1]) == pytest.approx(results["course"].fitness, abs=5e-4)
    assert float(_row(first, "course")[2]) == pytest.approx(results["course"].forward, abs=5e-4)
    assert results["course"].lane == pytest.approx(_lane(_row(first, "course")), abs=5e-3)
    assert report.champion_results(replay_run, ["course"], 15.0)["course"].fitness == pytest.approx(
        record["terrains"]["course#0"]["fitness"],
    )
    with_ramp = report.champion_results(replay_run, ["course"], 30.0, ramp=(10.0, 0.4, 1.2))
    without = report.champion_results(replay_run, ["course"], 30.0)
    assert with_ramp["course"].forward != without["course"].forward
    assert with_ramp["course"].lane is not None
    assert report.main([run, "--terrains", "course", "--ramp", "10", "0.4", "1.2"]) == 0
    assert "ramp" in capsys.readouterr().out
    assert report.main([run, "--terrains", "flat", "--ramp", "10", "0.4", "1.2"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert captured.out == ""


# --- T40 (task 8: the heldout block's course jobs) ----------------------------


def test_heldout_course_block_runs_one_job(monkeypatch: pytest.MonkeyPatch) -> None:
    from hexapod import report  # noqa: PLC0415

    heldout = _heldout()
    run = PROJECT / "runs" / "fast-l-robust"  # the race body; read-only
    if not (run / "best.json").is_file():
        pytest.skip(f"{run / 'best.json'} is not available")
    monkeypatch.setattr(heldout, "DURATION", 15.0)

    # The course jobs come after the old ones, with the same tuple shape; the
    # ``course`` selector keeps the course jobs only.
    old_jobs = heldout.jobs_for({"fast-l-robust"}, course_only=False)
    course_jobs = heldout.jobs_for({"fast-l-robust"}, course_only=True)
    assert len(old_jobs) == 3 * 13 + 13
    assert [job[3] for job in old_jobs[: 3 * 13]] == [
        terrain for terrain in heldout.TERRAIN_NAMES for _ in range(13)
    ]
    assert old_jobs[3 * 13:] == course_jobs
    assert len(course_jobs) == 13
    assert all(job[3] == "course" for job in course_jobs)
    assert course_jobs[0][4] == Scenario()
    assert [job[4] for job in course_jobs[1:]] == heldout.course_scenarios()
    assert [job[0] for job in heldout.jobs_for(set(), course_only=True)] == [
        label for label in heldout.COURSE_RUNS for _ in range(13)
    ]
    assert heldout.jobs_for({"marathon"}, course_only=True) == []
    assert len(heldout.jobs_for({"marathon"}, course_only=False)) == 3 * 13

    scenario = heldout.course_scenarios()[0]
    row = heldout.evaluate(("fast-l-robust", str(run), {}, "course", scenario))
    assert len(row) == 9
    label, terrain, too_low, lowest, lateral, time_to_3m, failed, legs, lane = row
    assert (label, terrain) == ("fast-l-robust", "course")
    assert failed is False
    assert 1.2 <= lane <= 2.0
    assert time_to_3m is None or 0.0 < time_to_3m <= 15.0
    assert 0.0 <= too_low <= 1.0
    assert lateral >= 0.0
    assert legs is not None
    # The same rollout as the report's champion_results, number for number.
    result = report.champion_results(run, ["course"], 15.0, scenario=scenario)["course"]
    assert (too_low, lowest, lateral, time_to_3m, legs, lane) == (
        result.body_too_low, result.min_clearance, abs(result.lateral), result.time_to_3m,
        result.min_leg_gap, result.lane,
    )
    # The old block keeps its indices and gains the lane at the end.
    old_row = heldout.evaluate(("fast-l-robust", str(run), {}, "linoleum", Scenario()))
    assert len(old_row) == 9
    assert old_row[:2] == ("fast-l-robust", "linoleum")
    assert old_row[6] is False
    assert 1.2 <= old_row[8] <= 2.0


def test_heldout_rejects_labels_outside_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # A new champion (the README recipe's course-fl) must be added to RUNS
    # as well as COURSE_RUNS: main() rejects any label outside RUNS before
    # COURSE_RUNS is consulted, and COURSE_RUNS alone gives it no course jobs.
    heldout = _heldout()
    monkeypatch.setattr(sys, "argv", ["heldout.py", "course", "course-fl"])
    assert heldout.main() == 2
    err = capsys.readouterr().err
    assert "unknown champions ['course-fl']" in err
    heldout.COURSE_RUNS = (*heldout.COURSE_RUNS, "course-fl")
    assert heldout.main() == 2
    assert "unknown champions ['course-fl']" in capsys.readouterr().err
    assert heldout.jobs_for({"course-fl"}, course_only=True) == []
    heldout.RUNS["course-fl"] = ("runs/course-fl", {})
    jobs = heldout.jobs_for({"course-fl"}, course_only=True)
    assert len(jobs) == 13
    assert all(job[:4] == ("course-fl", "runs/course-fl", {}, "course") for job in jobs)
    assert [job[4] for job in jobs] == [Scenario(), *heldout.course_scenarios()]
    # In RUNS but not in COURSE_RUNS: the old block only, no course row.
    heldout.COURSE_RUNS = heldout.COURSE_RUNS[:-1]
    assert heldout.jobs_for({"course-fl"}, course_only=True) == []
    assert len(heldout.jobs_for({"course-fl"}, course_only=False)) == 3 * 13


def test_docs_match_the_course_block_and_the_ppo_neat_clis(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review of task 10 (documentation). README experiment-plan item 5 states
    # the zero-shot no-ramp result on the six ramp-free courses of the 12
    # (README section 2, METHODOLOGY 9.14 and heldout.course_scenarios()
    # agree on 12 courses, 6 with a ramp); and CLAUDE.md must not claim a
    # `--terrains` flag for PPO/NEAT: neither CLI has one (their floors are
    # the module constants ppo.FLOORS / neat.PROTOCOL_FLOORS).
    courses = _heldout().course_scenarios()
    assert len(courses) == 12
    assert sum(not scenario.ramp_angle_deg for scenario in courses) == 6
    readme = (PROJECT / "README.md").read_text()
    item = readme[readme.index("**5. Harden on the race course"):]
    item = " ".join(item[:item.index("```")].split())
    assert "on the six random courses without a ramp (of 12)" in item
    assert "12 random courses without a ramp" not in item

    from hexapod import neat, ppo

    assert ppo.FLOORS == neat.PROTOCOL_FLOORS == ("linoleum", "carpet", "rugged_carpet")
    for module in (ppo, neat):
        with pytest.raises(SystemExit) as stop:
            module._parse_args(["--help"])  # noqa: SLF001 - the CLI parser
        assert stop.value.code == 0
        usage = capsys.readouterr().out
        assert "--terrains" not in usage
        assert "--floor" not in usage
    status = " ".join((PROJECT / "CLAUDE.md").read_text().split())
    assert "PPO/NEAT accept `--terrains course`" not in status
    assert ("PPO/NEAT have no `--terrains` flag (floors fixed in `ppo.FLOORS` / "
            "`neat.PROTOCOL_FLOORS`)") in status


# --- real surfaces, task S4 (surface_design.md 8: T45, T55-T57) ---------------

LAB = EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"],))
# The four Scenario fields of task S3, in field order, and their defaults.
SURFACE_SCENARIO_FIELDS = ("ramp_offset", "ramp_top", "bump_shift", "bump_softness")
SURFACE_SCENARIO_DEFAULTS = (None, None, (), None)
# T28's literal: the eight keys CourseRandomization wrote before S4, in order.
OLD_BLOCK_KEYS = ("sections", "shuffle", "friction", "torsional", "ramp_probability",
                  "ramp_angle", "ramp_run", "ramp_at")


def _surface_fields(scenario: Scenario) -> tuple:
    return tuple(getattr(scenario, name) for name in SURFACE_SCENARIO_FIELDS)


def _calls(randomization: Randomization, seed: int, count: int) -> list[tuple[str, int]]:
    counting = _CountingRng(seed)
    randomization.draw(counting, count)
    return counting.calls


# --- T45 --------------------------------------------------------------------


def test_per_surface_bands_draw_the_scalar_floats() -> None:
    scalar = CourseRandomization()
    pairs = CourseRandomization(friction=((0.3, 1.2),) * 3, torsional=((0.005, 0.05),) * 3)
    assert pairs.friction == ((0.3, 1.2), (0.3, 1.2), (0.3, 1.2))
    assert pairs.torsional == ((0.005, 0.05), (0.005, 0.05), (0.005, 0.05))
    assert all(type(v) is float for pair in pairs.friction for v in pair)
    assert pairs != scalar
    # Three equal pairs draw exactly the scalar band's floats (one vectorised
    # call of n values per band per scenario, the same stream).
    for seed, count in ((1, 1), (3, 3), (7, 4), (11, 12)):
        assert Randomization(course=pairs).draw(np.random.default_rng(seed), count) == (
            Randomization(course=scalar).draw(np.random.default_rng(seed), count)
        )
        assert _calls(Randomization(course=pairs), seed, count) == _calls(
            Randomization(course=scalar), seed, count,
        )
    # Different bands per surface index: every surface's draw lies in its own band.
    lab = CourseRandomization(
        friction=((0.25, 0.5), (0.25, 0.6), (0.45, 1.0)),
        torsional=((0.005, 0.01), (0.01, 0.02), (0.02, 0.03)),
    )
    draws = Randomization(course=lab).draw(np.random.default_rng(5), 30)
    for scenario in draws:
        for i, (low, high) in enumerate(lab.friction):
            assert low <= scenario.course_friction[i] <= high
        for i, (low, high) in enumerate(lab.torsional):
            assert low <= scenario.course_torsional[i] <= high
        assert all(type(v) is float
                   for v in (*scenario.course_friction, *scenario.course_torsional))
    assert any(f > 0.6 for s in draws for f in s.course_friction[2:])  # the mat's band is wider
    # The draw count depends on the configuration only; the six old fields
    # of the same seed are the course-less ones (T26) under either band form.
    assert _calls(Randomization(course=lab), 5, 30) == _calls(Randomization(course=scalar), 5, 30)
    assert [_old(s) for s in draws] == [
        _old(s) for s in Randomization().draw(np.random.default_rng(5), 30)
    ]
    # The written-out recipe agrees for the per-surface form too.
    for randomization in (Randomization(course=pairs), Randomization(course=lab),
                          Randomization(course=CourseRandomization(
                              sections=2, shuffle=False, friction=((0.3, 1.2), (0.5, 0.6)),
                              torsional=None))):
        for seed, count in ((1, 1), (3, 3), (7, 4), (11, 12)):
            assert randomization.draw(np.random.default_rng(seed), count) == _replay_draw(
                randomization, np.random.default_rng(seed), count,
            )

    # Validation: one LOW HIGH pair per surface (sections), each a valid band.
    for bad in (
        ((0.3, 1.2),) * 2, ((0.3, 1.2),) * 4, ((1.2, 0.3), (0.3, 1.2), (0.3, 1.2)),
        ((0.0, 1.0), (0.3, 1.2), (0.3, 1.2)), ((0.3, 1.2), (0.3,), (0.3, 1.2)),
        ((0.3, 1.2), "wide", (0.3, 1.2)), (0.3, (0.3, 1.2), (0.3, 1.2)),
        ((0.3, 3.5), (0.3, 1.2), (0.3, 1.2)), ((0.3, 1.2), (0.3, 1.2), (True, 1.2)),
    ):
        with pytest.raises(ValueError, match="randomization course friction"):
            CourseRandomization(friction=bad)
    with pytest.raises(ValueError, match="randomization course torsional"):
        CourseRandomization(torsional=((0.005, 0.05),) * 2)
    with pytest.raises(ValueError, match="randomization course torsional"):
        CourseRandomization(torsional=((0.005, 0.05), (0.005, 1.5), (0.005, 0.05)))
    assert CourseRandomization(sections=1, friction=((0.3, 1.2),)).friction == ((0.3, 1.2),)

    # Serialisation: lists of pairs under the same key, the eight-key literal
    # of T28 untouched, the JSON round trip and the config.json path (lists).
    data = lab.to_dict()
    assert tuple(data) == OLD_BLOCK_KEYS
    assert data["friction"] == [[0.25, 0.5], [0.25, 0.6], [0.45, 1.0]]
    assert data["torsional"] == [[0.005, 0.01], [0.01, 0.02], [0.02, 0.03]]
    assert data == json.loads(json.dumps(data))
    assert CourseRandomization.from_dict(json.loads(json.dumps(data))) == lab
    loaded = CourseRandomization(friction=[[0.25, 0.5], [0.25, 0.6], [0.45, 1]])
    assert loaded.friction == ((0.25, 0.5), (0.25, 0.6), (0.45, 1.0))
    assert all(type(v) is float for pair in loaded.friction for v in pair)
    assert loaded == replace(lab, torsional=scalar.torsional)
    assert hash(loaded) == hash(replace(lab, torsional=scalar.torsional))
    assert Randomization(course=data).course == lab
    assert CourseRandomization().to_dict() == {
        "sections": 3, "shuffle": True, "friction": [0.3, 1.2], "torsional": [0.005, 0.05],
        "ramp_probability": 0.5, "ramp_angle": [5.0, 15.0], "ramp_run": [0.3, 0.5],
        "ramp_at": [1.0, 2.0],
    }
    config = EvolutionConfig(seed=3, randomization=Randomization(course=lab))
    assert EvolutionConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config


# --- T55 --------------------------------------------------------------------


def test_surface_tail_draws_only_when_configured() -> None:  # noqa: PLR0915 - one draw walk-through
    # The default block makes none of the new draws: the four surface fields
    # keep their defaults, and T28's dict has no new key.
    for scenario in Randomization(course=CourseRandomization()).draw(np.random.default_rng(2), 6):
        assert _surface_fields(scenario) == SURFACE_SCENARIO_DEFAULTS
    assert set(CourseRandomization().to_dict()) == set(OLD_BLOCK_KEYS)

    # The lab block (surface_design.md 2.3, 3.1, 4.4, 4.6): its surface order
    # is the lab preset's, the ramp is always on, the mat shifts and squeezes.
    assert LAB_COURSE_BLOCK == CourseRandomization(
        friction=((0.25, 0.5), (0.25, 0.6), (0.45, 1.0)), torsional=(0.005, 0.03),
        ramp_probability=1.0, ramp_angle=(8.0, 12.0), ramp_run=(0.45, 0.55),
        bump_shift=True, bump_softness=(0.0, 1.5),
    )
    assert LAB_COURSE_BLOCK.ramp_at == (1.0, 2.0)  # drawn and ignored on a tied course
    assert (LAB_COURSE_BLOCK.ramp_offset, LAB_COURSE_BLOCK.ramp_top) == (None, None)
    assert [s.name for s in TERRAINS["lab"].sections] == ["cardboard", "turf", "bumpmat"]
    assert set(COURSE_BLOCKS) == {"lab", "race"} and COURSE_BLOCKS["lab"] is LAB_COURSE_BLOCK
    preflight(LAB, EvolutionConfig(randomization=Randomization(course=LAB_COURSE_BLOCK)))

    lab = Randomization(course=LAB_COURSE_BLOCK)
    draws = lab.draw(np.random.default_rng(2), 12)
    for scenario in draws:
        u, v, flip = scenario.bump_shift
        assert 0.0 <= u < 1.0 and 0.0 <= v < 1.0
        assert type(u) is float and type(v) is float
        assert flip in (0, 1) and type(flip) is int
        assert 0.0 <= scenario.bump_softness <= 1.5 and type(scenario.bump_softness) is float
        # The softness scale has no dead zone (S12): every draw of the band is a
        # setting of its own, never the rigid build (only exactly 0 is that).
        assert scenario.bump_softness > 0.0
        assert bump_contact_params(scenario.bump_softness) != (BUMP_RIGID_SOLREF, BUMP_RIGID_SOLIMP)
        assert scenario.ramp_offset is None and scenario.ramp_top is None
        assert 8.0 <= scenario.ramp_angle_deg <= 12.0
        assert 0.45 <= scenario.ramp_run <= 0.55
        assert 1.0 <= scenario.ramp_at <= 2.0
        json.dumps(scenario.to_dict())
        # Stored and read back (best.json), the shift is a tuple again (T5's case).
        back = Scenario.from_dict(json.loads(json.dumps(scenario.to_dict())))
        assert back == scenario and isinstance(back.bump_shift, tuple)
        assert hash(back) == hash(scenario)
        # Every lab draw resolves on the lab course: the foot follows the turf's slot.
        layout = course_layout(TERRAINS["lab"], scenario)
        assert layout.ramp is not None
        assert layout.ramp[2] == layout.slot_of(1) * 1.0
    assert {s.bump_shift[2] for s in draws} == {0, 1}
    assert len({s.bump_shift for s in draws}) == 12
    assert {course_layout(TERRAINS["lab"], s).ramp[2] for s in draws} == {0.0, 1.0, 2.0}
    # The tail comes after the generic course draws of each scenario: the old
    # six fields are the course-less ones, and a single scenario's generic
    # fields are those of the same block without the tail.
    assert [_old(s) for s in draws] == [_old(s) for s in Randomization().draw(
        np.random.default_rng(2), 12,
    )]
    without_tail = Randomization(course=replace(LAB_COURSE_BLOCK, bump_shift=False,
                                                bump_softness=None))
    assert _course_fields(lab.draw(np.random.default_rng(2), 1)[0]) == _course_fields(
        without_tail.draw(np.random.default_rng(2), 1)[0],
    )
    assert _surface_fields(without_tail.draw(np.random.default_rng(2), 1)[0]) == (
        SURFACE_SCENARIO_DEFAULTS
    )

    # ramp_offset / ramp_top bands are drawn whether or not the ramp is on
    # (like run and at), as floats in their bands.
    offset = Randomization(course=CourseRandomization(
        ramp_probability=0.5, ramp_offset=(0.0, 0.5), ramp_top=(0.0, 1.0),
    ))
    scenarios = offset.draw(np.random.default_rng(4), 12)
    assert _ramps(scenarios) == 6
    for scenario in scenarios:
        assert 0.0 <= scenario.ramp_offset <= 0.5 and type(scenario.ramp_offset) is float
        assert 0.0 <= scenario.ramp_top <= 1.0 and type(scenario.ramp_top) is float
        assert scenario.bump_shift == () and scenario.bump_softness is None
    off = Randomization(course=CourseRandomization(ramp_probability=0.0, ramp_offset=(0.0, 0.5)))
    for scenario in off.draw(np.random.default_rng(4), 4):
        assert scenario.ramp_angle_deg is None
        assert 0.0 <= scenario.ramp_offset <= 0.5
    # The draw count depends on the configuration only, never on the outcomes
    # (the ramp on or off), and each switch adds exactly its own draws per
    # scenario: offset 1, top 1, shift 2 (uniform(2), integers), softness 1.
    outcomes = {}
    everything = Randomization(course=CourseRandomization(
        ramp_probability=0.5, ramp_offset=(0.0, 0.5), bump_shift=True, bump_softness=(0.0, 1.5),
    ))
    for seed in range(8):
        counting = _CountingRng(seed)
        scenario = everything.draw(counting, 1)[0]
        outcomes[seed] = (tuple(counting.calls), scenario.ramp_angle_deg != 0.0)
    assert {on for _, on in outcomes.values()} == {True, False}
    assert len({calls for calls, _ in outcomes.values()}) == 1
    base = len(_calls(Randomization(course=CourseRandomization()), 1, 4))
    for block, extra in (
        (CourseRandomization(ramp_offset=(0.0, 0.5)), 1),
        (CourseRandomization(ramp_top=(0.0, 1.0)), 1),
        (CourseRandomization(bump_shift=True), 2),
        (CourseRandomization(bump_softness=(0.0, 1.5)), 1),
        (CourseRandomization(ramp_offset=(0.0, 0.5), ramp_top=(0.0, 1.0), bump_shift=True,
                             bump_softness=(0.0, 1.5)), 5),
    ):
        assert len(_calls(Randomization(course=block), 1, 4)) == base + 4 * extra, block
    # The written-out recipe (steps 12-15 gated, in field order) agrees.
    for randomization in (
        lab, offset, off, everything,
        Randomization(course=CourseRandomization(bump_shift=True)),
        Randomization(course=CourseRandomization(bump_softness=(0.0, MAX_BUMP_SOFTNESS_MM))),
        Randomization(samples=4, start_phase=False, bump_seeds=1,
                      course=replace(LAB_COURSE_BLOCK, ramp_offset=(0.0, 0.5))),
    ):
        for seed, count in ((1, 1), (3, 3), (7, 4), (11, 12)):
            assert randomization.draw(np.random.default_rng(seed), count) == _replay_draw(
                randomization, np.random.default_rng(seed), count,
            ), (randomization, seed, count)

    # Validation of the new bands, and bump_shift is a switch.
    for kwargs in (
        {"ramp_offset": (0.5, 0.2)}, {"ramp_offset": (-0.1, 0.5)}, {"ramp_offset": (0.0, 11.0)},
        {"ramp_offset": (0.5,)}, {"ramp_top": (0.0, MAX_RAMP_TOP_M + 0.5)}, {"ramp_top": (1.0, 0.0)},
        {"bump_softness": (0.0, MAX_BUMP_SOFTNESS_MM + 1)}, {"bump_softness": (2.0, 1.0)},
        {"bump_softness": (-1.0, 1.0)}, {"bump_shift": 1}, {"bump_shift": None},
        {"bump_shift": "yes"},
        # an absolute ramp's plateau must fit too: at HIGH + 2 run HIGH + top HIGH
        {"ramp_at": (40.0, 45.0), "ramp_run": (0.3, 2.0), "ramp_top": (0.0, 1.0)},
    ):
        with pytest.raises(ValueError, match="randomization course"):
            CourseRandomization(**kwargs)
    CourseRandomization(ramp_at=(40.0, 45.0), ramp_run=(0.3, 2.0))  # 49 <= 49.25
    CourseRandomization(ramp_at=(40.0, 45.0), ramp_run=(0.3, 2.0), ramp_top=(0.0, 0.25))
    CourseRandomization(ramp_offset=(0.0, 10.0), ramp_top=(0.0, MAX_RAMP_TOP_M),
                        bump_softness=(0.0, MAX_BUMP_SOFTNESS_MM), bump_shift=False)
    # The new keys are written only when non-default (T28's literal and the
    # lineage changes of stored branches hold); from_dict defaults them.
    data = LAB_COURSE_BLOCK.to_dict()
    assert tuple(data) == (*OLD_BLOCK_KEYS, "bump_shift", "bump_softness")
    assert data["bump_shift"] is True
    assert data["bump_softness"] == [0.0, 1.5]
    assert CourseRandomization.from_dict(json.loads(json.dumps(data))) == LAB_COURSE_BLOCK
    full = CourseRandomization(ramp_offset=(0.0, 0.5), ramp_top=(0.0, 1.0), bump_shift=True,
                               bump_softness=(0.0, 1.5))
    assert tuple(full.to_dict()) == (*OLD_BLOCK_KEYS, "ramp_offset", "ramp_top", "bump_shift",
                                     "bump_softness")
    assert full.to_dict()["ramp_offset"] == [0.0, 0.5]
    assert full.to_dict()["ramp_top"] == [0.0, 1.0]
    assert CourseRandomization.from_dict(json.loads(json.dumps(full.to_dict()))) == full
    assert CourseRandomization.from_dict(dict(zip(OLD_BLOCK_KEYS, (
        3, True, [0.3, 1.2], [0.005, 0.05], 0.5, [5.0, 15.0], [0.3, 0.5], [1.0, 2.0],
    ), strict=True))) == CourseRandomization()
    config = EvolutionConfig(seed=3, randomization=lab)
    assert EvolutionConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert Randomization(course=json.loads(json.dumps(data))).course == LAB_COURSE_BLOCK
    with pytest.raises(TypeError):
        CourseRandomization.from_dict({**data, "bump_flip": True})
    # The validation set of a lab run: NOMINAL + the fixed lab draws.
    scenarios = validation_scenarios(EvolutionConfig(seed=5, randomization=replace(
        lab, samples=2, validation_samples=12,
    )))
    assert len(scenarios) == 13
    assert scenarios[0] == NOMINAL
    assert _ramps(scenarios) == 12
    assert all(len(s.bump_shift) == 3 for s in scenarios[1:])
    assert scenarios[1:] == lab.draw(np.random.default_rng([5, 2]), 12)


# --- preflight on the lab course (S4) ------------------------------------------


def test_preflight_checks_the_surface_block_against_the_course() -> None:  # noqa: PLR0915
    lab_block = EvolutionConfig(randomization=Randomization(course=LAB_COURSE_BLOCK))
    preflight(LAB, lab_block)
    preflight(EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"], TERRAINS["flat"])), lab_block)
    preflight(LAB, EvolutionConfig(randomization=Randomization(course=CourseRandomization())))
    preflight(LAB, EvolutionConfig())

    def config(**kwargs: object) -> EvolutionConfig:
        return EvolutionConfig(randomization=Randomization(course=CourseRandomization(**kwargs)))

    # A ramp_top band needs a nominal plateau (the ramp_top box is built only then).
    with pytest.raises(ValueError, match="ramp_top"):
        preflight(LAB, config(ramp_top=(0.0, 1.0)))
    with pytest.raises(ValueError, match="ramp_top"):
        preflight(COURSE, config(ramp_top=(0.0, 1.0)))
    plateau = EvalSpec(morphology=SHORT, terrains=(replace(TERRAINS["lab"], ramp_top=0.5),))
    preflight(plateau, config(ramp_top=(0.0, 1.0)))
    with pytest.raises(ValueError, match="ramp_top"):
        preflight(EvalSpec(morphology=SHORT, terrains=(plateau.terrains[0], TERRAINS["course"])),
                  config(ramp_top=(0.0, 1.0)))

    # A bump_shift or bump_softness block needs a mat on every course terrain.
    sections = TERRAINS["lab"].sections
    flat_mat = EvalSpec(morphology=SHORT, terrains=(
        TERRAINS["lab"].with_sections((*sections[:2], replace(sections[2], bumps=""))),
    ))
    for block in (config(bump_shift=True), config(bump_softness=(0.0, 1.5))):
        preflight(LAB, block)
        with pytest.raises(ValueError, match="bump"):
            preflight(COURSE, block)
        with pytest.raises(ValueError, match="bump"):
            preflight(flat_mat, block)
        with pytest.raises(ValueError, match="bump"):
            preflight(EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"], TERRAINS["course"])),
                      block)

    # A ramp_offset band needs a tied ramp and must fit the section.
    preflight(LAB, config(ramp_offset=(0.0, 0.5)))
    preflight(LAB, config(ramp_offset=(0.0, 1.0)))
    with pytest.raises(ValueError, match="ramp_offset"):
        preflight(COURSE, config(ramp_offset=(0.0, 0.5)))
    with pytest.raises(ValueError, match="ramp_offset"):
        preflight(LAB, config(ramp_offset=(0.0, 1.5)))

    # The tied ramp must fit the course from the last slot with the band
    # maxima: (n - 1) L + offset HIGH + 2 run HIGH + top HIGH <= COURSE_END_M
    # (Terrain checks the nominal values; the shuffle may draw the section last).
    long = Terrain.as_course(
        "long", (TERRAINS["cardboard"], TERRAINS["turf"], TERRAINS["bumpmat"], TERRAINS["flat"]),
        section_length=10.0, ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", ramp_top=2.0,
    )  # nominal from the last slot: 30 + 0 + 1 + 2 = 33 m
    long_spec = EvalSpec(morphology=SHORT, terrains=(long,))
    fits = {"sections": 4, "ramp_run": (0.3, 5.0), "ramp_top": (0.0, 2.0)}  # 30 + 0 + 10 + 2 = 42
    preflight(long_spec, config(**fits))
    preflight(long_spec, config(**fits, ramp_offset=(0.0, 7.25)))  # exactly COURSE_END_M
    with pytest.raises(ValueError, match=f"{COURSE_END_M:g}"):
        preflight(long_spec, config(**fits, ramp_offset=(0.0, 7.26)))
    with pytest.raises(ValueError, match=f"{COURSE_END_M:g}"):
        preflight(long_spec, config(**fits, ramp_offset=(0.0, 10.0)))
    # Without ramp draws (p = 0) the nominal run and top count, not their bands.
    preflight(long_spec, config(**fits, ramp_probability=0.0, ramp_offset=(0.0, 10.0)))  # 43 m
    # An absolute ramp with a nominal plateau and no top band: the nominal top counts.
    plateau_abs = Terrain.as_course(
        "plat", (TERRAINS["linoleum"], TERRAINS["carpet"], TERRAINS["flat"]),
        section_length=10.0, ramp_angle_deg=10.0, ramp_run=0.5, ramp_at=40.0, ramp_top=2.0,
    )  # nominal: 40 + 1 + 2 = 43 m
    with pytest.raises(ValueError, match=f"{COURSE_END_M:g}"):
        preflight(EvalSpec(morphology=SHORT, terrains=(plateau_abs,)),
                  config(ramp_at=(40.0, 45.0), ramp_run=(0.3, 2.0)))  # 45 + 4 + 2 = 51 m
    preflight(EvalSpec(morphology=SHORT, terrains=(plateau_abs,)),
              config(ramp_at=(40.0, 44.0), ramp_run=(0.3, 1.5)))  # 44 + 3 + 2 = 49 m


# --- the terrain flags (S4) ------------------------------------------------------


def _spec(base: EvalSpec, *argv: str) -> EvalSpec:
    return evolve_module._spec_from_args(evolve_module._parse_args(list(argv)), base)


def _block(base: EvalSpec, base_config: EvolutionConfig, *argv: str) -> CourseRandomization | None:
    """The course block of ``argv`` on top of ``base_config``, whose course is
    ``base``'s (what ``main`` passes for a branch: the parent's terrains index
    an inherited per-surface band)."""
    args = evolve_module._parse_args(list(argv))
    spec = evolve_module._spec_from_args(args, base)
    config = evolve_module._config_from_args(args, base_config, branching=False,
                                             terrains=spec.terrains,
                                             parent_terrains=base.terrains)
    return None if config.randomization is None else config.randomization.course


def test_surface_terrain_flags() -> None:  # noqa: PLR0915 - one flag walk-through
    lab = TERRAINS["lab"]
    # --ramp DEG RUN AT clears the tie; --ramp-in SECTION DEG RUN OFFSET sets it
    # (ramp_at stays as it was, drawn-and-ignored territory).
    absolute = _spec(LAB, "--ramp", "10", "0.4", "1.5").terrains[0]
    assert absolute.ramp_in == ""
    assert (absolute.ramp_angle_deg, absolute.ramp_run, absolute.ramp_at) == (10.0, 0.4, 1.5)
    assert "ramp_in" not in absolute.to_dict()
    assert absolute.sections == lab.sections
    assert course_layout(absolute).ramp == (10.0, 0.4, 1.5)
    # ... and the tied ramp's offset with it: an absolute ramp records no
    # stale ramp_offset the layout would ignore.
    offset_base = EvalSpec(morphology=SHORT, terrains=(replace(lab, ramp_offset=0.25),))
    back = _spec(offset_base, "--ramp", "10", "0.4", "1.5").terrains[0]
    assert (back.ramp_in, back.ramp_offset) == ("", 0.0)
    assert "ramp_offset" not in back.to_dict()
    assert back == absolute
    tied = _spec(LAB, "--ramp-in", "turf", "12", "0.45", "0.25").terrains[0]
    assert (tied.ramp_in, tied.ramp_angle_deg, tied.ramp_run, tied.ramp_offset) == (
        "turf", 12.0, 0.45, 0.25,
    )
    assert tied.ramp_at == lab.ramp_at
    assert course_layout(tied).ramp == (12.0, 0.45, 1.25)
    on_carpet = _spec(COURSE, "--ramp-in", "carpet", "10", "0.4", "0.5").terrains[0]
    assert on_carpet.ramp_in == "carpet"
    assert course_layout(on_carpet).ramp == (10.0, 0.4, 1.5)
    assert course_layout(on_carpet, Scenario(course_order=(2, 0, 1))).ramp == (10.0, 0.4, 2.5)
    assert _spec(LAB, "--ramp-in", "turf", "0", "0.5", "0").terrains[0].ramp_angle_deg == 0.0
    for argv in (("--ramp-in", "grass", "10", "0.5", "0"), ("--ramp-in", "turf", "10", "0.5", "1.5"),
                 ("--ramp-in", "turf", "10", "x", "0"), ("--ramp-in", "turf", "31", "0.5", "0"),
                 ("--ramp", "10", "0.4", "1.5", "--ramp-in", "turf", "10", "0.5", "0")):
        with pytest.raises(ValueError):
            _spec(LAB, *argv)
    with pytest.raises(ValueError, match="--terrains course"):
        _spec(FLAT, "--ramp-in", "turf", "10", "0.5", "0")
    # --ramp-top M: the nominal plateau.
    assert _spec(LAB, "--ramp-top", "0.5").terrains[0].ramp_top == 0.5
    assert _spec(LAB, "--ramp-top", "0.5").terrains[0] == replace(lab, ramp_top=0.5)
    with pytest.raises(ValueError, match="ramp_top"):
        _spec(LAB, "--ramp-top", str(MAX_RAMP_TOP_M + 1))
    with pytest.raises(ValueError, match="--terrains course"):
        _spec(FLAT, "--ramp-top", "0.5")
    # --course-order: the nominal order; the course's own surface is the new
    # slot 0's, the tie and the bumps follow their sections.
    ordered = _spec(LAB, "--course-order", "bumpmat", "cardboard", "turf").terrains[0]
    assert [s.name for s in ordered.sections] == ["bumpmat", "cardboard", "turf"]
    assert ordered.sections == (lab.sections[2], lab.sections[0], lab.sections[1])
    assert ordered.friction == TERRAINS["bumpmat"].friction
    assert ordered.ramp_in == "turf"
    assert course_layout(ordered).ramp == (10.0, 0.5, 2.0)
    assert ordered.sections[0].bumps == "sparse"
    assert ordered == lab.with_sections(ordered.sections)
    for names in (("bumpmat", "cardboard"), ("bumpmat", "cardboard", "cardboard"),
                  ("bumpmat", "cardboard", "grass"), ("bumpmat", "cardboard", "turf", "turf")):
        with pytest.raises(ValueError, match="--course-order"):
            _spec(LAB, "--course-order", *names)
    with pytest.raises(ValueError, match="--terrains course"):
        _spec(FLAT, "--course-order", "cardboard", "turf", "bumpmat")
    # --section-height NAME M (repeatable) generalises --course-step.
    heights = _spec(LAB, "--section-height", "turf", "0.006", "--section-height", "cardboard",
                    "0.005").terrains[0]
    assert [s.height for s in heights.sections] == [0.005, 0.006, 0.003]
    assert heights == lab.with_sections(heights.sections)
    with pytest.raises(ValueError, match="--section-height"):
        _spec(LAB, "--section-height", "grass", "0.005")
    with pytest.raises(ValueError, match="height"):
        _spec(LAB, "--section-height", "turf", "0.02")
    with pytest.raises(ValueError, match="--terrains course"):
        _spec(FLAT, "--section-height", "turf", "0.005")
    with pytest.raises(ValueError, match="carpet"):
        _spec(LAB, "--course-step", "0.003")  # the step stays the carpet's
    # --bumps / --bump-strips / --bump-patches / --bump-seed set the section
    # named bumpmat; off flattens it; all four need such a section.
    flat_mat = _spec(LAB, "--bumps", "off").terrains[0]
    assert flat_mat.sections[2].bumps == ""
    assert flat_mat.sections[2] == replace(lab.sections[2], bumps="")
    assert "bumps" not in flat_mat.to_dict()["sections"][2]
    restored = _spec(EvalSpec(morphology=SHORT, terrains=(flat_mat,)), "--bumps", "sparse")
    assert restored.terrains[0] == lab
    tuned = _spec(LAB, "--bump-strips", "along", "--bump-patches", "1", "--bump-seed", "7")
    mat = tuned.terrains[0].sections[2]
    assert (mat.bumps, mat.bump_strips, mat.bump_patches, mat.bump_seed) == ("sparse", "along", 1, 7)
    assert tuned.terrains[0].sections[:2] == lab.sections[:2]
    for argv in (("--bumps", "dense"), ("--bump-strips", "diagonal"), ("--bump-patches", "0"),
                 ("--bump-patches", "60"), ("--bump-seed", "-1")):
        with pytest.raises(ValueError):
            _spec(LAB, *argv)
    for argv in (("--bumps", "sparse"), ("--bumps", "off"), ("--bump-strips", "along"),
                 ("--bump-patches", "2"), ("--bump-seed", "1")):
        with pytest.raises(ValueError, match="bumpmat"):
            _spec(COURSE, *argv)
        with pytest.raises(ValueError, match="--terrains course"):
            _spec(FLAT, *argv)
    # The flags compose: the order first, then the sections' edits, then the ramp.
    combined = _spec(LAB, "--course-order", "turf", "bumpmat", "cardboard", "--bumps", "off",
                     "--section-height", "turf", "0.006", "--ramp", "8", "0.4", "1.2",
                     "--ramp-top", "0.3").terrains[0]
    assert [s.name for s in combined.sections] == ["turf", "bumpmat", "cardboard"]
    assert combined.sections[0].height == 0.006
    assert combined.sections[1].bumps == ""
    assert (combined.ramp_in, combined.ramp_angle_deg, combined.ramp_at, combined.ramp_top) == (
        "", 8.0, 1.2, 0.3,
    )
    assert combined == Terrain.as_course(
        "lab", (replace(lab.sections[1], height=0.006), replace(lab.sections[2], bumps=""),
                lab.sections[0]),
        ramp_angle_deg=8.0, ramp_run=0.4, ramp_at=1.2, ramp_top=0.3,
    )


def test_surface_band_flags() -> None:  # noqa: PLR0915 - one flag walk-through
    plain = EvolutionConfig()
    # --course-friction-of NAME LO HI: names resolved against the course's
    # sections; unnamed surfaces keep the scalar band (given, inherited or default).
    block = _block(LAB, plain, "--course-friction-of", "turf", "0.25", "0.6")
    assert block.friction == ((0.3, 1.2), (0.25, 0.6), (0.3, 1.2))
    assert block == CourseRandomization(friction=((0.3, 1.2), (0.25, 0.6), (0.3, 1.2)))
    block = _block(LAB, plain, "--course-friction", "0.4", "1.0", "--course-friction-of", "turf",
                   "0.25", "0.6")
    assert block.friction == ((0.4, 1.0), (0.25, 0.6), (0.4, 1.0))
    block = _block(LAB, plain, "--course-friction-of", "cardboard", "0.25", "0.5",
                   "--course-friction-of", "turf", "0.25", "0.6", "--course-friction-of",
                   "bumpmat", "0.45", "1.0", "--course-torsional-of", "bumpmat", "0.01", "0.03")
    assert block.friction == LAB_COURSE_BLOCK.friction
    assert block.torsional == ((0.005, 0.05), (0.005, 0.05), (0.01, 0.03))
    # ... the index follows the course's (reordered) section order
    block = _block(LAB, plain, "--course-order", "turf", "cardboard", "bumpmat",
                   "--course-friction-of", "turf", "0.25", "0.6")
    assert block.friction == ((0.25, 0.6), (0.3, 1.2), (0.3, 1.2))
    # ... and an inherited per-surface band changes only the named surface.
    inherited = EvolutionConfig(randomization=Randomization(course=LAB_COURSE_BLOCK))
    block = _block(LAB, inherited, "--course-friction-of", "turf", "0.3", "0.7")
    assert block == replace(LAB_COURSE_BLOCK, friction=((0.25, 0.5), (0.3, 0.7), (0.45, 1.0)))
    assert _block(LAB, inherited, "--course-friction", "0.5", "0.9").friction == (0.5, 0.9)
    assert _block(LAB, inherited, "--course-friction", "off").friction is None
    # An inherited per-surface band is indexed by the parent's section order:
    # when the course is reordered (--course-order) the pairs follow their
    # surfaces by name, and a named surface is set after the reorder.
    lab = TERRAINS["lab"]
    reordered = _block(LAB, inherited, "--course-order", "bumpmat", "cardboard", "turf")
    assert reordered.friction == ((0.45, 1.0), (0.25, 0.5), (0.25, 0.6))
    assert reordered == replace(LAB_COURSE_BLOCK, shuffle=False,
                                friction=((0.45, 1.0), (0.25, 0.5), (0.25, 0.6)))
    pairs = EvolutionConfig(randomization=Randomization(course=replace(
        LAB_COURSE_BLOCK, torsional=((0.005, 0.03), (0.01, 0.04), (0.02, 0.05)),
    )))
    block = _block(LAB, pairs, "--course-order", "turf", "bumpmat", "cardboard",
                   "--course-friction-of", "turf", "0.3", "0.7")
    assert block.friction == ((0.3, 0.7), (0.45, 1.0), (0.25, 0.5))
    assert block.torsional == ((0.01, 0.04), (0.02, 0.05), (0.005, 0.03))
    # A parent whose course is already in another order than the preset:
    # --terrains lab keeps the parent's own course, so nothing moves; a
    # further --course-order moves the pairs from that order.
    mat_first = EvalSpec(morphology=SHORT, terrains=(
        lab.with_sections((lab.sections[2], lab.sections[0], lab.sections[1])),
    ))
    assert _block(mat_first, inherited, "--terrains", "lab") == LAB_COURSE_BLOCK
    assert _block(mat_first, inherited, "--terrains", "lab", "--course-order", "cardboard",
                  "turf", "bumpmat").friction == ((0.25, 0.6), (0.45, 1.0), (0.25, 0.5))
    # The pairs cannot follow names the new course does not have: an error,
    # unless the scalar band replaces them or every surface is named.
    with pytest.raises(ValueError, match="--course-friction-of"):
        _block(LAB, inherited, "--terrains", "course")
    with pytest.raises(ValueError, match="--course-friction-of"):
        _block(LAB, inherited, "--terrains", "course", "--course-friction-of", "carpet", "0.3",
               "0.5")
    assert _block(LAB, inherited, "--terrains", "course", "--course-friction", "0.3", "1.2") == (
        replace(LAB_COURSE_BLOCK, friction=(0.3, 1.2))
    )
    assert _block(LAB, inherited, "--terrains", "course", "--course-friction", "off").friction is None
    assert _block(LAB, inherited, "--terrains", "course", "--course-friction-of", "linoleum",
                  "0.3", "0.5", "--course-friction-of", "carpet", "0.4", "0.6",
                  "--course-friction-of", "flat", "0.5", "0.7").friction == (
        (0.3, 0.5), (0.4, 0.6), (0.5, 0.7),
    )
    for argv in (
        ("--course-friction-of", "grass", "0.3", "0.5"),
        ("--course-friction-of", "turf", "0.3", "0.5", "--course-friction-of", "turf", "0.3", "0.6"),
        ("--course-friction-of", "turf", "0.5", "0.3"),
        ("--course-friction-of", "turf", "0.3", "x"),
        ("--course-friction", "off", "--course-friction-of", "turf", "0.3", "0.5"),
        ("--course-torsional-of", "turf", "0.1", "0.01"),
        ("--course-torsional", "off", "--course-torsional-of", "turf", "0.01", "0.03"),
        ("--no-randomize-course", "--course-friction-of", "turf", "0.3", "0.5"),
        ("--no-randomize-course", "--bump-shift"),
        ("--no-randomize-course", "--bump-softness", "0", "1"),
        ("--no-randomize-course", "--ramp-offset", "0", "0.5"),
    ):
        with pytest.raises(ValueError):
            _block(LAB, plain, *argv)
    with pytest.raises(ValueError, match="--terrains course"):
        _block(FLAT, plain, "--course-friction-of", "turf", "0.3", "0.5")
    # The new band flags imply the block, accept off, and --bump-shift is a switch.
    assert _block(LAB, plain, "--ramp-offset", "0", "0.5") == CourseRandomization(
        ramp_offset=(0.0, 0.5),
    )
    assert _block(LAB, plain, "--ramp-top", "0.5", "--ramp-top-band", "0", "1") == (
        CourseRandomization(ramp_top=(0.0, 1.0))
    )
    assert _block(LAB, plain, "--bump-shift") == CourseRandomization(bump_shift=True)
    assert _block(LAB, plain, "--bump-softness", "0", "1.5") == CourseRandomization(
        bump_softness=(0.0, 1.5),
    )
    assert _block(LAB, plain, "--bump-shift", "--bump-softness", "0", "1.5", "--ramp-offset",
                  "0", "0.5") == CourseRandomization(bump_shift=True, bump_softness=(0.0, 1.5),
                                                     ramp_offset=(0.0, 0.5))
    assert _block(LAB, inherited, "--no-bump-shift", "--bump-softness", "off",
                  "--ramp-offset", "off") == replace(LAB_COURSE_BLOCK, bump_shift=False,
                                                     bump_softness=None)
    assert _block(LAB, inherited) == LAB_COURSE_BLOCK
    assert _block(LAB, plain) is None
    # --course-order implies --no-course-shuffle on a block (unless --course-shuffle
    # is given), and is only a terrain flag without one.
    assert _block(LAB, plain, "--course-order", "turf", "cardboard", "bumpmat") is None
    assert _block(LAB, plain, "--course-order", "turf", "cardboard", "bumpmat",
                  "--randomize-course").shuffle is False
    assert _block(LAB, inherited, "--course-order", "turf", "cardboard", "bumpmat").shuffle is False
    assert _block(LAB, inherited, "--course-order", "turf", "cardboard", "bumpmat",
                  "--course-shuffle").shuffle is True
    assert _block(LAB, plain, "--randomize-course").shuffle is True


def test_main_notes_on_a_tied_ramp() -> None:
    """The ignored-ramp_at note says which section orders are drawn, and the
    slope note counts the validation scenarios whose tied ramp starts under
    the robot's front, measured on the model (surface_design.md 3.2, 3.3)."""
    shuffled = EvolutionConfig(randomization=Randomization(course=LAB_COURSE_BLOCK))
    (note,) = evolve_module._tied_ramp_notes(LAB, shuffled)
    assert "'lab'" in note and "'turf'" in note and "ramp_at" in note and "ignored" in note
    assert "under every drawn section order" in note
    fixed = EvolutionConfig(randomization=Randomization(
        course=replace(LAB_COURSE_BLOCK, shuffle=False),
    ))
    (note,) = evolve_module._tied_ramp_notes(LAB, fixed)
    assert "in the nominal section order" in note
    assert "section order)" in note and "every drawn" not in note
    assert evolve_module._tied_ramp_notes(LAB, EvolutionConfig()) == []
    assert evolve_module._tied_ramp_notes(COURSE, shuffled) == []  # an absolute foot
    # The slope count: the front reach measured in the spawn pose, a foot
    # nearer than it. The three default draws are the three rotations of one
    # permutation, so the turf is first in exactly one of them (foot 0 m);
    # the nominal foot is 1 m away.
    reach = HexapodSim(SHORT).front_reach()
    assert 0.3 < reach < 0.6
    fast_l = HexapodConfig(upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45,
                           spine_spacer_bricks=2)  # the 0.8 m race body (runs/fast-l-robust)
    assert reach < HexapodSim(fast_l).front_reach() < 0.8
    scenarios = validation_scenarios(shuffled)
    feet = [course_layout(TERRAINS["lab"], scenario).ramp[2] for scenario in scenarios]
    assert len(feet) == 4 and feet[0] == 1.0 and sorted(feet[1:]) == [0.0, 1.0, 2.0]
    (note,) = evolve_module._slope_start_notes(LAB, shuffled)
    assert note.startswith("Note: 1 of 4 validation scenarios of 'lab' start on the slope")
    assert f"{reach:.2f} m" in note
    (note,) = evolve_module._slope_start_notes(LAB, fixed)
    assert note.startswith("Note: 0 of 4 validation scenarios of 'lab' start on the slope")
    # Without a randomisation the nominal course is every rollout: noted only
    # when it starts on the slope.
    assert evolve_module._slope_start_notes(LAB, EvolutionConfig()) == []
    turf_first = _spec(LAB, "--course-order", "turf", "cardboard", "bumpmat")
    (note,) = evolve_module._slope_start_notes(turf_first, EvolutionConfig())
    assert note.startswith("Note: every rollout of 'lab' starts on the slope")
    # An absolute foot is at least 1 m ahead: never under the robot, no note.
    generic = EvolutionConfig(randomization=Randomization(course=CourseRandomization()))
    assert evolve_module._slope_start_notes(COURSE, generic) == []
    assert evolve_module._slope_start_notes(FLAT, shuffled) == []


# --- T56 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        # the terrain flags need a course ...
        ["--ramp-in", "turf", "10", "0.5", "0"],
        ["--ramp-top", "0.5"],
        ["--course-order", "cardboard", "turf", "bumpmat"],
        ["--section-height", "turf", "0.005"],
        ["--bumps", "sparse"],
        ["--terrains", "flat", "--course-friction-of", "turf", "0.3", "0.5"],
        ["--terrains", "flat", "--bump-shift"],
        # --course-order with a missing, duplicate or unknown name
        ["--terrains", "lab", "--course-order", "cardboard", "turf"],
        ["--terrains", "lab", "--course-order", "cardboard", "turf", "turf"],
        ["--terrains", "lab", "--course-order", "cardboard", "turf", "grass"],
        ["--terrains", "course", "--course-order", "cardboard", "turf", "bumpmat"],
        # the bump flags set the section named bumpmat: course has none
        ["--terrains", "course", "--bumps", "sparse"],
        ["--terrains", "course", "--bumps", "off"],
        ["--terrains", "course", "--bump-strips", "along"],
        ["--terrains", "course", "--bump-patches", "2"],
        ["--terrains", "course", "--bump-seed", "1"],
        # unknown pattern / strips, bad counts
        ["--terrains", "lab", "--bumps", "dense"],
        ["--terrains", "lab", "--bump-strips", "diagonal"],
        ["--terrains", "lab", "--bump-patches", "0"],
        ["--terrains", "lab", "--bump-patches", "60"],
        ["--terrains", "lab", "--bump-seed", "-1"],
        # bump_shift / bump_softness on a course without bumps
        ["--terrains", "course", "--bump-shift"],
        ["--terrains", "course", "--bump-softness", "0", "1.5"],
        ["--terrains", "lab", "--bumps", "off", "--bump-shift"],
        ["--terrains", "lab", "--bump-softness", "1.5", "0"],
        ["--terrains", "lab", "--bump-softness", "0", str(MAX_BUMP_SOFTNESS_MM + 1)],
        ["--terrains", "lab", "--bump-softness", "0"],
        # a ramp_top band without a nominal plateau; bad plateaus and bands
        ["--terrains", "lab", "--ramp-top-band", "0", "1"],
        ["--terrains", "lab", "--ramp-top", str(MAX_RAMP_TOP_M + 1)],
        ["--terrains", "lab", "--ramp-top", "-0.1"],
        ["--terrains", "lab", "--ramp-top", "0.5", "--ramp-top-band", "0", "2.5"],
        ["--terrains", "lab", "--ramp-offset", "0", "1.5"],
        ["--terrains", "lab", "--ramp-offset", "0.5", "0.2"],
        ["--terrains", "course", "--ramp-offset", "0", "0.5"],  # no tied ramp
        # the tie itself
        ["--terrains", "lab", "--ramp-in", "grass", "10", "0.5", "0"],
        ["--terrains", "lab", "--ramp-in", "turf", "10", "0.5", "1.5"],
        ["--terrains", "lab", "--ramp-in", "turf", "10", "x", "0"],
        ["--terrains", "lab", "--ramp", "10", "0.4", "1.5", "--ramp-in", "turf", "10", "0.5", "0"],
        ["--terrains", "lab", "--section-height", "grass", "0.005"],
        ["--terrains", "lab", "--section-height", "turf", "0.02"],
        ["--terrains", "lab", "--course-step", "0.003"],  # no carpet on the lab course
        # per-surface bands
        ["--terrains", "lab", "--course-friction-of", "grass", "0.3", "0.5"],
        ["--terrains", "lab", "--course-friction-of", "turf", "0.3", "0.5",
         "--course-friction-of", "turf", "0.3", "0.6"],
        ["--terrains", "lab", "--course-friction-of", "turf", "0.5", "0.3"],
        ["--terrains", "lab", "--course-friction", "off", "--course-friction-of", "turf", "0.3", "0.5"],
        ["--terrains", "lab", "--course-torsional-of", "turf", "0.1", "0.01"],
        ["--terrains", "lab", "--no-randomize-course", "--bump-shift"],
        ["--terrains", "lab", "--no-randomize-course", "--course-friction-of", "turf", "0.3", "0.5"],
    ],
)
def test_cli_validates_the_surface_flags_before_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str],
) -> None:
    args = ["--out", str(tmp_path), "--name", "bad", "--generations", "1", "--popsize", "4",
            "--workers", "1", *extra]
    assert evolve_module.main(args) == 2
    assert capsys.readouterr().err.startswith("error:")
    assert not (tmp_path / "bad").exists()
    assert list(tmp_path.iterdir()) == []


def test_cli_refuses_a_tied_ramp_band_past_the_course_end(
    course_run: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """The band-maxima check of a tied ramp needs a long course, which only a
    parent's config.json can supply: a fabricated parent (the course run's
    champion, a 4 x 10 m tied course) exits 2 with error: before anything is
    written, and runs with bands that fit."""
    run, _ = course_run
    parent = tmp_path / "long"
    parent.mkdir()
    saved = json.loads((run / "config.json").read_text())
    long = Terrain.as_course(
        "long", (TERRAINS["cardboard"], TERRAINS["turf"], TERRAINS["bumpmat"], TERRAINS["flat"]),
        section_length=10.0, ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", ramp_top=2.0,
    )
    saved["spec"]["terrains"] = [long.to_dict()]
    saved["evolution"]["randomization"]["course"] = CourseRandomization(
        sections=4, ramp_run=(0.3, 5.0), ramp_top=(0.0, 2.0),
    ).to_dict()
    (parent / "config.json").write_text(json.dumps(saved))
    (parent / "best.json").write_text((run / "best.json").read_text())
    common = ["--branch-from", str(parent), "--out", str(tmp_path), "--name", "far",
              "--generations", "1", "--popsize", "2", "--workers", "1", "--randomize-samples", "1",
              "--validation-samples", "1"]
    assert evolve_module.main([*common, "--ramp-offset", "0", "10"]) == 2  # 30 + 10 + 10 + 2 > 49.25
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert f"{COURSE_END_M:g}" in err
    assert not (tmp_path / "far").exists()
    assert evolve_module.main([*common, "--ramp-offset", "0", "7.25"]) == 0  # exactly 49.25 m
    branch = json.loads((tmp_path / "far" / "config.json").read_text())
    assert branch["evolution"]["randomization"]["course"]["ramp_offset"] == [0.0, 7.25]
    assert branch["spec"]["terrains"] == [long.to_dict()]
    capsys.readouterr()


# --- T57 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def lab_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A lab-course run made through the CLI with the per-surface bands, the
    mat switches and a ramp_offset band (the recipe of surface_design.md 5.4
    plus --ramp-offset), no --name. Returns the run and its stdout."""
    out = tmp_path_factory.mktemp("lab-cli")
    args = ["--out", str(out), "--terrains", "lab",
            "--course-friction-of", "cardboard", "0.25", "0.5",
            "--course-friction-of", "turf", "0.25", "0.6",
            "--course-friction-of", "bumpmat", "0.45", "1.0",
            "--course-torsional", "0.005", "0.03", "--ramp-probability", "1",
            "--ramp-angle", "8", "12", "--ramp-run", "0.45", "0.55",
            "--bump-shift", "--bump-softness", "0", "1.5", "--ramp-offset", "0", "0.5",
            "--validation-samples", "2", "--randomize-samples", "1", "--generations", "1",
            "--popsize", "2", "--workers", "1"]
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert evolve_module.main(args) == 0
    runs = [path for path in out.iterdir() if (path / "config.json").exists()]
    assert len(runs) == 1
    return runs[0], stdout.getvalue()


def test_cli_records_the_lab_course_and_the_surface_block(lab_run: tuple[Path, str]) -> None:
    run, stdout = lab_run
    assert "lab" in run.name
    saved = json.loads((run / "config.json").read_text())
    (course,) = saved["spec"]["terrains"]
    assert course == TERRAINS["lab"].to_dict()
    assert (course["ramp_in"], course["ramp_angle_deg"], course["ramp_run"], course["ramp_at"]) == (
        "turf", 10.0, 0.5, 1.0,
    )
    assert "ramp_offset" not in course and "ramp_top" not in course and "ramp_surface" not in course
    cardboard, turf, mat = course["sections"]
    # The mat section carries its four bump keys even at their defaults; the
    # flat sections none of them.
    assert {k: mat[k] for k in ("bumps", "bump_strips", "bump_patches", "bump_seed")} == {
        "bumps": "sparse", "bump_strips": "across", "bump_patches": 2, "bump_seed": 2027,
    }
    assert (cardboard["height"], turf["height"], mat["height"]) == (0.004, 0.008, 0.003)
    assert not any(key.startswith("bump") for key in (*cardboard, *turf))
    assert EvalSpec.from_dict(saved["spec"]).terrains == (TERRAINS["lab"],)
    # The block: the per-surface friction band, the new keys only when non-default.
    block = saved["evolution"]["randomization"]["course"]
    assert block == {
        "sections": 3, "shuffle": True,
        "friction": [[0.25, 0.5], [0.25, 0.6], [0.45, 1.0]], "torsional": [0.005, 0.03],
        "ramp_probability": 1.0, "ramp_angle": [8.0, 12.0], "ramp_run": [0.45, 0.55],
        "ramp_at": [1.0, 2.0], "ramp_offset": [0.0, 0.5], "bump_shift": True,
        "bump_softness": [0.0, 1.5],
    }
    assert "ramp_top" not in block
    config = EvolutionConfig.from_dict(saved["evolution"])
    assert config.randomization == Randomization(
        samples=1, validation_samples=2,
        course=replace(LAB_COURSE_BLOCK, ramp_offset=(0.0, 0.5)),
    )
    # best.json: the validation scenarios carry the surface draws, read back
    # as tuples / floats; the ramp_at draw is stored but the foot follows the turf.
    record = json.loads((run / "best.json").read_text())
    scenarios = record["validation_scenarios"]
    assert len(scenarios) == 3
    assert scenarios[0] == json.loads(json.dumps(NOMINAL.to_dict()))
    for data in scenarios[1:]:
        assert isinstance(data["bump_shift"], list) and len(data["bump_shift"]) == 3
        scenario = Scenario.from_dict(data)
        assert isinstance(scenario.bump_shift, tuple)
        u, v, flip = scenario.bump_shift
        assert 0.0 <= u < 1.0 and 0.0 <= v < 1.0 and flip in (0, 1)
        assert type(scenario.bump_softness) is float and 0.0 <= scenario.bump_softness <= 1.5
        assert type(scenario.ramp_offset) is float and 0.0 <= scenario.ramp_offset <= 0.5
        assert scenario.ramp_top is None
        assert 8.0 <= scenario.ramp_angle_deg <= 12.0 and 1.0 <= scenario.ramp_at <= 2.0
        layout = course_layout(TERRAINS["lab"], scenario)
        assert layout.ramp[2] == layout.slot_of(1) * 1.0 + scenario.ramp_offset
        for i, (low, high) in enumerate(LAB_COURSE_BLOCK.friction):
            assert low <= scenario.course_friction[i] <= high
    assert [Scenario.from_dict(s) for s in scenarios] == list(validation_scenarios(config))
    assert list(record["terrains"]) == ["lab#0", "lab#1", "lab#2"]
    assert all("lane" in r for r in record["terrains"].values())
    # The rollouts line, and the note that the ramp_at band is drawn and ignored.
    assert "1 rollout(s) of 15 s per genome" in stdout
    assert "3 per champion check" in stdout
    assert "ramp_at" in stdout and "ignored" in stdout and "turf" in stdout
    assert "under every drawn section order" in stdout
    # ... and how many validation scenarios start on the slope (the turf in
    # slot 0 with a foot offset nearer than the robot's front).
    reach = HexapodSim(SHORT).front_reach()
    on_slope = sum(
        course_layout(TERRAINS["lab"], scenario).ramp[2] < reach
        for scenario in validation_scenarios(config)
    )
    assert f"Note: {on_slope} of 3 validation scenarios of 'lab' start on the slope" in stdout


def test_branch_follows_an_inherited_per_surface_band_by_name(
    lab_run: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """A branch of a lab run given --course-order keeps every inherited
    per-surface band on its surface (the pairs are indexed by the parent's
    section order), records the moved pairs in the lineage changes, and a
    course whose sections the pairs cannot follow is refused before anything
    is written (surface_design.md 2.3, 5.2)."""
    run, _ = lab_run
    parent = json.loads((run / "config.json").read_text())
    parent_block = parent["evolution"]["randomization"]["course"]
    assert parent_block["friction"] == [[0.25, 0.5], [0.25, 0.6], [0.45, 1.0]]
    common = ["--branch-from", str(run), "--out", str(tmp_path), "--generations", "1",
              "--popsize", "2", "--workers", "1", "--validation-samples", "1"]
    assert evolve_module.main([*common, "--name", "mat-first", "--course-order", "bumpmat",
                               "cardboard", "turf"]) == 0
    out = capsys.readouterr().out
    assert "in the nominal section order" in out
    saved = json.loads((tmp_path / "mat-first" / "config.json").read_text())
    (course,) = saved["spec"]["terrains"]
    assert [section["name"] for section in course["sections"]] == ["bumpmat", "cardboard", "turf"]
    block = saved["evolution"]["randomization"]["course"]
    moved = [[0.45, 1.0], [0.25, 0.5], [0.25, 0.6]]
    assert block == {**parent_block, "shuffle": False, "friction": moved}
    changes = saved["branched_from"]["changes"]
    assert changes["evolution.randomization.course.friction"] == [parent_block["friction"], moved]
    assert changes["evolution.randomization.course.shuffle"] == [True, False]
    terrain = EvalSpec.from_dict(saved["spec"]).terrains[0]
    record = json.loads((tmp_path / "mat-first" / "best.json").read_text())
    scenarios = [Scenario.from_dict(s) for s in record["validation_scenarios"]]
    assert len(scenarios) == 2 and scenarios[0] == NOMINAL
    for scenario in scenarios[1:]:
        assert scenario.course_order == ()  # the shuffle is off
        assert 0.45 <= scenario.course_friction[0] <= 1.0  # the mat's band on the mat ...
        assert 0.25 <= scenario.course_friction[1] <= 0.5
        assert 0.25 <= scenario.course_friction[2] <= 0.6
        assert course_layout(terrain, scenario).ramp[2] == 2.0 + scenario.ramp_offset  # turf last
    # The generic course has none of the surfaces the pairs name: refused.
    assert evolve_module.main([*common, "--name", "generic", "--terrains", "course"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error:") and "--course-friction-of" in err and "cardboard" in err
    assert not (tmp_path / "generic").exists()


# --- replay / report / heldout on the real course, task S5 (T59, T60) ---------


def test_heldout_lab_block_is_fixed_and_separate() -> None:  # noqa: PLR0915 - T59
    heldout = _heldout()
    lab = TERRAINS["lab"]
    courses = heldout.lab_scenarios()
    assert len(courses) == 12
    assert courses == heldout.lab_scenarios()
    assert len(set(courses)) == 12
    # The lab block drawn 12 at a time from its own generator (seed 2028).
    drawn = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=LAB_COURSE_BLOCK,
    ).draw(np.random.default_rng(2028), 12)
    assert courses == [replace(course, bump_seed=None) for course in drawn]
    assert courses[0] != random_course(2028, LAB_COURSE_BLOCK)
    nominal_old = {
        "friction_scale": 1.0, "servo_scale": 1.0, "extra_delay": 0.0, "extra_payload": 0.0,
        "phase": 0.0, "bump_seed": None,
    }
    for course in courses:
        assert _old(course) == nominal_old
        assert sorted(course.course_order) == [0, 1, 2]
        assert 8.0 <= course.ramp_angle_deg <= 12.0
        assert 0.45 <= course.ramp_run <= 0.55
        assert 1.0 <= course.ramp_at <= 2.0  # drawn as the block says ...
        for value, (low, high) in zip(course.course_friction, LAB_COURSE_BLOCK.friction):
            assert low <= value <= high
        assert all(0.005 <= t <= 0.03 for t in course.course_torsional)
        assert len(course.bump_shift) == 3
        assert 0.0 <= course.bump_softness <= 1.5
        assert (course.ramp_offset, course.ramp_top) == (None, None)
        layout = course_layout(lab, course)
        assert layout.ramp[2] == layout.slot_of(1) * lab.section_length  # ... and ignored
        assert heldout.ramp_within_race(course, lab)
    assert _ramps(courses) == 12
    # Rotated permutations: the turf (and its ramp) in every slot 4 times.
    assert sorted(course_layout(lab, c).ramp[2] for c in courses) == [0.0] * 4 + [1.0] * 4 + [2.0] * 4

    # ramp_within_race resolves a tied ramp through course_layout; without a
    # terrain it keeps today's reading of the scenario's own ramp_at.
    absolute = Scenario(ramp_angle_deg=10.0, ramp_run=0.5, ramp_at=4.0)
    assert not heldout.ramp_within_race(absolute)
    assert heldout.ramp_within_race(absolute, lab)  # the foot is the turf's slot
    assert not heldout.ramp_within_race(absolute, TERRAINS["course"])
    assert heldout.ramp_within_race(Scenario(), lab)  # the nominal 10 deg ramp at 1 m
    assert not heldout.ramp_within_race(Scenario(), TERRAINS["course"])
    assert not heldout.ramp_within_race(Scenario())
    for course in heldout.course_scenarios():
        assert heldout.ramp_within_race(course, TERRAINS["course"]) == heldout.ramp_within_race(course)

    # The old blocks are untouched: course_scenarios() (seed 2027, the default
    # block), the seed-2026 rows, their counts and RUNS / COURSE_RUNS.
    generic = Randomization(
        friction=0, servo_strength=0, delay=0, payload=0, start_phase=False, bump_seeds=1,
        course=CourseRandomization(),
    ).draw(np.random.default_rng(2027), 12)
    assert heldout.course_scenarios() == [replace(course, bump_seed=None) for course in generic]
    assert _ramps(heldout.course_scenarios()) == 6
    assert len(heldout.held_out_scenarios()) == 12
    assert heldout.held_out_scenarios()[0].bump_seed == 26
    assert heldout.COURSE_RUNS == ("fast-l-robust", "race24-cpg", "race24-legs-forever")
    assert "course-fl" not in heldout.RUNS and "course-legs" not in heldout.RUNS
    # LAB_RUNS is a separate dict: the three COURSE_RUNS plus the two generic
    # hardening runs, so the seed-2026 block does not grow.
    assert heldout.LAB_RUNS == {
        "fast-l-robust": ("runs/fast-l-robust", {}),
        "race24-cpg": ("runs/race24-cpg", {}),
        "race24-legs-forever": ("runs/race24-legs-forever", {}),
        "course-fl": ("runs/course-fl", {}),
        "course-legs": ("runs/course-legs", {}),
        # S14: the four runs on lab itself (main skips the ones that are absent).
        "lab-legs": ("runs/lab-legs", {}),
        "lab-fl": ("runs/lab-fl", {}),
        "lab-cpg": ("runs/lab-cpg", {}),
        "lab-contact": ("runs/lab-contact", {}),
    }
    assert (heldout.LAB_TERRAIN, heldout.LAB_SELECTOR) == ("lab", "lab")
    assert heldout.LAB_TERRAIN in TERRAINS and TERRAINS[heldout.LAB_TERRAIN].is_course

    # jobs_for: the old and course blocks keep T40's counts and shape (no run
    # is read); the lab block is its own selection, after them.
    assert len(heldout.jobs_for({"fast-l-robust"}, course_only=False)) == 3 * 13 + 13
    assert len(heldout.jobs_for({"fast-l-robust"}, course_only=True)) == 13
    assert len(heldout.jobs_for(set(), course_only=False)) == len(heldout.RUNS) * 3 * 13 + 3 * 13
    assert heldout.jobs_for({"course-fl"}, course_only=False) == []
    assert heldout.jobs_for({"course-fl"}, course_only=True) == []
    lab_jobs = heldout.jobs_for({"course-fl"}, lab_only=True)
    assert len(lab_jobs) == 13
    assert all(job[:4] == ("course-fl", "runs/course-fl", {}, "lab") for job in lab_jobs)
    assert [job[4] for job in lab_jobs] == [Scenario(), *courses]
    assert [job[0] for job in heldout.jobs_for(set(), lab_only=True)] == [
        label for label in heldout.LAB_RUNS for _ in range(13)
    ]
    assert heldout.jobs_for({"marathon"}, lab_only=True) == []
    both = heldout.jobs_for({"fast-l-robust"}, course_only=True, lab_only=True)
    assert both == (heldout.jobs_for({"fast-l-robust"}, course_only=True)
                    + heldout.jobs_for({"fast-l-robust"}, lab_only=True))
    assert len(heldout.jobs_for(set(), course_only=False, lab_only=False)) == len(
        heldout.jobs_for(set()),
    )


def test_heldout_lab_selector(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # ``lab`` on the command line selects the lab block alone, for LAB_RUNS;
    # without it a LAB_RUNS-only champion is unknown (the old blocks keep RUNS).
    heldout = _heldout()
    submitted: list[list[tuple]] = []

    class _Pool:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "_Pool":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def map(self, fn: object, jobs: list, chunksize: int = 1) -> list:  # noqa: ARG002
            jobs = list(jobs)
            submitted.append(jobs)
            return [(job[0], job[3], 0.0, 0.03, 0.1, 10.0, False, 0.02, 1.3) for job in jobs]

    monkeypatch.setattr(heldout, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(sys, "argv", ["heldout.py", "course-legs"])
    assert heldout.main() == 2
    assert "unknown champions ['course-legs']" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["heldout.py", "lab", "marathon"])
    assert heldout.main() == 2
    assert "LAB_RUNS" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["heldout.py", "lab", "course-legs"])
    assert heldout.main() == 0
    out = capsys.readouterr().out
    assert submitted[-1] == heldout.jobs_for({"course-legs"}, lab_only=True)
    assert "13 rollouts" in out and "lab" in out and "2028" in out
    assert "course-legs" in out and "lane m" in out
    monkeypatch.setattr(sys, "argv", ["heldout.py", "course", "lab", "fast-l-robust"])
    assert heldout.main() == 0
    assert submitted[-1] == heldout.jobs_for({"fast-l-robust"}, course_only=True, lab_only=True)
    out = capsys.readouterr().out
    assert "seed 2027" in out and "2028" in out
    monkeypatch.setattr(sys, "argv", ["heldout.py", "fast-l-robust"])
    assert heldout.main() == 0
    assert submitted[-1] == heldout.jobs_for({"fast-l-robust"}, course_only=False)
    capsys.readouterr()


def test_replay_and_report_on_the_lab_course(  # noqa: PLR0915 - T60, one CLI walk-through
    replay_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay, report  # noqa: PLC0415

    run = str(replay_run)
    lab = TERRAINS["lab"]
    capsys.readouterr()

    # random_course(seed, block): the lab block gives the certain ramp
    # (8-12 deg), a mat shift and a softness; random_course(3) is today's
    # draw, float for float.
    scenario = random_course(3, LAB_COURSE_BLOCK)
    assert scenario == random_course(3, block=LAB_COURSE_BLOCK)
    assert 8.0 <= scenario.ramp_angle_deg <= 12.0
    assert 0.45 <= scenario.ramp_run <= 0.55
    assert len(scenario.bump_shift) == 3
    assert 0.0 <= scenario.bump_softness <= 1.5
    assert _old(scenario) == _old(Scenario())
    generic = Scenario(
        course_order=(1, 0, 2),
        course_friction=(0.7144115490168104, 0.45070644293279083, 0.43702475616134673),
        course_torsional=(0.021195000343817823, 0.046748880589262035, 0.012187781425542474),
        ramp_angle_deg=0.0, ramp_run=0.30446144240155176, ramp_at=1.2173486759707282,
    )
    assert random_course(3) == generic
    assert random_course(3, CourseRandomization()) == generic
    assert random_course(3, COURSE_BLOCKS.get("course", CourseRandomization())) == generic
    assert scenario != generic

    # scenario_label resolves a tied ramp through course_layout: the section
    # and the effective foot, never Scenario.ramp_at; the mat fields are named.
    layout = course_layout(lab, scenario)
    label = replay.scenario_label(scenario, lab)
    assert f"ramp {scenario.ramp_angle_deg:.1f} deg, run {scenario.ramp_run:.2f} m" in label
    assert f"in turf, foot at {layout.ramp[2]:.2f} m" in label
    if abs(layout.ramp[2] - scenario.ramp_at) > 0.01:
        assert f"foot at {scenario.ramp_at:.2f} m" not in label
    assert "mat shift" in label and "mat softness" in label
    assert "sections " in label and all(name in label for name in ("cardboard", "turf", "bumpmat"))
    ramped = next(random_course(seed) for seed in range(100) if random_course(seed).ramp_angle_deg)
    generic_label = replay.scenario_label(ramped, TERRAINS["course"])
    assert f", run {ramped.ramp_run:.2f} m, foot at {ramped.ramp_at:.2f} m" in generic_label
    assert "mat" not in generic_label
    assert "no ramp" in replay.scenario_label(generic, TERRAINS["course"])
    assert "in turf" in replay.course_label(lab) and "sparse bumps" in replay.course_label(lab)
    assert "foot at 1 m" in replay.course_label(lab)
    assert "in turf" not in replay.course_label(TERRAINS["course"])

    # replay --terrains lab --random-course 3: a lab row with the lane; the
    # conditions line names the ramp in the turf (the lab block's draw).
    assert replay.main([run, "--terrains", "lab", "--random-course", "3"]) == 0
    out = capsys.readouterr().out
    assert "random course 3" in out and "in turf, foot at" in out
    header = next(line for line in out.splitlines() if line.split()[:1] == ["terrain"])
    assert header.split()[-2:] == ["lane", "m"]
    row = _row(out, "lab")
    assert 0.5 < _lane(row) < 2.5
    results = report.champion_results(replay_run, ["lab"], 15.0, None, scenario=scenario)
    assert float(row[1]) == pytest.approx(results["lab"].fitness, abs=5e-4)
    assert float(row[2]) == pytest.approx(results["lab"].forward, abs=5e-4)
    assert results["lab"].lane == pytest.approx(_lane(row), abs=5e-3)
    assert results["lab"].fitness != report.champion_results(
        replay_run, ["lab"], 15.0, None, scenario=generic,
    )["lab"].fitness
    # Two courses in one call: each on its own block's draw of the seed.
    assert replay.main([run, "--terrains", "course", "lab", "--random-course", "3"]) == 0
    both = capsys.readouterr().out
    assert _row(both, "lab") == row
    assert "random course 3 on course" in both and "random course 3 on lab" in both
    assert replay.main([run, "--terrains", "course", "--random-course", "3"]) == 0
    assert _row(both, "course") == _row(capsys.readouterr().out, "course")

    # The default table is DEFAULT_TABLE_TERRAINS in that order: the five of
    # before plus the real course; the plain surfaces are opted in by name.
    assert DEFAULT_TABLE_TERRAINS == ("carpet", "course", "flat", "linoleum", "rugged_carpet", "lab")
    assert replay.main([run]) == 0
    table = capsys.readouterr().out.splitlines()
    header_at = next(i for i, line in enumerate(table) if line.split()[:1] == ["terrain"])
    assert [line.split()[0] for line in table[header_at + 1:]] == list(DEFAULT_TABLE_TERRAINS)
    assert replay.main([run, "--terrains", "turf"]) == 0
    assert _row(capsys.readouterr().out, "turf")[0] == "turf"

    # --ramp-in SECTION DEG RUN OFFSET: the nominal ramp tied to a section of
    # the course terrain (a 30 s race rollout, so this gait reaches it).
    assert replay.main([run, "--terrains", "lab", "--race"]) == 0
    nominal = capsys.readouterr().out
    assert replay.main([run, "--terrains", "lab", "--race", "--ramp-in", "turf", "12", "0.5", "0.3"]) == 0
    tied = capsys.readouterr().out
    assert "ramp 12 deg, run 0.5 m, in turf at +0.3 m" in tied
    assert _row(tied, "lab")[1:3] != _row(nominal, "lab")[1:3]
    assert replay.main([run, "--terrains", "course", "--ramp-in", "carpet", "10", "0.4", "0.2"]) == 0
    assert "in carpet at +0.2 m" in capsys.readouterr().out
    # --ramp on the lab course places an absolute foot and clears the tie.
    assert replay.main([run, "--terrains", "lab", "--ramp", "10", "0.5", "1.5"]) == 0
    absolute = capsys.readouterr().out
    assert "foot at 1.5 m" in absolute and "in turf" not in absolute
    # Refused before anything is printed: a section the course does not have,
    # no course, a slope out of range, a word for a number, both ramp flags.
    for args in (["--terrains", "course", "--ramp-in", "turf", "10", "0.4", "0.2"],
                 ["--terrains", "flat", "--ramp-in", "turf", "10", "0.5", "0"],
                 ["--terrains", "lab", "--ramp-in", "turf", "40", "0.5", "0"],
                 ["--terrains", "lab", "--ramp-in", "turf", "ten", "0.5", "0"],
                 ["--terrains", "lab", "--ramp-in", "turf", "10", "0.5", "2"]):
        assert replay.main([run, *args]) == 2, args
        captured = capsys.readouterr()
        assert captured.err.startswith("error:"), args
        assert captured.out == "", args
    assert replay.main([run, "--terrains", "course", "--ramp-in", "turf", "10", "0.4", "0.2"]) == 2
    assert "turf" in capsys.readouterr().err
    assert replay.main([run, "--terrains", "flat", "--ramp-in", "turf", "10", "0.5", "0"]) == 2
    assert "course" in capsys.readouterr().err
    assert replay.main([run, "--terrains", "lab", "--ramp-in", "turf", "ten", "0.5", "0"]) == 2
    assert "number" in capsys.readouterr().err
    with pytest.raises(SystemExit) as info:
        replay.main([run, "--terrains", "lab", "--ramp", "10", "0.4", "1.2",
                     "--ramp-in", "turf", "10", "0.5", "0"])
    assert info.value.code == 2
    capsys.readouterr()

    # report --race --terrains flat course lab: one column per floor; with
    # --random-course each course on its own block (named per course).
    assert report.main([run, "--race", "--terrains", "flat", "course", "lab"]) == 0
    table = capsys.readouterr().out
    assert "time to cover 3 m" in table
    columns = next(line for line in table.splitlines() if line.startswith("run")).split()
    assert columns == ["run", "flat", "course", "lab", "setup"]
    assert report.main([run, "--terrains", "lab", "--random-course", "3"]) == 0
    table = capsys.readouterr().out
    assert "random course 3" in table and "in turf, foot at" in table
    assert report.main([run, "--terrains", "course", "lab", "--random-course", "3"]) == 0
    table = capsys.readouterr().out
    assert "random course 3 on course" in table and "random course 3 on lab" in table
    assert report.main([run, "--terrains", "lab", "--ramp-in", "turf", "12", "0.5", "0.3"]) == 0
    assert "ramp: 12 deg, run 0.5 m, in turf at +0.3 m" in capsys.readouterr().out
    assert report.main([run, "--terrains", "course", "--ramp-in", "turf", "12", "0.5", "0.3"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and captured.out == ""
    assert report.main([run, "--terrains", "flat", "--ramp-in", "turf", "12", "0.5", "0.3"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and captured.out == ""
    # champion_results keeps its positional part and takes the tied ramp as a
    # keyword; it gives the replay row.
    tied_results = report.champion_results(
        replay_run, ["lab"], 30.0, None, ramp_in=("turf", 12.0, 0.5, 0.3),
    )
    assert float(_row(tied, "lab")[1]) == pytest.approx(tied_results["lab"].fitness, abs=5e-4)
    with pytest.raises(ValueError, match="--ramp"):
        report.champion_results(replay_run, ["lab"], 15.0, ramp=(10.0, 0.4, 1.2),
                                ramp_in=("turf", 12.0, 0.5, 0.3))
    with pytest.raises(ValueError, match="course"):
        report.champion_results(replay_run, ["flat"], 15.0, ramp_in=("turf", 12.0, 0.5, 0.3))
    with pytest.raises(ValueError, match="turf"):
        report.champion_results(replay_run, ["course"], 15.0, ramp_in=("turf", 12.0, 0.5, 0.3))


# --- foot switches, task S9 (surface_design.md 6; T62, evolve half) -----------

# The six Scenario fields of task S9, in field order, and their defaults.
SWITCH_SCENARIO_FIELDS = ("switch_delay_steps", "switch_threshold", "switch_gap", "switch_flip",
                          "switch_debounce", "switch_seed")
SWITCH_SCENARIO_DEFAULTS = (0, 0.0, 0.0, 0.0, 1, None)
# The nine keys Randomization.to_dict wrote before S9, in order.
OLD_RANDOMIZATION_KEYS = ("samples", "friction", "servo_strength", "delay", "payload",
                          "start_phase", "bump_seeds", "course", "validation_samples")
CONTACT = EvalSpec(morphology=SHORT, terrains=(TERRAINS["flat"],), controller="neural-legs-contact",
                   symmetry="none")
CONTACT_LAB = EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"],),
                       controller="neural-legs-contact", symmetry="none")
# The design's bands (surface_design.md 6): delay 0-2 steps, threshold
# U[0.5, 3] N, gap U[0, 5] mm, flip 0-2 %, debounce 1-2.
DESIGN_SWITCH_BLOCK = {"delay": (0, 2), "threshold": (0.5, 3.0), "gap": (0.0, 0.005),
                       "flip": (0.0, 0.02), "debounce": (1, 2)}


def _switch_fields(scenario: Scenario) -> tuple:
    return tuple(getattr(scenario, name) for name in SWITCH_SCENARIO_FIELDS)


def _replay_switch_tail(
    randomization: Randomization, rng: np.random.Generator, scenarios: tuple[Scenario, ...],
) -> tuple[Scenario, ...]:
    """The design's switch draws (surface_design.md 6), written out
    independently of ``Randomization.draw``: after the course tail, per
    scenario in field order, each band only when set; the seed is drawn
    with the flip."""
    block = randomization.switches
    if block is None:
        return scenarios
    drawn = []
    for scenario in scenarios:
        fields: dict = {}
        if block.delay is not None:
            fields["switch_delay_steps"] = int(rng.integers(block.delay[0], block.delay[1] + 1))
        if block.threshold is not None:
            fields["switch_threshold"] = float(rng.uniform(*block.threshold))
        if block.gap is not None:
            fields["switch_gap"] = float(rng.uniform(*block.gap))
        if block.flip is not None:
            fields["switch_flip"] = float(rng.uniform(*block.flip))
            fields["switch_seed"] = int(rng.integers(2**32))
        if block.debounce is not None:
            fields["switch_debounce"] = int(rng.integers(block.debounce[0], block.debounce[1] + 1))
        drawn.append(replace(scenario, **fields))
    return tuple(drawn)


def test_switch_randomization_validates_and_round_trips() -> None:  # noqa: PLR0915
    from hexapod import replay  # noqa: PLC0415

    block = SwitchRandomization()
    assert block == SwitchRandomization(**DESIGN_SWITCH_BLOCK)
    assert all(type(v) is int for v in (*block.delay, *block.debounce))
    assert all(type(v) is float for v in (*block.threshold, *block.gap, *block.flip))
    listed = SwitchRandomization(delay=[0, 1], threshold=[1, 2], gap=[0, 0.002], flip=[0, 0.01],
                                 debounce=[1, 3])
    assert listed == SwitchRandomization(delay=(0, 1), threshold=(1.0, 2.0), gap=(0.0, 0.002),
                                         flip=(0.0, 0.01), debounce=(1, 3))
    assert isinstance(listed.delay, tuple) and type(listed.delay[1]) is int
    assert type(listed.threshold[0]) is float
    assert hash(listed) == hash(SwitchRandomization(delay=(0, 1), threshold=(1.0, 2.0),
                                                    gap=(0.0, 0.002), flip=(0.0, 0.01),
                                                    debounce=(1, 3)))
    assert block.to_dict() == {"delay": [0, 2], "threshold": [0.5, 3.0], "gap": [0.0, 0.005],
                               "flip": [0.0, 0.02], "debounce": [1, 2]}
    assert block.to_dict() == json.loads(json.dumps(block.to_dict()))
    assert SwitchRandomization.from_dict(json.loads(json.dumps(block.to_dict()))) == block
    assert SwitchRandomization.from_dict(json.loads(json.dumps(listed.to_dict()))) == listed
    off = SwitchRandomization(delay=None, threshold=None, gap=None, flip=None, debounce=None)
    assert off.to_dict() == {"delay": None, "threshold": None, "gap": None, "flip": None,
                             "debounce": None}
    assert SwitchRandomization.from_dict(json.loads(json.dumps(off.to_dict()))) == off
    with pytest.raises(TypeError):
        SwitchRandomization.from_dict({**block.to_dict(), "bounce": [0, 1]})
    # The widest allowed bands (the Scenario limits), and every way to get
    # one wrong.
    SwitchRandomization(delay=(0, MAX_SWITCH_DELAY_STEPS), threshold=(0.0, MAX_SWITCH_THRESHOLD_N),
                        gap=(0.0, MAX_SWITCH_GAP_M), flip=(0.0, MAX_SWITCH_FLIP),
                        debounce=(1, MAX_SWITCH_DEBOUNCE))
    for kwargs in (
        {"delay": (2, 0)}, {"delay": (-1, 1)}, {"delay": (0, MAX_SWITCH_DELAY_STEPS + 1)},
        {"delay": (0.5, 1)}, {"delay": (True, 1)}, {"delay": 1}, {"delay": (1,)},
        {"threshold": (3.0, 0.5)}, {"threshold": (-1.0, 1.0)},
        {"threshold": (0.0, MAX_SWITCH_THRESHOLD_N + 1)}, {"threshold": (0.0, float("nan"))},
        {"gap": (0.0, MAX_SWITCH_GAP_M + 0.001)}, {"gap": (-0.001, 0.0)}, {"gap": "5 mm"},
        {"flip": (0.0, MAX_SWITCH_FLIP + 0.1)}, {"flip": (0.1, 0.0)}, {"flip": (-0.1, 0.1)},
        {"debounce": (0, 1)}, {"debounce": (1, MAX_SWITCH_DEBOUNCE + 1)}, {"debounce": (1.5, 2)},
        {"debounce": (2, 1)}, {"debounce": (False, 2)},
    ):
        with pytest.raises(ValueError, match="randomization switches"):
            SwitchRandomization(**kwargs)

    # Randomization: the block is a new key, written only when set, so every
    # old config.json and the nine-key literal of T28 stay as they are.
    assert tuple(Randomization().to_dict()) == OLD_RANDOMIZATION_KEYS
    assert "switches" not in Randomization(course=CourseRandomization()).to_dict()
    assert Randomization().switches is None
    randomization = Randomization(samples=4, validation_samples=12, switches=listed)
    data = randomization.to_dict()
    assert tuple(data) == (*OLD_RANDOMIZATION_KEYS, "switches")
    assert data["switches"] == listed.to_dict()
    through_json = json.loads(json.dumps(data))
    assert Randomization(**through_json) == randomization
    assert isinstance(Randomization(**through_json).switches, SwitchRandomization)
    assert Randomization(switches=json.loads(json.dumps(block.to_dict()))).switches == block
    config = EvolutionConfig(seed=3, randomization=randomization)
    assert EvolutionConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    both = Randomization(course=LAB_COURSE_BLOCK, switches=block)
    assert EvolutionConfig.from_dict(json.loads(json.dumps(
        EvolutionConfig(randomization=both).to_dict(),
    ))).randomization == both
    for bad in (3, "yes", True, [0, 2]):
        with pytest.raises(ValueError, match="randomization switches"):
            Randomization(switches=bad)
    # The labels of replay / report name the switch fields, nominal stays nominal.
    assert replay.scenario_label(NOMINAL) == "nominal conditions"
    label = replay.scenario_label(Scenario(
        switch_delay_steps=1, switch_threshold=1.5, switch_gap=0.003, switch_flip=0.02,
        switch_seed=7, switch_debounce=2,
    ))
    for word in ("delay 1", "1.50 N", "3.0 mm", "2.0 %", "debounce 2"):
        assert word in label, label
    assert replay.scenario_label(Scenario(switch_seed=7)) == "nominal conditions"


def test_switch_draws_follow_the_course_tail_only_when_configured() -> None:  # noqa: PLR0915
    # No block: the six switch fields keep their defaults whatever else is
    # drawn, and the stream is the one without them.
    for randomization in (Randomization(), Randomization(course=CourseRandomization()),
                          Randomization(course=LAB_COURSE_BLOCK)):
        for scenario in randomization.draw(np.random.default_rng(2), 6):
            assert _switch_fields(scenario) == SWITCH_SCENARIO_DEFAULTS
    # The design's block: every field in its band, the right types, JSON-clean.
    switched = Randomization(switches=SwitchRandomization())
    draws = switched.draw(np.random.default_rng(2), 40)
    for scenario in draws:
        assert scenario.switch_delay_steps in (0, 1, 2) and type(scenario.switch_delay_steps) is int
        assert 0.5 <= scenario.switch_threshold <= 3.0 and type(scenario.switch_threshold) is float
        assert 0.0 <= scenario.switch_gap <= 0.005 and type(scenario.switch_gap) is float
        assert 0.0 <= scenario.switch_flip <= 0.02 and type(scenario.switch_flip) is float
        assert scenario.switch_debounce in (1, 2) and type(scenario.switch_debounce) is int
        assert type(scenario.switch_seed) is int and 0 <= scenario.switch_seed < 2**32
        json.dumps(scenario.to_dict())
        back = Scenario.from_dict(json.loads(json.dumps(scenario.to_dict())))
        assert back == scenario and hash(back) == hash(scenario)
    assert {s.switch_delay_steps for s in draws} == {0, 1, 2}
    assert {s.switch_debounce for s in draws} == {1, 2}
    assert len({s.switch_seed for s in draws}) == 40
    # The tail comes last: the old six fields are the course-less draws, and
    # with a course block its fields are those of the same block without
    # the switches.
    assert [_old(s) for s in draws] == [_old(s) for s in Randomization().draw(
        np.random.default_rng(2), 40,
    )]
    both = Randomization(course=LAB_COURSE_BLOCK, switches=SwitchRandomization())
    course_only = Randomization(course=LAB_COURSE_BLOCK)
    for count in (1, 3, 12):
        with_tail = both.draw(np.random.default_rng(7), count)
        without = course_only.draw(np.random.default_rng(7), count)
        assert [_course_fields(s) for s in with_tail] == [_course_fields(s) for s in without]
        assert [_surface_fields(s) for s in with_tail] == [_surface_fields(s) for s in without]
        assert [_old(s) for s in with_tail] == [_old(s) for s in without]
        assert all(_switch_fields(s) != SWITCH_SCENARIO_DEFAULTS for s in with_tail)
        assert all(_switch_fields(s) == SWITCH_SCENARIO_DEFAULTS for s in without)
    # Each band adds exactly its own draws per scenario (delay 1, threshold
    # 1, gap 1, flip 2 with the seed, debounce 1), a block with every band
    # off adds none, and the count never depends on the outcomes.
    base = len(_calls(Randomization(), 1, 4))
    off = SwitchRandomization(delay=None, threshold=None, gap=None, flip=None, debounce=None)
    for block, extra in (
        (off, 0),
        (replace(off, delay=(0, 2)), 1),
        (replace(off, threshold=(0.5, 3.0)), 1),
        (replace(off, gap=(0.0, 0.005)), 1),
        (replace(off, flip=(0.0, 0.02)), 2),
        (replace(off, debounce=(1, 2)), 1),
        (SwitchRandomization(), 6),
    ):
        assert len(_calls(Randomization(switches=block), 1, 4)) == base + 4 * extra, block
    for scenario in Randomization(switches=off).draw(np.random.default_rng(2), 3):
        assert _switch_fields(scenario) == SWITCH_SCENARIO_DEFAULTS
    counting = _CountingRng(1)
    Randomization(switches=SwitchRandomization()).draw(counting, 1)
    assert counting.calls[6:] == [("integers", 1), ("uniform", 1), ("uniform", 1), ("uniform", 1),
                                  ("integers", 1), ("integers", 1)]
    everything = Randomization(course=CourseRandomization(ramp_probability=0.5),
                               switches=SwitchRandomization())
    outcomes = {}
    for seed in range(8):
        counting = _CountingRng(seed)
        scenario = everything.draw(counting, 1)[0]
        outcomes[seed] = (tuple(counting.calls), scenario.ramp_angle_deg != 0.0)
    assert {on for _, on in outcomes.values()} == {True, False}
    assert len({calls for calls, _ in outcomes.values()}) == 1
    # The written-out recipe agrees: the course recipe, then the switch tail.
    for randomization in (
        switched, both, everything, Randomization(switches=off),
        Randomization(switches=replace(off, flip=(0.0, 0.02))),
        Randomization(samples=4, start_phase=False, bump_seeds=1,
                      switches=SwitchRandomization(delay=(1, 1), debounce=(2, 2))),
    ):
        for seed, count in ((1, 1), (3, 3), (7, 4), (11, 12)):
            rng = np.random.default_rng(seed)
            expected = _replay_switch_tail(randomization, rng, _replay_draw(randomization, rng, count))
            assert randomization.draw(np.random.default_rng(seed), count) == expected, (
                randomization, seed, count,
            )
    # A band pinned to one value draws it (integers(lo, hi + 1) is inclusive).
    pinned = Randomization(switches=SwitchRandomization(delay=(2, 2), debounce=(2, 2)))
    assert {(s.switch_delay_steps, s.switch_debounce)
            for s in pinned.draw(np.random.default_rng(1), 5)} == {(2, 2)}
    # The validation set of a switched run: NOMINAL + the fixed draws.
    config = EvolutionConfig(seed=5, randomization=Randomization(samples=2, validation_samples=6,
                                                                 switches=SwitchRandomization()))
    scenarios = validation_scenarios(config)
    assert len(scenarios) == 7
    assert scenarios[0] == NOMINAL
    assert scenarios[1:] == Randomization(switches=SwitchRandomization()).draw(
        np.random.default_rng([5, 2]), 6,
    )
    assert all(_switch_fields(s) != SWITCH_SCENARIO_DEFAULTS for s in scenarios[1:])


def test_preflight_needs_foot_switches_for_a_switch_block() -> None:
    switched = EvolutionConfig(randomization=Randomization(switches=SwitchRandomization()))
    preflight(CONTACT, switched)
    preflight(CONTACT_LAB, EvolutionConfig(randomization=Randomization(
        course=LAB_COURSE_BLOCK, switches=SwitchRandomization(),
    )))
    preflight(CONTACT, EvolutionConfig())
    preflight(FLAT, EvolutionConfig(randomization=Randomization()))
    for spec in (
        FLAT,  # the oscillator reads no switches
        EvalSpec(morphology=SHORT, terrains=(TERRAINS["flat"],), controller="neural-legs",
                 symmetry="none"),
        EvalSpec(morphology=SHORT, terrains=(TERRAINS["flat"],), controller="neural-legs-noclock",
                 symmetry="none"),
    ):
        with pytest.raises(ValueError, match="foot switches") as error:
            preflight(spec, switched)
        assert "neural-legs-contact" in str(error.value)


def test_a_switched_run_records_its_draws_and_replays(tmp_path: Path) -> None:
    config = EvolutionConfig(
        generations=1, popsize=2, seed=4,
        randomization=Randomization(samples=1, validation_samples=2,
                                    switches=SwitchRandomization()),
    )
    record = evolve(CONTACT, config, tmp_path / "switched")
    assert set(record["terrains"]) == {"flat#0", "flat#1", "flat#2"}
    validation = [Scenario.from_dict(d) for d in record["validation_scenarios"]]
    assert validation == list(validation_scenarios(config))
    assert validation[0] == NOMINAL
    assert all(_switch_fields(s) != SWITCH_SCENARIO_DEFAULTS for s in validation[1:])
    on_disk = json.loads((tmp_path / "switched" / "best.json").read_text())
    assert on_disk["validation_scenarios"][0] == json.loads(json.dumps(NOMINAL.to_dict()))
    assert [Scenario.from_dict(d) for d in on_disk["validation_scenarios"]] == validation
    saved = json.loads((tmp_path / "switched" / "config.json").read_text())
    assert saved["evolution"]["randomization"]["switches"] == SwitchRandomization().to_dict()
    assert EvolutionConfig.from_dict(saved["evolution"]) == config
    # The stored rollouts replay == through the Evaluator (the switches'
    # seeds are the scenario's, so the flips are the same in any process).
    genome = np.asarray(record["genome"], dtype=float)
    result = Evaluator(CONTACT).evaluate(genome, (), tuple(validation))
    for key, stored in record["terrains"].items():
        for field in ("fitness", "forward", "min_clearance", "min_leg_gap"):
            assert result["terrains"][key][field] == stored[field], (key, field)
    assert result["fitness"] == record["fitness"]


# --- real surfaces, task S8 (documentation; surface_design.md 8) ---------------


def _cli_options(capsys: pytest.CaptureFixture[str]) -> set[str]:
    """Every option string the evolve, replay and report CLIs accept."""
    from hexapod import evolve as evolve_cli
    from hexapod import replay as replay_cli
    from hexapod import report as report_cli

    options: set[str] = set()
    for entry in (evolve_cli._parse_args, replay_cli._parse_args, report_cli.main):  # noqa: SLF001
        with pytest.raises(SystemExit):
            entry(["--help"])
        options |= set(re.findall(r"--[a-z][a-z-]*", capsys.readouterr().out))
    return options


def test_readme_names_every_preset_and_only_real_lab_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    readme = (PROJECT / "README.md").read_text()
    table = readme[readme.index("## Terrains"):readme.index("### The race course")]
    for name, terrain in TERRAINS.items():
        row = re.search(rf"^\| `{name}` \| ([^|]+) \|", table, flags=re.MULTILINE)
        assert row, f"no Terrains row for {name}"
        if not terrain.is_course:
            assert float(row.group(1)) == terrain.friction, name
    lab_text = readme[readme.index("### The real course"):readme.index("## Experiment plan")]
    item = readme[readme.index("**6. Harden on the real course"):]
    flags = set(re.findall(r"--[a-z][a-z-]*", lab_text + item))
    assert {"--course-order", "--section-height", "--ramp-in", "--bump-shift",
            "--bump-softness", "--course-friction-of"} <= flags
    assert not flags - _cli_options(capsys)
    block = LAB_COURSE_BLOCK
    for (low, high), name in zip(block.friction, ("cardboard", "turf", "bumpmat"), strict=True):
        assert f"`{name}` {low:.2f}-{high:.2f}" in lab_text


def test_lab_runs_script_matches_the_lab_block_and_the_docs() -> None:
    script = (PROJECT / "experiments" / "lab_runs.sh").read_text()
    block = LAB_COURSE_BLOCK
    for (low, high), name in zip(block.friction, ("cardboard", "turf", "bumpmat"), strict=True):
        assert f"--course-friction-of {name} {low:.2f} {high:.2f}" in script
    assert f"--ramp-angle {block.ramp_angle[0]:.0f} {block.ramp_angle[1]:.0f}" in script
    assert f"--bump-softness {block.bump_softness[0]:.0f} {block.bump_softness[1]:.1f}" in script
    assert f"--course-torsional {block.torsional[0]:g} {block.torsional[1]:g}" in script
    assert f"--ramp-run {block.ramp_run[0]:g} {block.ramp_run[1]:g}" in script
    assert f"--ramp-probability {block.ramp_probability:g}" in script
    assert block.bump_shift and "--bump-shift" in script
    for doc in ("README.md", "CLAUDE.md", "METHODOLOGY.md"):
        assert "experiments/lab_runs.sh" in (PROJECT / doc).read_text(), doc


def test_methodology_quotes_the_calibrated_lab_rows() -> None:
    # S8: 9.15's random-course columns come from the S12 log, never from the
    # provisional softness mapping S6 first measured with.
    log = (PROJECT / "experiments" / "results" / "s12_softness"
           / "heldout_lab_after_s12.log").read_text()
    text = (PROJECT / "METHODOLOGY.md").read_text()
    section = text[text.index("### 9.15"):text.index("## 10. How we made sure")]
    # The S12 log's five champions (the lab runs joined LAB_RUNS after it, S14).
    for label in ("fast-l-robust", "race24-cpg", "race24-legs-forever", "course-fl", "course-legs"):
        all_12 = re.search(
            rf"^{label}\s+all 12\s+(\S+)(?: s)?\s+(\S+) s\s+(\d+)\s+(\d+) of 12\s+(\S+)\s+\S+ m\s+(\S+)"
            rf"\s+(\S+)\s+12$", log, flags=re.MULTILINE)
        nominal_lane = re.search(rf"^{label}\s+nominal lane\s+(\S+)$", log, flags=re.MULTILINE)
        assert all_12 and nominal_lane, label
        time, median, dnf, low, lowest, legs, lane = all_12.groups()
        row = re.search(rf"^\| `{label}` [^|]*\| ([^|]*)\| ([^|]*)\| ([^|]*)\| ([^|]*)\| ([^|]*)\|"
                        rf" ([^|]*)\| ([^|]*)\|", section, flags=re.MULTILINE)
        assert row, label
        cells = [cell.strip().replace("\N{MINUS SIGN}", "-") for cell in row.groups()]
        assert cells[0].startswith("DNF" if time == "DNF" else f"{time} s"), label
        assert cells[1].startswith(f"{median} s"), label
        assert cells[2:6] == [dnf, low, f"{lowest} cm", f"{legs} cm"], label
        assert cells[6] == f"{lane} m ({nominal_lane.group(1)} m)", label


def test_docs_name_the_one_lab_dnf_that_is_not_a_stall_on_the_ramp() -> None:
    # race24-legs-forever crosses the 10.6 deg ramp at the start line and is
    # merely too slow (experiments/results/s12_softness/dnf_positions.log).
    log = (PROJECT / "experiments" / "results" / "s12_softness" / "dnf_positions.log").read_text()
    past_the_ramp = re.findall(r"^(\S+) +c\d+ .*PAST THE RAMP$", log, flags=re.MULTILINE)
    assert past_the_ramp == ["race24-legs-forever"]
    for doc in ("README.md", "CLAUDE.md", "METHODOLOGY.md"):
        text = (PROJECT / doc).read_text()
        for claim in ("every DNF is a stall", "Every DNF is a stall", "every DNF a stall",
                      "every gait that fails, fails by stalling"):
            assert claim not in text, (doc, claim)
    text = (PROJECT / "METHODOLOGY.md").read_text()
    section = text[text.index("### 9.15"):text.index("## 10. How we made sure")]
    cell = re.search(r"^\| `race24-legs-forever` .*\| ([^|]*) \|$", section, flags=re.MULTILINE)
    assert cell and cell.group(1).startswith("6 of 12")
    for doc in ("README.md", "CLAUDE.md", "METHODOLOGY.md"):
        assert "2.68 m" in (PROJECT / doc).read_text(), doc


def test_checklist_sends_the_user_to_the_real_surfaces_only() -> None:
    checklist = (PROJECT / "LAB_CHECKLIST.md").read_text()
    # Section 5: the keys the template below it uses are accepted, by name.
    home = checklist[checklist.index("## 5. At home"):checklist.index("## 6. Added 28 Oct")]
    keys = re.search(r"`terrain_friction` object(.*?)each > 0", home, flags=re.DOTALL)
    assert keys
    listed = set(re.findall(r"`(\w+)`", keys.group(1)))
    assert listed == calibratable_floors()
    assert keys.group(1).index("`cardboard`") < keys.group(1).index("`flat`")
    # Section F and the lines that point at it: no carpet, no pads.
    friction = checklist[checklist.index("### F. Floor friction"):checklist.index("### G. Course")]
    for stale in ("carpet", "Carpet", "rubber pad", "PTFE", "smooth", "Pads:"):
        assert stale not in friction, stale
    for row in ("| cardboard |", "| turf |", "| mat "):
        assert row in friction, row
    for stale in ("F (bare, carpet and smooth)", "non-carpet", "F's pad"):
        assert stale not in checklist, stale
    # 7.1 and 7.3: the facts of 30 Oct, and each mat height where it can be set.
    surfaces = checklist[checklist.index("## 7. Surfaces"):]
    assert "whether the turf covers it" not in surfaces
    order_row = re.search(r"^\| 1 \| Section lengths and order:.*$", surfaces, flags=re.MULTILINE)
    assert order_row and "on the lab floor" not in order_row.group(0)
    assert "the mat's base and bump heights are `BumpPattern`" not in surfaces
    assert ("the mat's base (strip top) is the section height (`--section-height bumpmat M`); "
            "groove depth and bump heights are `BumpPattern` numbers") in surfaces
    # Foot pads are out (7.6): nothing in the checklist still plans one. The
    # sensor type "pressure pad" of 7.4 is a different thing and stays.
    for stale in ('"foot_friction_scale": "FILL"', "only once pads", "Foot pads (tape, rubber)",
                  "pad glued on", "the pad goes on", "glued pad", "questions 1, 6, 7",
                  "ignore organiser question 7"):
        assert stale not in checklist, stale
    template = json.loads(re.search(r"```json\n(.*?)```", home, flags=re.DOTALL).group(1))
    assert "foot_friction_scale" not in template
    assert "foot_friction_scale" in home  # the sentence saying it stays out
    # 7.1 and 7.3: what the user settled on 29-30 Oct is not asked again.
    for stale in ("wall distance (1.5 m", "section order, cardboard fixation",
                  "A second, denser tile pattern", "Walking direction relative to the strips",
                  "which tile pattern(s)", "strips along / across", "patterns ______",
                  "which surface is first", "Wall distance (tape at start"):
        assert stale not in surfaces, stale
    assert "the order of the two sections after the mat" in surfaces


def test_docs_state_the_lab_findings_the_code_and_the_logs_show() -> None:
    # Review 2 of task S8: what the prose says about the lab block against
    # the compiled model, the presets and the held-out log.
    methodology = " ".join((PROJECT / "METHODOLOGY.md").read_text().split())
    readme = " ".join((PROJECT / "README.md").read_text().split())
    claude = " ".join((PROJECT / "CLAUDE.md").read_text().split())
    # How far the race body reaches ahead of the core, from the compiled model.
    sim = HexapodSim(HexapodConfig(upper_leg_bricks=2, knee_rotation_deg=45, spine_spacer_bricks=2),
                     TERRAINS["flat"])
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    core_y = float(data.xpos[sim.core_body][1])
    root = model.body_rootid[sim.core_body]
    reach = max(
        data.geom_xpos[g][1] - core_y
        + np.abs(data.geom_xmat[g].reshape(3, 3)[1, :] * model.geom_size[g]).sum()
        for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == root
    )
    assert 0.45 < reach < 0.55
    assert "about 0.5 m ahead of the core" in methodology
    assert "about 0.4 m ahead" not in methodology
    # The twisting band: only surfaces of condim 4 have twisting friction.
    assert [s.condim for s in TERRAINS["lab"].sections] == [3, 4, 4]
    row = re.search(r"\| Twisting friction \| ([^|]*) \|", methodology)
    assert row and "only acts on the grass and the mat" in row.group(1)
    assert "cardboard" in row.group(1) and "condim 3" in row.group(1)
    assert "acts on the grass and the mat only" in readme
    # The best lab gait breaks the body rule too, and every summary says so.
    log = (PROJECT / "experiments" / "results" / "s12_softness"
           / "heldout_lab_after_s12.log").read_text()
    low = re.search(r"^course-legs +all 12 .*? (\d+) of 12", log, flags=re.MULTILINE)
    assert low and low.group(1) == "11"
    claim = "body under 2 cm on 11 of 12"
    for name, text in (("README.md", readme), ("CLAUDE.md", claude)):
        assert claim in text, name
    assert methodology.count(claim) >= 2
    positions = (PROJECT / "experiments" / "results" / "s12_softness"
                 / "body_rule_positions.log").read_text()
    assert "9 of the 11: mat only" in positions
    assert "2 of the 11: ramp" in positions
    # Section 12 agrees with sections 4.6 and 11.2.
    steps = methodology[methodology.index("## 12. Next steps"):methodology.index("## 13. Glossary")]
    for stale in ("can the real knee hinge be mounted", "pads over the lower front corner",
                  "If the team can add foot switches"):
        assert stale not in steps, stale
    assert "`Scenario.switch_*`" in steps and "`Randomization.switches`" in steps
    assert "mounted as a pad" not in methodology
    # CLAUDE.md: the course flags work on either preset, the unused field is
    # named, and what S7 still owes is on the Next list.
    assert "need `--terrains course`" not in claude
    assert "need a course terrain (`course`, `lab`, `race`)" in claude
    code = "".join(path.read_text() for path in (PROJECT / "hexapod").glob("*.py"))
    assert re.findall(r"\.pile\b", code) == [".pile"]  # the one check in Terrain
    assert "`Terrain.pile`" in claude and "no consumer" in claude
    assert re.search(r"Next: .*`heldout\.LAB_RUNS`.*no result recorded", claude)
    assert "OPEN USER DECISION" not in claude
    assert "generation-0 validation" not in claude + methodology


def test_methodology_records_the_lab_runs_validated_scores_of_generation_0() -> None:
    # What S7 owed: the `champion` column of each lab run's first history row.
    text = (PROJECT / "METHODOLOGY.md").read_text()
    section = text[text.index("### 9.15 "):text.index("### 9.16 ")]
    runs = ("lab-fl", "lab-legs", "lab-contact", "lab-cpg")
    if not all((PROJECT / "runs" / run / "history.csv").exists() for run in runs):
        pytest.skip("the lab runs are not on this machine")
    for run in runs:
        first = (PROJECT / "runs" / run / "history.csv").read_text().splitlines()[:2]
        row = dict(zip(first[0].split(","), first[1].split(","), strict=True))
        assert row["generation"] == "0"
        quoted = re.search(rf"^\| `{run}` \| ([^|]+) \|", section, flags=re.MULTILINE)
        assert quoted, run
        assert quoted.group(1).strip() == f"{float(row['champion']):+.2f}".replace("-", "\u2212")


def test_docs_describe_the_race_preset_as_the_code_has_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    readme = (PROJECT / "README.md").read_text()
    methodology = (PROJECT / "METHODOLOGY.md").read_text()
    race = TERRAINS["race"]
    block = COURSE_BLOCKS["race"]
    text = readme[readme.index("### The race preset"):readme.index("## Experiment plan")]
    assert not set(re.findall(r"--[a-z][a-z-]*", text)) - _cli_options(capsys)
    assert [section.name for section in race.sections] == ["bumpmat", "cardboard", "turf"]
    assert "`bumpmat`, `cardboard`, `turf`" in text
    assert f"{race.start_offset:.2f} m into the mat" in text
    assert f"({max_rollout_seconds(race):.2f} s)" in text
    low, high = block.section_height[2]
    assert f"--section-height-of turf {low:g} {high:g}" in text
    assert f"{low * 1000:.0f}-{high * 1000:.0f} mm" in text
    assert block.keep_first and "--course-keep-first" in text
    command = ("--branch-from runs/lab-legs-forever --terrains race --course-keep-first "
               f"--section-height-of turf {low:g} {high:g}")
    item = readme[readme.index("**6. Harden on the real course"):]
    for doc in (text, item, (PROJECT / "CLAUDE.md").read_text()):
        assert command in doc
    assert "standing start on the mat." not in item
    assert "race" not in DEFAULT_TABLE_TERRAINS
    assert "the `race` preset below" in readme
    # METHODOLOGY: 9.16 follows 9.15, with the four decisions; 4.6 is current.
    assert methodology.index("### 9.15 ") < methodology.index("### 9.16 The race preset")
    assert methodology.index("### 9.16 ") < methodology.index("## 10. How we made sure")
    section = methodology[methodology.index("### 9.16 "):methodology.index("## 10. How we made sure")]
    for decision in ("**Mat first", "**The whole robot on the mat", "**A height band for the grass",
                     "**No soft pile"):
        assert decision in section, decision
    assert f"{low * 1000:.0f}\u2013{high * 1000:.0f} mm" in section
    assert "the real standing start on the mat is not modelled yet" not in methodology
    assert "that decision is the user's and still open" not in methodology


def test_checklist_starts_the_next_lab_day_with_the_two_heights() -> None:
    checklist = (PROJECT / "LAB_CHECKLIST.md").read_text()
    day = checklist[checklist.index("### 7.6 Next lab day"):]
    assert "2-3 mm higher" in day[:day.index("| Priority |")]
    rows = re.findall(r"^\| (\S+) \| (.*)$", day, flags=re.MULTILINE)
    rows = [row for row in rows if row[0] != "Priority"]
    assert rows[0][0] == "1" and rows[0][1].startswith("**Turf height under a weighted brick")
    assert rows[1][0] == "1" and rows[1][1].startswith("**The edge at the ramp's foot")
    assert "first two rows of 7.6" in checklist[:checklist.index("## 1. Bring")]


def test_checklist_and_calibration_note_use_the_three_surface_names() -> None:
    checklist = (PROJECT / "LAB_CHECKLIST.md").read_text()
    section = checklist[checklist.index("## 7. Surfaces"):]
    for stale in ("turf -> `carpet`", "`_mat` note", "bare and padded"):
        assert stale not in section, stale
    rows = {
        "mat compliance": r"^\| 1 \| Mat compliance",
        "ramp foot edge": r"^\| 1 \| Ramp:.*foot edge height.*bevelled",
        "friction": r"^\| 1 \| Friction of each surface:.*bare brick only.*"
                    r"`terrain_friction` `cardboard`, `turf`, `bumpmat`",
        "turf sink": r"^- \*\*Turf\*\* \(priority 1\):.*sink",
    }
    for name, pattern in rows.items():
        assert re.search(pattern, section, flags=re.MULTILINE), name
    example = json.loads((PROJECT / "calibration.example.json").read_text())
    note = example["terrain_friction"]["_lab"]
    for section_terrain in TERRAINS["lab"].sections:
        assert f"`{section_terrain.name}`" in note, section_terrain.name
        assert section_terrain.name in calibratable_floors()
    assert load_calibration(PROJECT / "calibration.example.json") is not None


# --- the race course, randomisation and tools (S14; T75-T87, T89-T91) ---------
# The simulator half (T63-T74, T88) is at the end of tests/test_course.py.

LAB_DRAW_SHA = "cd6fd8ceb5b8e35377866ac679c35d336daa3c17d98369337b9bc49635fa6788"
LAB_DRAW_STATE = 203997309880739007648462087680453031401
DEFAULT_DRAW_SHA = "6eb15a237b670cc4c136d0f8d26544f6768492e80932e96194c4456d2ceb92ca"
DEFAULT_DRAW_STATE = 2102394811544500052261151241745370467
RACE = EvalSpec(morphology=SHORT, terrains=(TERRAINS["race"],))
RACE_BAND_FLAGS = ["--terrains", "race", "--course-keep-first",
                   "--section-height-of", "turf", "0.006", "0.014"]
# The surface each band belongs to, whatever the course's order is.
RACE_FRICTION = {"bumpmat": (0.45, 1.0), "cardboard": (0.25, 0.5), "turf": (0.25, 0.6)}


def _race_block() -> CourseRandomization:
    return COURSE_BLOCKS["race"]


def _race_randomization(**fields_: object) -> Randomization:
    return Randomization(samples=12, course=_race_block(), **fields_)


def _sha(scenarios: tuple[Scenario, ...]) -> str:
    return hashlib.sha256(
        json.dumps([s.to_dict() for s in scenarios], sort_keys=True).encode(),
    ).hexdigest()


# --- T75 --------------------------------------------------------------------


@pytest.mark.parametrize(("block", "sha", "state"), [
    (LAB_COURSE_BLOCK, LAB_DRAW_SHA, LAB_DRAW_STATE),
    (CourseRandomization(), DEFAULT_DRAW_SHA, DEFAULT_DRAW_STATE),
])
def test_existing_course_draws_are_the_pre_s14_draws(block, sha, state) -> None:  # noqa: ANN001
    rng = np.random.default_rng(2028)
    drawn = Randomization(samples=4, course=block, validation_samples=12).draw(rng, 12)
    assert _sha(drawn) == sha  # the scenarios on disk, key for key
    assert rng.bit_generator.state["state"]["state"] == state  # and no draw more or less
    assert all(s.section_heights is None for s in drawn)
    # The block itself writes the keys it wrote.
    assert set(LAB_COURSE_BLOCK.to_dict()) == {
        "sections", "shuffle", "friction", "torsional", "ramp_probability", "ramp_angle",
        "ramp_run", "ramp_at", "bump_shift", "bump_softness",
    }


# --- T76 --------------------------------------------------------------------


def test_stored_lab_fl_champion_replays_bit_identically() -> None:
    best = PROJECT / "runs" / "lab-fl" / "best.json"
    if not best.is_file():
        pytest.skip(f"{best} is not available")
    record = json.loads(best.read_text())
    spec = EvalSpec.from_dict(record["spec"])
    assert spec.terrain("lab") == TERRAINS["lab"]
    scenarios = tuple(Scenario.from_dict(d) for d in record["validation_scenarios"])
    assert scenarios[0] == NOMINAL and len(scenarios) > 1
    assert json.loads(json.dumps(tuple(s.to_dict() for s in scenarios))) == record["validation_scenarios"]
    genome = np.asarray(record["genome"], dtype=float)
    result = Evaluator(spec).evaluate(
        genome, tuple(record["validation_frictions"]), scenarios,
    )
    for key, stored in record["terrains"].items():
        for field in ("fitness", "forward", "min_clearance", "min_leg_gap"):
            assert result["terrains"][key][field] == stored[field], (key, field)
    assert result["fitness"] == record["fitness"]


# --- T77 --------------------------------------------------------------------


def test_course_block_new_fields_default_validate_and_stay_off_disk() -> None:
    block = CourseRandomization()
    assert block.keep_first is False and block.section_height is None
    assert "keep_first" not in block.to_dict() and "section_height" not in block.to_dict()
    full = CourseRandomization(keep_first=True, section_height=(None, [0.006, 0.014], None))
    assert full.section_height == (None, (0.006, 0.014), None)
    data = json.loads(json.dumps(full.to_dict()))
    assert data["keep_first"] is True
    assert data["section_height"] == [None, [0.006, 0.014], None]
    assert CourseRandomization.from_dict(data) == full
    for bad in (
        {"keep_first": 1},
        {"keep_first": "yes"},
        {"section_height": (0.006, 0.014)},  # not per surface
        {"section_height": ((0.006, 0.014), None)},  # two pairs for three surfaces
        {"section_height": (None, None, (0.014, 0.006))},
        {"section_height": (None, None, (0.006, 0.0161))},  # past the band's cap
        {"section_height": (None, None, (-0.001, 0.01))},
        {"section_height": (None, None, "x")},
    ):
        with pytest.raises(ValueError, match="keep_first|section_height"):
            CourseRandomization(**bad)
    assert evolve_module.MAX_SECTION_HEIGHT_M == 0.016
    # An all-None block is a block with nothing to draw: refused, say None.
    with pytest.raises(ValueError, match="section_height"):
        CourseRandomization(section_height=(None, None, None))
    # A block unpickled from before the fields (a running run's checkpoint)
    # reads the class attributes and draws what it drew.
    old = pickle.loads(pickle.dumps(LAB_COURSE_BLOCK))
    del old.__dict__["keep_first"], old.__dict__["section_height"]
    assert old == LAB_COURSE_BLOCK and old.to_dict() == LAB_COURSE_BLOCK.to_dict()
    drawn = Randomization(samples=4, course=old).draw(np.random.default_rng(1), 5)
    assert drawn == Randomization(samples=4, course=LAB_COURSE_BLOCK).draw(np.random.default_rng(1), 5)


# --- T78 --------------------------------------------------------------------


def test_race_block_is_the_lab_block_by_surface_name() -> None:
    race, block = TERRAINS["race"], _race_block()
    assert COURSE_BLOCKS["lab"] is LAB_COURSE_BLOCK
    assert block == evolve_module.RACE_COURSE_BLOCK
    names = [s.name for s in race.sections]
    lab_names = [s.name for s in TERRAINS["lab"].sections]
    for name in names:
        assert block.friction[names.index(name)] == LAB_COURSE_BLOCK.friction[lab_names.index(name)]
    for field in ("torsional", "ramp_probability", "ramp_angle", "ramp_run", "ramp_at",
                  "bump_shift", "bump_softness", "shuffle", "sections"):
        assert getattr(block, field) == getattr(LAB_COURSE_BLOCK, field), field
    assert block.keep_first is True
    assert block.section_height == (None, None, (0.006, 0.014))
    preflight(RACE, EvolutionConfig(randomization=Randomization(course=block)))


# --- T79 --------------------------------------------------------------------


def test_keep_first_changes_no_draw_and_balances_the_orders() -> None:
    lab = Randomization(samples=4, course=LAB_COURSE_BLOCK)
    kept = Randomization(samples=4, course=replace(LAB_COURSE_BLOCK, keep_first=True))
    for seed, count in itertools.product((0, 1, 2028, 2029), (1, 2, 3, 4, 7, 12, 13)):
        rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
        free, first = lab.draw(rng_a, count), kept.draw(rng_b, count)
        assert rng_a.bit_generator.state == rng_b.bit_generator.state, (seed, count)
        for a, b in zip(free, first, strict=True):
            assert replace(a, course_order=()) == replace(b, course_order=())  # all else equal
            assert b.course_order[0] == 0 and sorted(b.course_order) == [0, 1, 2]
    # Both orders after the first section, evenly, in every validation set
    # and every training draw (a naive "pull 0 to the front" gives 2:1 per
    # permutation, up to 8:4 per 12).
    for seed in range(60):
        for count, half in ((12, 6), (4, 2), (2, 1)):
            rng = np.random.default_rng(seed)
            orders = collections.Counter(s.course_order for s in kept.draw(rng, count))
            assert orders == {(0, 1, 2): half, (0, 2, 1): half}, (seed, count, orders)
    # A single draw (replay --random-course) still varies.
    singles = {kept.draw(np.random.default_rng(seed), 1)[0].course_order for seed in range(40)}
    assert singles == {(0, 1, 2), (0, 2, 1)}
    # Other section counts: slot 0 kept, the rest rotated and permuted.
    four = Randomization(samples=4, course=CourseRandomization(sections=4, keep_first=True))
    drawn = four.draw(np.random.default_rng(3), 30)
    assert {s.course_order[0] for s in drawn} == {0}
    assert all(sorted(s.course_order) == [0, 1, 2, 3] for s in drawn)
    assert len({s.course_order for s in drawn}) > 3
    for sections in (1, 2):
        single = Randomization(course=CourseRandomization(sections=sections, keep_first=True,
                                                          ramp_probability=0.0))
        assert {s.course_order for s in single.draw(np.random.default_rng(0), 5)} == {
            tuple(range(sections)),
        }
    # Without the shuffle it does nothing.
    off = Randomization(course=replace(LAB_COURSE_BLOCK, shuffle=False, keep_first=True))
    assert off.draw(np.random.default_rng(0), 3)[0].course_order == ()


def test_no_drawn_race_scenario_starts_on_the_ramp() -> None:
    race = TERRAINS["race"]
    reach = HexapodSim(HexapodConfig(upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45,
                                     spine_spacer_bricks=2)).front_reach()
    for seed in range(40):
        for scenario in _race_randomization().draw(np.random.default_rng(seed), 12):
            layout = course_layout(race, scenario)
            assert layout.ramp is not None and layout.ramp[2] >= reach
            assert layout.ramp[2] in (pytest.approx(0.6), pytest.approx(1.6))
    # The tool's own note says so.
    config = EvolutionConfig(randomization=Randomization(course=_race_block()))
    assert any("0 of" in note for note in evolve_module._slope_start_notes(RACE, config))


# --- T80 --------------------------------------------------------------------


def test_section_height_draws_come_after_every_existing_draw() -> None:
    plain = replace(LAB_COURSE_BLOCK, keep_first=True)
    band = replace(plain, section_height=(None, (0.006, 0.014), None))
    switches = SwitchRandomization(delay=(0, 2), flip=(0.0, 0.1))
    for extra in ({}, {"switches": switches}):
        rng_a, rng_b = np.random.default_rng(9), np.random.default_rng(9)
        without = Randomization(samples=4, course=plain, **extra).draw(rng_a, 9)
        with_band = Randomization(samples=4, course=band, **extra).draw(rng_b, 9)
        for a, b in zip(without, with_band, strict=True):
            assert replace(b, section_heights=None) == a  # every other number the same
            assert b.section_heights[0] is None and b.section_heights[2] is None
            assert 0.006 <= b.section_heights[1] <= 0.014
            assert type(b.section_heights[1]) is float
        # Exactly the appended draws were made: one per scenario.
        rng_a.uniform(size=9)
        assert rng_a.bit_generator.state == rng_b.bit_generator.state
    # Scenarios of the band differ, and the number of draws depends on the
    # configuration only: two bands, two draws per scenario.
    heights = [s.section_heights[1] for s in with_band]
    assert len(set(heights)) == len(heights)
    two = replace(plain, section_height=((0.003, 0.004), (0.006, 0.014), None))
    rng_c = np.random.default_rng(9)
    drawn = Randomization(samples=4, course=two).draw(rng_c, 9)
    assert all(s.section_heights[2] is None and s.section_heights[0] <= 0.004 for s in drawn)
    # A course without the block field: not a draw, not a key.
    assert all("section_heights" not in s.to_dict()
               for s in Randomization(course=plain).draw(np.random.default_rng(9), 3))
    # random_course of the race block carries the band and keeps the mat first.
    scenario = random_course(7, _race_block())
    assert scenario.course_order[0] == 0
    assert 0.006 <= scenario.section_heights[2] <= 0.014
    assert scenario.section_heights[:2] == (None, None)


# --- T81 --------------------------------------------------------------------


def _cli_error(argv: list[str], capsys: pytest.CaptureFixture[str], tmp_path: Path) -> str:
    before = sorted(tmp_path.rglob("*"))
    assert evolve_module.main([*argv, "--out", str(tmp_path), "--name", "bad"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:"), captured.err
    assert sorted(tmp_path.rglob("*")) == before  # nothing written
    return captured.err


def test_new_course_flags_fail_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    short = ["--generations", "1", "--popsize", "2", "--workers", "1"]
    # They imply --randomize-course, so they need a course.
    err = _cli_error(["--terrains", "flat", "--course-keep-first", *short], capsys, tmp_path)
    assert "--terrains course" in err or "course" in err
    err = _cli_error(["--terrains", "flat", "--section-height-of", "turf", "0.006", "0.014", *short],
                     capsys, tmp_path)
    assert "course" in err
    err = _cli_error(["--terrains", "race", "--no-randomize-course", "--course-keep-first", *short],
                     capsys, tmp_path)
    assert "--no-randomize-course contradicts --course-keep-first" in err
    err = _cli_error(["--terrains", "race", "--no-randomize-course",
                      "--section-height-of", "turf", "0.006", "0.014", *short], capsys, tmp_path)
    assert "--no-randomize-course contradicts --section-height-of" in err
    # keep_first needs the shuffle it keeps a slot of.
    err = _cli_error(["--terrains", "race", "--course-keep-first", "--no-course-shuffle", *short],
                     capsys, tmp_path)
    assert "--course-keep-first" in err and "shuffle" in err
    err = _cli_error(["--terrains", "race", "--course-keep-first", *short,
                      "--course-order", "bumpmat", "turf", "cardboard"], capsys, tmp_path)
    assert "--course-keep-first" in err and "--course-shuffle" in err
    # Names, ranges, repeats.
    err = _cli_error(["--terrains", "race", "--course-keep-first",
                      "--section-height-of", "carpet", "0.006", "0.014", *short], capsys, tmp_path)
    assert "carpet" in err
    err = _cli_error(["--terrains", "race", "--course-keep-first",
                      "--section-height-of", "turf", "0.006", "0.02", *short], capsys, tmp_path)
    assert "section_height" in err
    err = _cli_error(["--terrains", "race", "--course-keep-first",
                      "--section-height-of", "turf", "0.006", "0.014",
                      "--section-height-of", "turf", "0.006", "0.012", *short], capsys, tmp_path)
    assert "twice" in err
    err = _cli_error(["--terrains", "race", "--course-keep-first",
                      "--section-height-of", "bumpmat", "0.001", "0.002", *short], capsys, tmp_path)
    assert "strip" in err
    # The nominal height keeps its 1 cm cap: only the band may go to 1.6 cm.
    err = _cli_error(["--terrains", "race", "--course-keep-first",
                      "--section-height", "turf", "0.014", *short], capsys, tmp_path)
    assert "height" in err


def test_preflight_refuses_a_start_on_the_ramp() -> None:
    block = _race_block()
    with pytest.raises(ValueError, match="keep"):  # the turf could be drawn into slot 0
        preflight(RACE, EvolutionConfig(randomization=Randomization(
            course=replace(block, keep_first=False),
        )))
    ramp_first = Terrain.as_course(
        "t", (replace(TERRAINS["turf"], height=0.008), TERRAINS["cardboard"], TERRAINS["flat"]),
        ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf",
    )
    with pytest.raises(ValueError, match="keep_first"):  # kept in slot 0: always on the ramp
        preflight(EvalSpec(morphology=SHORT, terrains=(ramp_first,)), EvolutionConfig(
            randomization=Randomization(course=CourseRandomization(keep_first=True)),
        ))
    # Lab's own start on the ramp in one rollout of three stays allowed (its runs do it).
    preflight(EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"],)), EvolutionConfig(
        randomization=Randomization(course=LAB_COURSE_BLOCK),
    ))
    # A course without a ramp may shuffle at any start offset.
    flat_race = replace(TERRAINS["race"], ramp_angle_deg=0.0, ramp_in="")
    preflight(EvalSpec(morphology=SHORT, terrains=(flat_race,)), EvolutionConfig(
        randomization=Randomization(course=replace(block, keep_first=False, ramp_probability=0.0)),
    ))
    # A band on the mat below its strips.
    with pytest.raises(ValueError, match="strip"):
        preflight(RACE, EvolutionConfig(randomization=Randomization(
            course=replace(block, section_height=((0.001, 0.002), None, None)),
        )))


# --- T82 --------------------------------------------------------------------


def _branch_config(parent: dict, flags: list[str]) -> tuple[EvalSpec, EvolutionConfig]:
    base_spec = EvalSpec.from_dict(parent["spec"])
    base_config = EvolutionConfig.from_dict(parent["evolution"])
    args = evolve_module._parse_args(["--branch-from", "unused", *flags])
    spec = evolve_module._spec_from_args(args, base_spec)
    config = evolve_module._config_from_args(args, base_config, branching=True,
                                             terrains=spec.terrains,
                                             parent_terrains=base_spec.terrains)
    return spec, config


def _assert_bands_by_name(spec: EvalSpec, config: EvolutionConfig) -> None:
    course = spec.terrains[0]
    names = [s.name for s in course.sections]
    block = config.randomization.course
    for name, band in RACE_FRICTION.items():
        assert block.friction[names.index(name)] == band, name
    assert block.section_height[names.index("turf")] == (0.006, 0.014)
    assert block.section_height[names.index("cardboard")] is None
    assert block.section_height[names.index("bumpmat")] is None
    # And drawn on the right surface: the three bands tell the surfaces apart.
    for scenario in config.randomization.draw(np.random.default_rng(4), 30):
        layout = course_layout(course, scenario)
        for name, (low, high) in RACE_FRICTION.items():
            assert low <= layout.surfaces[names.index(name)].friction <= high, name
        assert 0.006 <= layout.surfaces[names.index("turf")].height <= 0.014
        assert layout.surfaces[names.index("cardboard")].height == 0.004
        assert layout.surfaces[names.index("bumpmat")].height == 0.003


def test_branch_of_stored_lab_fl_config_puts_each_band_on_its_surface() -> None:
    config_json = PROJECT / "runs" / "lab-fl" / "config.json"
    if not config_json.is_file():
        pytest.skip(f"{config_json} is not available")
    parent = json.loads(config_json.read_text())
    # What the stored run says: its bands in the lab order.
    assert parent["evolution"]["randomization"]["course"]["friction"] == [
        [0.25, 0.5], [0.25, 0.6], [0.45, 1.0],
    ]
    spec, config = _branch_config(parent, RACE_BAND_FLAGS)
    assert spec.terrains == (TERRAINS["race"],)
    assert [s.name for s in spec.terrains[0].sections] == ["bumpmat", "cardboard", "turf"]
    assert config.randomization.course.friction == _race_block().friction
    assert config.randomization.course.keep_first is True
    assert config.randomization.course.bump_softness == (0.0, 1.5)
    _assert_bands_by_name(spec, config)
    preflight(spec, config)
    # A later branch of that branch, back and forth, still follows by name.
    saved = {"spec": spec.to_dict(), "evolution": config.to_dict()}
    assert json.loads(json.dumps(saved))["evolution"]["randomization"]["course"]["section_height"] == [
        None, None, [0.006, 0.014],
    ]
    reordered, again = _branch_config(
        json.loads(json.dumps(saved)),
        ["--course-order", "bumpmat", "turf", "cardboard", "--course-shuffle"],
    )
    assert [s.name for s in reordered.terrains[0].sections] == ["bumpmat", "turf", "cardboard"]
    _assert_bands_by_name(reordered, again)
    assert reordered.terrains[0].start_offset == 0.40
    assert again.randomization.course.keep_first is True
    # Without the keep-first flag the branch fails: the turf would come first.
    spec, config = _branch_config(parent, ["--terrains", "race"])
    with pytest.raises(ValueError, match="keep"):
        preflight(spec, config)


def test_branch_onto_race_smoke_prints_the_bands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    parent = PROJECT / "runs" / "lab-fl"
    if not (parent / "best.json").is_file() or not (parent / "config.json").is_file():
        pytest.skip(f"{parent} is not available")
    before = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in parent.iterdir()}
    args = ["--branch-from", str(parent), "--out", str(tmp_path), "--name", "race-fl", *RACE_BAND_FLAGS,
            "--generations", "1", "--popsize", "2", "--workers", "1",
            "--randomize-samples", "1", "--validation-samples", "2"]
    assert evolve_module.main(args) == 0
    out = capsys.readouterr().out
    assert "Branching from" in out
    line = next(text for text in out.splitlines() if text.startswith("Course bands of 'race'"))
    assert "slot 0 keeps bumpmat" in line
    assert re.search(r"bumpmat friction 0\.45-1\b", line)
    assert re.search(r"cardboard friction 0\.25-0\.5\b", line)
    assert re.search(r"turf friction 0\.25-0\.6\b.*height 0\.006-0\.014 m", line)
    assert "All sections: torsional 0.005-0.03." in line
    assert "0 of 3 validation scenarios of 'race' start on the slope" in out
    assert {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in parent.iterdir()} == before
    saved = json.loads((tmp_path / "race-fl" / "config.json").read_text())
    assert saved["spec"]["terrains"] == [TERRAINS["race"].to_dict()]
    block = saved["evolution"]["randomization"]["course"]
    assert block["friction"] == [[0.45, 1.0], [0.25, 0.5], [0.25, 0.6]]
    assert block["keep_first"] is True and block["section_height"] == [None, None, [0.006, 0.014]]
    assert EvolutionConfig.from_dict(saved["evolution"]).randomization.course.friction == (
        (0.45, 1.0), (0.25, 0.5), (0.25, 0.6),
    )
    record = json.loads((tmp_path / "race-fl" / "best.json").read_text())
    scenarios = [Scenario.from_dict(s) for s in record["validation_scenarios"]]
    assert scenarios[0] == NOMINAL
    assert "section_heights" not in record["validation_scenarios"][0]  # nominal stays as it was
    assert all(s.course_order[0] == 0 and 0.006 <= s.section_heights[2] <= 0.014
               for s in scenarios[1:])
    assert list(record["terrains"]) == ["race#0", "race#1", "race#2"]
    # The lineage records the changes, under their real keys.
    changes = saved["branched_from"]["changes"]
    assert changes["evolution.randomization.course.keep_first"] == [None, True]


# --- T83 --------------------------------------------------------------------


def test_heldout_race_block_is_fixed_and_lab_runs_gained_the_lab_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    heldout = _heldout()
    assert (heldout.RACE_TERRAIN, heldout.RACE_SELECTOR) == ("race", "race")
    drawn = Randomization(
        samples=12, friction=0, servo_strength=0, delay=0, payload=0, start_phase=False,
        bump_seeds=1, course=_race_block(),
    ).draw(np.random.default_rng(2029), 12)
    courses = heldout.race_scenarios()
    assert courses == [replace(course, bump_seed=None) for course in drawn]
    assert all(c.course_order[0] == 0 for c in courses)
    assert sum(c.course_order == (0, 1, 2) for c in courses) == 6
    assert all(heldout.ramp_within_race(c, TERRAINS["race"]) for c in courses)
    # The four lab runs are in the block; the seed-2026 block does not grow.
    for label in ("lab-legs", "lab-fl", "lab-cpg", "lab-contact"):
        assert heldout.LAB_RUNS[label] == (f"runs/{label}", {})
        assert label not in heldout.RUNS
    assert heldout.RACE_RUNS == heldout.LAB_RUNS
    jobs = heldout.jobs_for({"lab-fl"}, race_only=True)
    assert all(job[:4] == ("lab-fl", "runs/lab-fl", {}, "race") for job in jobs)
    assert [job[4] for job in jobs] == [Scenario(), *courses]
    assert heldout.jobs_for({"lab-fl"}) == []  # the default blocks do not grow
    assert heldout.jobs_for({"lab-fl"}, course_only=True) == []
    both = heldout.jobs_for({"lab-fl"}, lab_only=True, race_only=True)
    assert both == (heldout.jobs_for({"lab-fl"}, lab_only=True)
                    + heldout.jobs_for({"lab-fl"}, race_only=True))

    submitted: list[list[tuple]] = []

    class _Pool:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "_Pool":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def map(self, fn: object, jobs: list, chunksize: int = 1) -> list:  # noqa: ARG002
            jobs = list(jobs)
            submitted.append(jobs)
            return [(job[0], job[3], 0.0, 0.03, 0.1, 10.0, False, 0.02, 1.3) for job in jobs]

    monkeypatch.setattr(heldout, "ProcessPoolExecutor", _Pool)
    # A run that is absent is skipped, with a word, whichever block asks.
    root = Path(str(heldout.ROOT))
    monkeypatch.setattr(sys, "argv", ["heldout.py", "race"])
    real_present = heldout.run_present
    monkeypatch.setattr(heldout, "run_present", lambda run: run != "runs/lab-cpg")
    assert heldout.main() == 0
    captured = capsys.readouterr()
    labels = {job[0] for job in submitted[-1]}
    assert "lab-cpg" not in labels and "lab-fl" in labels
    assert "lab-cpg" in captured.err and "absent" in captured.err
    assert "lab-cpg" not in captured.out
    assert "2029" in captured.out and "race" in captured.out and "lab-fl" in captured.out
    monkeypatch.setattr(heldout, "run_present", lambda run: False)
    monkeypatch.setattr(sys, "argv", ["heldout.py", "race", "lab-fl"])
    assert heldout.main() == 2
    assert "lab-fl" in capsys.readouterr().err
    monkeypatch.setattr(heldout, "run_present", real_present)
    assert real_present("runs/__no_such_run__") is False
    assert root.is_dir()
    # Without its selector a lab run stays unknown to the old blocks.
    monkeypatch.setattr(sys, "argv", ["heldout.py", "lab-fl"])
    assert heldout.main() == 2
    capsys.readouterr()


# --- T84 --------------------------------------------------------------------


def test_race_course_through_report_and_replay(
    replay_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay, report  # noqa: PLC0415

    run = str(replay_run)
    capsys.readouterr()
    # The documented command; the default tables stay as they are.
    assert report.main([run, "--race", "--terrains", "race"]) == 0
    table = capsys.readouterr().out
    assert next(line for line in table.splitlines() if line.startswith("run")).split()[:2] == [
        "run", "race",
    ]
    assert "race" not in DEFAULT_TABLE_TERRAINS
    assert report.main([run, "--race", "--terrains", "race", "--random-course", "3"]) == 0
    table = capsys.readouterr().out
    assert "random course 3" in table and "in turf, foot at" in table
    assert "sections bumpmat >" in table and "height turf" in table
    assert report.main([run, "--terrains", "race", "--duration", "33"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "32.5" in captured.err
    # replay: the nominal table says where the start is, the random course
    # draws from the race block.
    assert replay.main([run, "--terrains", "race", "--random-course", "3", "--race"]) == 0
    table = capsys.readouterr().out
    assert "sections bumpmat >" in table
    assert replay.course_label(TERRAINS["race"]).endswith("start 0.4 m into bumpmat")
    assert "start" not in replay.course_label(TERRAINS["lab"])
    assert "height turf 12.0 mm" in replay.scenario_label(
        Scenario(section_heights=(None, None, 0.012)), TERRAINS["race"],
    )


# --- T85 --------------------------------------------------------------------


def test_race_course_block_on_two_courses_refuses_bands_by_index() -> None:
    # Two courses of different section orders cannot share per-surface bands:
    # the flags name sections and the block stores them by index.
    args = evolve_module._parse_args([
        "--terrains", "lab", "race", "--section-height-of", "turf", "0.006", "0.014",
    ])
    with pytest.raises(ValueError, match="disagree"):
        evolve_module._randomization_from_args(args, None, (TERRAINS["lab"], TERRAINS["race"]))


# --- T86 --------------------------------------------------------------------


def test_replay_scenario_refuses_a_course_with_other_surfaces(
    replay_run: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # A stored scenario indexes the surfaces of the run's own course: on a
    # course of other sections, or the same sections in another order, its
    # order and bands would land on the wrong surfaces (review of S14).
    from hexapod import replay  # noqa: PLC0415

    run = str(replay_run)
    capsys.readouterr()
    for terrains in (["lab"], ["race"], ["course", "race"]):
        assert replay.main([run, "--terrains", *terrains, "--scenario", "1"]) == 2
        captured = capsys.readouterr()
        assert captured.err.startswith("error:")
        assert "--scenario 1" in captured.err and "--random-course" in captured.err
        assert "linoleum, carpet, flat" in captured.err
        assert captured.out == ""
    # The default tables hold more than one course: they must be named.
    assert replay.main([run, "--scenario", "1"]) == 2
    assert "--terrains" in capsys.readouterr().err
    # Its own course with a plain floor is what the champion was scored on.
    assert replay.main([run, "--terrains", "course", "flat", "--scenario", "1"]) == 0
    assert "validation scenario 1" in capsys.readouterr().out
    # The nominal scenario names no surface: it means the same on any course.
    assert replay.main([run, "--terrains", "race", "--scenario", "0"]) == 0
    capsys.readouterr()


def test_replay_scenario_surface_rule_on_the_stored_lab_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay  # noqa: PLC0415

    run = PROJECT / "runs" / "lab-fl"
    if not (run / "best.json").exists():
        pytest.skip("runs/lab-fl is absent")
    capsys.readouterr()
    # The reviewed command: turf first on `race`, the robot on the ramp.
    assert replay.main([str(run), "--terrains", "race", "--scenario", "2", "--race"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:")
    assert "cardboard, turf, bumpmat" in captured.err
    assert "bumpmat, cardboard, turf" in captured.err
    assert captured.out == ""
    # On its own course the same scenario keeps its surfaces.
    assert replay.main([str(run), "--terrains", "lab", "--scenario", "2"]) == 0
    assert "sections bumpmat > turf > cardboard" in capsys.readouterr().out


def test_replay_scenario_refuses_per_surface_fields_only() -> None:
    from hexapod import replay  # noqa: PLC0415

    spec = EvalSpec(morphology=SHORT, terrains=(TERRAINS["lab"],))
    lab, race = {"lab": TERRAINS["lab"]}, {"race": TERRAINS["race"]}
    per_surface = (
        Scenario(course_order=(2, 1, 0)),
        Scenario(course_friction=(0.3, 0.4, 0.8)),
        Scenario(course_torsional=(0.01, 0.02, 0.03)),
        Scenario(section_heights=(None, 0.012, None)),
    )
    for scenario in per_surface:
        replay.check_scenario_surfaces(spec, scenario, 1, lab)
        with pytest.raises(ValueError, match="--scenario 1"):
            replay.check_scenario_surfaces(spec, scenario, 1, race)
    # No surface named: the old scale fields and the ramp mean the same anywhere.
    replay.check_scenario_surfaces(spec, NOMINAL, 0, race)
    replay.check_scenario_surfaces(spec, Scenario(friction_scale=0.8, ramp_angle_deg=9.0), 1, race)
    # A plain floor has no surfaces to confuse; a run without a course has
    # none to index, so its per-surface scenario fits no course.
    replay.check_scenario_surfaces(spec, per_surface[0], 1, {"flat": TERRAINS["flat"]})
    plain = EvalSpec(morphology=SHORT, terrains=(TERRAINS["flat"],))
    with pytest.raises(ValueError, match="--scenario 1"):
        replay.check_scenario_surfaces(plain, per_surface[0], 1, lab)


# --- T87 --------------------------------------------------------------------


def test_a_scenario_cannot_start_on_the_ramp_of_a_start_offset_course(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `Terrain` and preflight check the nominal order and the drawn block; a
    # stored or hand-made scenario reaches course_layout, the one place every
    # rollout goes through, and is refused before a float is written.
    from hexapod import replay  # noqa: PLC0415

    race = TERRAINS["race"]
    turf_first = Scenario(course_order=(2, 0, 1))
    with pytest.raises(ValueError, match="start on the ramp"):
        course_layout(race, turf_first)
    sim = HexapodSim(SHORT, race)
    before = sim.model.geom_pos.copy(), sim.model.geom_friction.copy()
    with pytest.raises(ValueError, match="start on the ramp"):
        sim._apply_course(turf_first)
    assert np.array_equal(sim.model.geom_pos, before[0])
    assert np.array_equal(sim.model.geom_friction, before[1])
    # A parked ramp, or the turf anywhere else, is no ramp under the robot.
    assert course_layout(race, Scenario(course_order=(2, 0, 1), ramp_angle_deg=0.0)).ramp is None
    assert course_layout(race, Scenario(course_order=(1, 0, 2))).ramp[2] > 0.5
    # A ramp a scenario switches on over a course parked at build time.
    parked = replace(race, ramp_angle_deg=0.0)
    assert course_layout(parked, Scenario(course_order=(2, 0, 1))).ramp is None
    with pytest.raises(ValueError, match="start on the ramp"):
        course_layout(parked, Scenario(course_order=(2, 0, 1), ramp_angle_deg=10.0))
    # s = 0 keeps what `lab`'s runs do: one rollout in three on the ramp.
    assert course_layout(TERRAINS["lab"], Scenario(course_order=(1, 0, 2))).ramp[2] == 0.0

    # replay turns it into an error line, whatever the run's own course says.
    monkeypatch.setattr(replay, "load_champion", lambda _: (RACE, np.zeros(1)))
    monkeypatch.setattr(replay, "validation_scenario", lambda *_: turf_first)
    capsys.readouterr()
    assert replay.main(["unused", "--terrains", "race", "--scenario", "2"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "start on the ramp" in captured.err
    assert captured.out == ""


# --- T89 --------------------------------------------------------------------

# Each surface's band and nominal height on the presets (surface_design.md 2.3).
RANDOM_COURSE_BANDS = {
    "race": {"bumpmat": ((0.45, 1.0), (0.003, 0.003)), "cardboard": ((0.25, 0.5), (0.004, 0.004)),
             "turf": ((0.25, 0.6), (0.006, 0.014))},
    "lab": {"bumpmat": ((0.45, 1.0), (0.003, 0.003)), "cardboard": ((0.25, 0.5), (0.004, 0.004)),
            "turf": ((0.25, 0.6), (0.008, 0.008))},
}


def _section_list(terrain: Terrain) -> list[str]:
    return [section.name for section in terrain.sections]


def _reordered(name: str, *order: str) -> tuple[EvalSpec, Terrain]:
    """What ``--terrains NAME --course-order ...`` stores, reloaded."""
    spec = _spec(FLAT, "--terrains", name, "--course-order", *order)
    stored = EvalSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    return stored, stored.terrain(name)


def _physical(terrain: Terrain, scenario: Scenario) -> tuple:
    """The course a scenario lays on ``terrain``, independent of its section
    list: the surfaces by name, the name in each slot, the ramp, the mat."""
    layout = course_layout(terrain, scenario)
    names = _section_list(terrain)
    return (dict(zip(names, layout.surfaces, strict=True)), [names[i] for i in layout.order],
            layout.ramp, layout.base_height, layout.bump_windows, layout.bump_x)


@pytest.mark.parametrize(("name", "order"), [
    ("race", ("bumpmat", "turf", "cardboard")),
    ("lab", ("turf", "bumpmat", "cardboard")),
])
def test_a_random_race_course_is_the_same_course_on_a_reordered_run(
    name: str, order: tuple[str, ...],
) -> None:
    # COURSE_BLOCKS index the bands by the preset's order, and terrain_for
    # hands back the run's own order: every band must stay on its surface.
    from hexapod import replay  # noqa: PLC0415

    preset = TERRAINS[name]
    _, own = _reordered(name, *order)
    assert tuple(_section_list(own)) == order != tuple(_section_list(preset))
    seen: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)
    for seed in range(300):
        drawn = replay.random_courses(seed, {name: preset})[name]
        assert drawn == random_course(seed, COURSE_BLOCKS[name])  # the preset: as always
        mine = replay.random_courses(seed, {name: own})[name]
        assert _physical(own, mine) == _physical(preset, drawn), seed
        for surface, values in _physical(own, mine)[0].items():
            seen[surface].append((values.friction, values.height))
    for surface, ((low, high), (lowest, highest)) in RANDOM_COURSE_BANDS[name].items():
        frictions, heights = np.array(seen[surface]).T
        assert low <= frictions.min() and frictions.max() <= high, surface
        assert frictions.min() < low + 0.1 * (high - low), surface  # the band, not a part of it
        assert frictions.max() > high - 0.1 * (high - low), surface
        assert lowest <= heights.min() and heights.max() <= highest, surface
        assert heights.max() - heights.min() >= 0.9 * (highest - lowest), surface


def test_replay_report_and_heldout_lay_the_race_block_on_a_reordered_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay, report  # noqa: PLC0415
    from hexapod.controller import encoding_for  # noqa: PLC0415

    heldout = _heldout()
    race = TERRAINS["race"]
    stored, own = _reordered("race", "bumpmat", "turf", "cardboard")
    run = (replace(stored, morphology=SHORT),
           encoding_for(stored.controller, stored.symmetry).prior())
    for module in (replay, report, heldout):
        monkeypatch.setattr(module, "load_champion", lambda _: run)
    monkeypatch.setattr(heldout, "DURATION", 15.0)
    rolled: list[tuple] = []
    real_rollout = HexapodSim.rollout

    def spy(self: HexapodSim, *args: object, **kwargs: object) -> object:
        rolled.append(_physical(self.terrain, kwargs["scenario"]))
        return real_rollout(self, *args, **kwargs)

    monkeypatch.setattr(HexapodSim, "rollout", spy)

    drawn = replay.random_courses(3, {"race": race})
    expected = _physical(race, drawn["race"])
    assert replay.main(["unused", "--terrains", "race", "--random-course", "3",
                        "--duration", "15"]) == 0
    assert capsys.readouterr().err == ""
    assert report.champion_results(Path("unused"), ["race"], 15.0, scenarios=drawn)["race"]
    assert rolled == [expected, expected]

    rolled.clear()
    courses = heldout.race_scenarios()
    heldout.evaluate(("reordered", "unused", {}, "race", courses[0]))
    assert rolled == [_physical(race, courses[0])]
    # The seed-2026 rows (plain floors, no surface named) are not touched.
    assert evolve_module.on_own_sections(courses[0], TERRAINS["flat"]) is courses[0]
    assert evolve_module.on_own_sections(NOMINAL, own) is NOMINAL


def test_a_random_course_refuses_a_preset_with_other_surfaces(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from hexapod import replay  # noqa: PLC0415

    race = TERRAINS["race"]
    renamed = race.with_sections(tuple(
        replace(section, name="gravel") if section.name == "cardboard" else section
        for section in race.sections
    ))
    with pytest.raises(ValueError, match="gravel"):
        replay.random_courses(3, {"race": renamed})
    monkeypatch.setattr(
        replay, "load_champion",
        lambda _: (EvalSpec(morphology=SHORT, terrains=(renamed,)), np.zeros(1)),
    )
    capsys.readouterr()
    assert replay.main(["unused", "--terrains", "race", "--random-course", "3"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "gravel" in captured.err and captured.out == ""
    # The generic course has no block by surface: other surfaces keep the old
    # index-wise draw, and a plain floor its nominal one.
    generic = TERRAINS["course"]
    other = generic.with_sections(tuple(
        replace(section, name=f"{section.name}2") for section in generic.sections
    ))
    assert replay.random_courses(3, {"course": other})["course"] == random_course(3)
    assert replay.random_courses(3, {"course": generic})["course"] == random_course(3)


# --- T90 --------------------------------------------------------------------


def test_a_race_tied_ramps_ignored_ramp_at_only_has_to_fit_like_on_lab() -> None:
    # A tied ramp's foot is its section's: preflight checks its ramp_at against
    # COURSE_END_M, and neither Terrain nor course_layout may apply the start
    # offset's shorter limit to a number nothing reads (review of S14).
    race, lab = TERRAINS["race"], TERRAINS["lab"]
    flags = ["--randomize-course", "--ramp-at", "47.5", "48.1", "--ramp-run", "0.45", "0.55"]
    args = evolve_module._parse_args(["--terrains", "race", "--course-keep-first", *flags])
    spec = evolve_module._spec_from_args(args, evolve_module.DEFAULT_SPEC)
    config = evolve_module._config_from_args(args, EvolutionConfig(), branching=False,
                                             terrains=spec.terrains)
    preflight(spec, config)
    sim = HexapodSim(SHORT, race)
    for scenario in config.randomization.draw(np.random.default_rng(0), 12):
        assert scenario.ramp_at is not None and scenario.ramp_at > 47.0
        layout = course_layout(race, scenario)
        assert layout.ramp == course_layout(race, replace(scenario, ramp_at=None)).ramp
        sim._apply_course(scenario)
    sim._apply_course(NOMINAL)

    far = Scenario(ramp_at=48.1, ramp_run=0.55, ramp_angle_deg=10.0)
    near = Scenario(ramp_run=0.55, ramp_angle_deg=10.0)
    for terrain in (race, lab):
        assert course_layout(terrain, far).ramp == course_layout(terrain, near).ramp
        moved = replace(terrain, ramp_at=48.1, ramp_run=0.55)
        assert course_layout(moved).ramp == course_layout(replace(terrain, ramp_run=0.55)).ramp
        with pytest.raises(ValueError, match="ramp_at"):  # still inside the course, as on lab
            course_layout(terrain, Scenario(ramp_at=48.5, ramp_run=0.55, ramp_angle_deg=10.0))

    # An absolute foot is a distance from the start line: the shorter limit stays.
    with pytest.raises(ValueError, match="48.85"):
        course_layout(replace(race, ramp_in=""), far)
    with pytest.raises(ValueError, match="48.85"):
        replace(race, ramp_in="", ramp_at=48.1, ramp_run=0.55)
    args = evolve_module._parse_args(
        ["--terrains", "race", "--ramp", "10", "0.5", "1.0", "--course-keep-first", *flags],
    )
    spec = evolve_module._spec_from_args(args, evolve_module.DEFAULT_SPEC)
    config = evolve_module._config_from_args(args, EvolutionConfig(), branching=False,
                                             terrains=spec.terrains)
    with pytest.raises(ValueError, match="48.85"):
        preflight(spec, config)


# --- T91 --------------------------------------------------------------------


def test_a_race_section_height_band_on_the_mat_lifts_the_mat_body() -> None:
    args = evolve_module._parse_args([
        "--terrains", "race", "--randomize-course", "--course-keep-first",
        "--section-height-of", "bumpmat", "0.008", "0.016",
    ])
    spec = evolve_module._spec_from_args(args, evolve_module.DEFAULT_SPEC)
    config = evolve_module._config_from_args(args, EvolutionConfig(), branching=False,
                                             terrains=spec.terrains)
    preflight(spec, config)
    assert config.randomization.course.section_height == ((0.008, 0.016), None, None)
    sim = HexapodSim(SHORT, TERRAINS["race"])
    nominal = float(sim.model.body_pos[sim._mat_body, 2])
    heights = []
    for scenario in config.randomization.draw(np.random.default_rng(1), 12):
        height = scenario.section_heights[0]
        assert 0.008 <= height <= 0.016 and scenario.section_heights[1:] == (None, None)
        heights.append(height)
        sim._apply_course(scenario)
        assert float(sim.model.body_pos[sim._mat_body, 2]) == pytest.approx(height - 0.002)
        assert float(sim.floor_height(np.array([[0.2, 0.1]]))[0]) == pytest.approx(height + 0.009)
    assert len(set(heights)) > 1
    sim._apply_course(NOMINAL)
    assert float(sim.model.body_pos[sim._mat_body, 2]) == nominal
