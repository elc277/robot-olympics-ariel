"""Course model, part 1: ``Terrain`` fields, serialisation, the ``course``
preset and the pure course geometry (experiments/course_design.md, 2-3, 7).

T7-T10 from the design's test list (T11, the floor-priority test over
every preset, lives in tests/test_simulation.py), then the simulator tests
T12-T19 and T25 (``HexapodSim`` on a course: exact floor height against
``mj_ray``, spawn and edge rule, seam contacts, the carpet step and the ramp
boxes as real collision surfaces, clearance on the slope, foot switches on
every floor geom, the rollout cost and the lane) and T20-T24 (task 4:
the ``Scenario`` course fields, written by ``HexapodSim._apply_course``
for one rollout and restored bit-exactly, the permutation and bands, the
uniform override and the foot-pad fold-in, the race clock on the ramp),
with two CLI checks that a course trains randomised and replays with
``--friction``. The extra tests after T9 pin the pure helpers
(``course_layout``, ``course_spawn_height``, the rollout cap) that those
tasks build on; their ``_scenario`` stand-in pins that ``course_layout``
reads plain attributes, so any ``Scenario``-like object resolves alike.

T43 (experiments/surface_design.md 5.1 / 8, task S0) pins the generic
``course`` preset and the floor geoms of its world as literals: the real
course is a separate preset, so neither may change. T44, T46 and T47 (task
S1) cover that real course: the surface presets and ``lab``, the new
``Terrain`` fields and their serialisation, the windowed bump envelope, the
tied ramp and the plateau in the pure geometry, and the pure patch geometry
of the bumpy mat. T48 (task S2) covers the world built from it: the mat as
one movable static body of strip boxes and mesh hulls, and the plateau box
built only for a nominal ``ramp_top``, with the slabs and the three ramp
boxes written by name. T49-T54 (task S3) cover the simulator on it: the mat
geoms as floor for the foot switches, the windowed envelope against the
rays, the clearance to the apex plane, the per-rollout writes of the mat
body's pose, contact rows and softness, the tied ramp and the spawn under a
permutation, their bit-exact restore, and the friction overrides on the mat.
T61 (task S6) is the cost benchmark of the real course: a 15 s tripod rollout
of the race body on ``lab`` against the plane, on the nominal course and with
the mat under the robot from the start (``slow``, like T19). The S12 section
(task S12, design 4.4) pins the mat softness calibration: the
``bump_contact_params`` table and the design's probe rebuilt in the real lab
world (a 10 cm brick corner loaded to 12 N on a large bump).

The race course (surface_design.md S14: T63-T74, T88) closes the file.
"""

import hashlib
import itertools
import json
import math
import pickle
import time
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

import hexapod.simulation as simulation
from hexapod import evolve as evolve_module
from hexapod import replay
from hexapod.controller import GaitEncoding, OscillatorController, encoding_for, make_controller
from hexapod.evolve import EvalSpec, EvolutionConfig, Randomization, evolve, preflight
from hexapod.morphology import NUM_JOINTS, HexapodConfig
from hexapod.simulation import (
    FAILURE_FITNESS,
    MIN_EVAL_SECONDS,
    NOMINAL,
    HexapodSim,
    RolloutResult,
    Scenario,
    SimConfig,
    check_duration,
)
from hexapod.terrain import (
    BUMP_BODY,
    BUMP_PATTERNS,
    COURSE_AHEAD_M,
    COURSE_BEHIND_M,
    COURSE_BUMP_WIDTH_M,
    COURSE_MAX_SPEED,
    COURSE_SLAB_M,
    COURSE_WIDTH_M,
    MAX_PILE_M,
    MAX_RAMP_TOP_M,
    RAMP_GEOMS,
    RAMP_PARK_Z,
    RAMP_SLAB_M,
    RAMP_TOP_GEOM,
    TERRAIN_EDGE_MARGIN,
    TERRAINS,
    BumpPatch,
    BumpPattern,
    CourseLayout,
    Surface,
    Terrain,
    build_world,
    bump_geom_ids,
    bump_patch_geometry,
    bump_vertices,
    course_floor_height,
    course_layout,
    course_spawn_height,
    floor_geom_id,
    floor_geom_ids,
    layout_spawn_height,
    max_rollout_seconds,
    ramp_boxes,
    ramp_top_box,
    spawn_height,
)

OLD_TERRAIN_KEYS = (
    "name", "friction", "torsional", "rolling", "condim", "relief", "feature_size", "seed",
)
PLAIN_PRESETS = ("flat", "linoleum", "carpet", "rugged_carpet")
# config.json entry of the design's example (3.5): nominal course, 3 mm
# carpet step, 10 deg ramp with the default 0.4 m run at 1.2 m.
DESIGN_EXAMPLE = {
    "name": "course", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001, "condim": 3,
    "relief": 0.0, "feature_size": 0.4, "seed": 0,
    "sections": [
        {"name": "linoleum", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001,
         "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
        {"name": "carpet", "friction": 0.9, "torsional": 0.02, "rolling": 0.0001,
         "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0, "height": 0.003},
        {"name": "flat", "friction": 1.0, "torsional": 0.005, "rolling": 0.0001,
         "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
    ],
    "ramp_angle_deg": 10.0, "ramp_run": 0.4, "ramp_at": 1.2,
}


def _scenario(**fields: object) -> SimpleNamespace:
    """A ``Scenario``-like object with the course fields of design 3.2: the
    pure helpers read attributes only, so ``Scenario`` resolves the same."""
    base: dict[str, object] = {
        "friction_scale": 1.0, "course_order": (), "course_friction": (),
        "course_torsional": (), "ramp_angle_deg": None, "ramp_run": None, "ramp_at": None,
    }
    base.update(fields)
    return SimpleNamespace(**base)


def _stepped_course(**course_fields: object) -> Terrain:
    """(linoleum, carpet 3 mm high, flat) with the given course settings."""
    carpet = replace(TERRAINS["carpet"], height=0.003)
    return Terrain.as_course(
        "course", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]), **course_fields,
    )


def _z(layout: object, ys: object, x: float = 0.0) -> np.ndarray:
    ys = np.asarray(ys, dtype=float)
    return course_floor_height(layout, np.column_stack([np.full(ys.shape, x), ys]))


# --- T7 ---------------------------------------------------------------------


def test_course_preset_and_terrain_validation() -> None:
    course = TERRAINS["course"]
    assert course.is_course
    assert [s.name for s in course.sections] == ["linoleum", "carpet", "flat"]
    assert course.sections == (TERRAINS["linoleum"], TERRAINS["carpet"], TERRAINS["flat"])
    assert course.section_length == 1.0
    assert course.friction == course.sections[0].friction
    assert (course.torsional, course.rolling, course.condim) == (
        course.sections[0].torsional, course.sections[0].rolling, course.sections[0].condim,
    )
    assert (course.relief, course.height, course.ramp_angle_deg) == (0.0, 0.0, 0.0)
    assert (course.ramp_run, course.ramp_at) == (0.4, 1.0)

    sections = course.sections
    with pytest.raises(ValueError, match="height"):
        Terrain("carpet", height=0.02)
    with pytest.raises(ValueError, match="height"):
        Terrain("carpet", height=-0.001)
    with pytest.raises(ValueError, match="ramp_angle_deg"):
        Terrain.as_course("c", sections, ramp_angle_deg=31)
    with pytest.raises(ValueError, match="ramp_angle_deg"):
        Terrain.as_course("c", sections, ramp_angle_deg=-1)
    with pytest.raises(ValueError, match="ramp_at"):
        Terrain.as_course("c", sections, ramp_at=0.5)
    with pytest.raises(ValueError, match="ramp_at"):
        Terrain.as_course("c", sections, ramp_at=48.5, ramp_run=0.5)  # ends past 49.25 m
    assert Terrain.as_course("c", sections, ramp_at=48.25, ramp_run=0.5).ramp_at == 48.25
    with pytest.raises(ValueError, match="ramp_run"):
        Terrain.as_course("c", sections, ramp_run=0.01)
    with pytest.raises(ValueError, match="section_length"):
        Terrain.as_course("c", sections, section_length=0.1)
    with pytest.raises(ValueError, match="sections"):
        Terrain.as_course("c", (TERRAINS["linoleum"], TERRAINS["carpet"], TERRAINS["linoleum"]))
    with pytest.raises(ValueError, match="relief"):
        Terrain.as_course("c", (TERRAINS["linoleum"], TERRAINS["rugged_carpet"]))
    with pytest.raises(ValueError, match="relief"):
        Terrain.as_course("c", sections, relief=0.03)
    with pytest.raises(ValueError, match="sections"):
        Terrain.as_course("c", (course, TERRAINS["flat"]))  # a course inside a course
    with pytest.raises(ValueError, match="sections"):
        Terrain.as_course("c", ())
    with pytest.raises(ValueError, match="friction"):
        replace(course, friction=0.5)
    with pytest.raises(ValueError, match="condim"):
        replace(course, condim=4)
    for bad in (True, float("nan"), float("inf"), "0.003"):
        with pytest.raises(ValueError, match="height"):
            Terrain("carpet", height=bad)

    # Every other preset is exactly what it was.
    assert sorted(TERRAINS) == [
        "bumpmat", "cardboard", "carpet", "course", "flat", "lab", "linoleum", "race",
        "rugged_carpet", "turf",
    ]
    assert TERRAINS["flat"] == Terrain("flat")
    assert TERRAINS["linoleum"] == Terrain("linoleum", friction=0.4)
    assert TERRAINS["carpet"] == Terrain("carpet", friction=0.9, torsional=0.02, condim=4)
    assert TERRAINS["rugged_carpet"] == Terrain(
        "rugged_carpet", friction=0.9, torsional=0.02, condim=4, relief=0.03,
    )
    for name in PLAIN_PRESETS:
        preset = TERRAINS[name]
        assert not preset.is_course
        assert preset.sections == ()
        assert (preset.height, preset.ramp_angle_deg, preset.section_length) == (0.0, 0.0, 1.0)


# --- T8 ---------------------------------------------------------------------


def test_terrain_json_round_trip_with_sections() -> None:
    course = _stepped_course(ramp_angle_deg=10.0, ramp_at=1.2)
    assert Terrain.from_dict(json.loads(json.dumps(course.to_dict()))) == course
    assert course.to_dict() == DESIGN_EXAMPLE
    assert Terrain.from_dict(DESIGN_EXAMPLE) == course
    assert Terrain.from_dict(json.loads(json.dumps(DESIGN_EXAMPLE))) == course
    # JSON lists of dicts become tuples of Terrains, so the course stays hashable.
    assert isinstance(Terrain.from_dict(DESIGN_EXAMPLE).sections, tuple)
    assert hash(Terrain.from_dict(DESIGN_EXAMPLE)) == hash(course)

    for name in PLAIN_PRESETS:
        assert tuple(TERRAINS[name].to_dict()) == OLD_TERRAIN_KEYS
    carpet_section = course.to_dict()["sections"][1]
    assert tuple(carpet_section) == (*OLD_TERRAIN_KEYS, "height")
    assert carpet_section["height"] == 0.003
    # The nominal preset: the 8 old keys plus its sections; a ramp adds its keys.
    assert tuple(TERRAINS["course"].to_dict()) == (*OLD_TERRAIN_KEYS, "sections")
    assert tuple(course.to_dict()) == (
        *OLD_TERRAIN_KEYS, "sections", "ramp_angle_deg", "ramp_run", "ramp_at",
    )
    nominal = TERRAINS["course"]
    assert Terrain.from_dict(json.loads(json.dumps(nominal.to_dict()))) == nominal

    old = {"name": "linoleum", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001,
           "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0}
    assert Terrain.from_dict(old) == TERRAINS["linoleum"]
    with pytest.raises(TypeError):
        Terrain.from_dict({**old, "bumpiness": 1.0})
    with pytest.raises(ValueError, match="height"):
        Terrain.from_dict({**DESIGN_EXAMPLE, "sections": [
            {**DESIGN_EXAMPLE["sections"][0], "height": 0.02}, *DESIGN_EXAMPLE["sections"][1:],
        ]})


# --- T9 ---------------------------------------------------------------------


def test_course_floor_height_profile() -> None:
    course = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3)
    tan_a = math.tan(math.radians(10.0))
    nominal = course_layout(course)
    assert nominal.order == (0, 1, 2)
    assert nominal.section_length == 1.0
    assert nominal.ramp == (10.0, 0.4, 1.3)
    assert nominal.base_height == 0.003  # the foot sits in slot 1, the carpet

    # Flats: height[order[slot]] for y >= 0, slot 0's height behind the start.
    ys = [-10.0, -0.5, 0.0, 0.5, 0.999, 1.0, 1.2, 2.5, 2.999, 3.0, 3.5, 4.5, 5.5, 6.5, 40.0]
    expected = [0, 0, 0, 0, 0, 0.003, 0.003, 0, 0, 0, 0, 0.003, 0, 0, 0.003]
    np.testing.assert_array_equal(_z(nominal, ys), expected)

    # The ramp rises with tan a from ramp_at on top of the foot slot's height,
    # peaks at ramp_at + run with run tan a and returns at ramp_at + 2 run.
    u = np.array([0.0, 0.1, 0.25, 0.4])
    np.testing.assert_allclose(_z(nominal, 1.3 + u), 0.003 + u * tan_a, atol=1e-12)
    np.testing.assert_allclose(_z(nominal, 1.7 + u), 0.003 + (0.4 - u) * tan_a, atol=1e-12)
    assert _z(nominal, [1.7])[0] == pytest.approx(0.003 + 0.4 * tan_a, abs=1e-12)
    assert _z(nominal, [2.1])[0] == pytest.approx(0.003, abs=1e-12)
    assert _z(nominal, [1.3 - 1e-9])[0] == 0.003
    # The ramp rests on its foot slot's carpet and ends 3 mm above slot 2's flat.
    assert _z(nominal, [2.1 + 1e-9])[0] == 0.0
    assert _z(nominal, [2.0])[0] == pytest.approx(0.003 + 0.1 * tan_a, abs=1e-12)
    band = np.linspace(1.3, 2.1, 801)
    assert np.all(_z(nominal, band) >= 0.003)
    assert _z(nominal, [1.7])[0] != _z(nominal, [4.7])[0]  # the ramp appears once

    # Periodic with period n L beyond the ramp, independent of x.
    beyond = np.arange(22, 120) / 10 + 0.05
    np.testing.assert_array_equal(_z(nominal, beyond), _z(nominal, beyond + 3.0))
    everywhere = np.linspace(-3, 12, 1501)
    for x in (-1.5, 1.7, 19.9, -19.9):
        np.testing.assert_array_equal(_z(nominal, everywhere, x), _z(nominal, everywhere))
    assert _z(nominal, everywhere).shape == (1501,)

    # A permutation moves the heights with the surfaces, including slot 0 and
    # the ramp's base height.
    raised = course_layout(course, _scenario(course_order=(1, 0, 2)))
    assert raised.base_height == 0.0  # slot 1 is now linoleum
    np.testing.assert_array_equal(
        _z(raised, [-5.0, -0.1, 0.5, 1.1, 2.5, 3.5, 4.5]), [0.003, 0.003, 0.003, 0, 0, 0.003, 0],
    )
    assert _z(raised, [1.7])[0] == pytest.approx(0.4 * tan_a, abs=1e-12)

    # Where a 3 mm carpet starts just after the foot, it covers the first
    # 0.003 / tan a of the slope: the height is the max of section and ramp.
    covering = course_layout(course, _scenario(course_order=(2, 0, 1), ramp_at=1.99))
    assert covering.ramp == (10.0, 0.4, 1.99)
    assert covering.base_height == 0.0  # foot in slot 1 = linoleum; carpet from y = 2
    covered_until = 1.99 + 0.003 / tan_a
    assert _z(covering, [1.995])[0] == pytest.approx(0.005 * tan_a, abs=1e-12)
    np.testing.assert_array_equal(_z(covering, [2.0, 2.005, covered_until - 1e-6]), 0.003)
    assert _z(covering, [covered_until + 1e-6])[0] > 0.003
    assert _z(covering, [2.5])[0] == pytest.approx((2.79 - 2.5) * tan_a, abs=1e-12)
    np.testing.assert_array_equal(_z(covering, [2.78, 2.79, 2.9]), 0.003)
    sections_only = course_layout(course, _scenario(course_order=(2, 0, 1), ramp_angle_deg=0.0))
    assert sections_only.ramp is None
    fine = np.linspace(-1, 4, 5001)
    ramp_only = np.full(fine.shape, -np.inf)
    rise = (fine >= 1.99) & (fine <= 2.39)
    fall = (fine > 2.39) & (fine <= 2.79)
    ramp_only[rise] = (fine[rise] - 1.99) * tan_a
    ramp_only[fall] = (2.79 - fine[fall]) * tan_a
    np.testing.assert_allclose(
        _z(covering, fine), np.maximum(_z(sections_only, fine), ramp_only), atol=1e-12,
    )

    # Parked ramp boxes.
    for box in ramp_boxes(0.0, 0.4, 1.3, 0.003):
        np.testing.assert_array_equal(box.pos, [0.0, 0.0, RAMP_PARK_Z])
        np.testing.assert_array_equal(box.quat, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(box.size, [COURSE_WIDTH_M / 2, 0.25, RAMP_SLAB_M / 2])


def test_ramp_boxes_match_the_profile() -> None:
    angle, run, at, base = 15.0, 0.4, 1.0, 0.003
    a = math.radians(angle)
    up, down = ramp_boxes(angle, run, at, base)
    half_t = RAMP_SLAB_M / 2
    for box, sign in ((up, 1.0), (down, -1.0)):
        np.testing.assert_allclose(box.size, [COURSE_WIDTH_M / 2, run / (2 * math.cos(a)), half_t])
        np.testing.assert_allclose(box.quat, [math.cos(a / 2), sign * math.sin(a / 2), 0.0, 0.0])
        normal = np.array([0.0, -sign * math.sin(a), math.cos(a)])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, box.quat)
        np.testing.assert_allclose(rotation.reshape(3, 3) @ [0, 0, 1], normal, atol=1e-15)
        centre = box.pos + normal * half_t
        np.testing.assert_allclose(centre, [0.0, at + (1.0 if sign > 0 else 3.0) * run / 2,
                                            base + run / 2 * math.tan(a)])
        corners = [
            box.pos + rotation.reshape(3, 3) @ (box.size * np.array([0.0, sy, 1.0]))
            for sy in (-1.0, 1.0)
        ]
        foot, crest = (corners if sign > 0 else corners[::-1])
        np.testing.assert_allclose(
            foot, [0.0, at if sign > 0 else at + 2 * run, base], atol=1e-15,
        )
        np.testing.assert_allclose(crest, [0.0, at + run, base + run * math.tan(a)], atol=1e-15)
    # The up box's lower foot corner lies ahead of the foot and below the surface.
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, up.quat)
    low = up.pos + rotation.reshape(3, 3) @ (up.size * np.array([0.0, -1.0, -1.0]))
    np.testing.assert_allclose(
        low, [0.0, at + RAMP_SLAB_M * math.sin(a), base - RAMP_SLAB_M * math.cos(a)], atol=1e-15,
    )
    with pytest.raises(ValueError, match="ramp"):
        ramp_boxes(-5.0, run, at, base)


# --- pure helpers the simulator tasks build on --------------------------------


def test_course_layout_resolves_the_scenario() -> None:
    course = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3)
    nominal = course_layout(course)
    assert course_layout(course, _scenario()) == nominal
    assert course_layout(course, None) == nominal
    assert [tuple(s) for s in nominal.surfaces] == [
        (0.4, 0.005, 0.0001, 3, 0.0, 0.0, 0.0), (0.9, 0.02, 0.0001, 4, 0.003, 0.003, 0.0),
        (1.0, 0.005, 0.0001, 3, 0.0, 0.0, 0.0),
    ]
    assert nominal.surfaces[1].condim == 4
    assert nominal.surfaces[1].friction == 0.9

    # Bands replace the scale per surface index; the pad scale folds into all.
    full = course_layout(
        course,
        _scenario(course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7),
                  course_torsional=(0.05, 0.01, 0.02), friction_scale=0.8,
                  ramp_angle_deg=7.0, ramp_at=1.6),
        foot_scale=0.5,
    )
    assert full.order == (2, 0, 1)
    assert [s.friction for s in full.surfaces] == pytest.approx([0.15, 0.6, 0.35])
    assert [s.torsional for s in full.surfaces] == [0.05, 0.01, 0.02]
    assert [s.condim for s in full.surfaces] == [3, 4, 3]
    assert [s.height for s in full.surfaces] == [0.0, 0.003, 0.0]
    assert full.ramp == (7.0, 0.4, 1.6)  # run from the terrain, the rest from the scenario
    assert full.base_height == 0.0  # slot 1 holds surface 0 (linoleum)
    assert course_layout(
        course,
        Scenario(course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7),
                 course_torsional=(0.05, 0.01, 0.02), friction_scale=0.8,
                 ramp_angle_deg=7.0, ramp_at=1.6),
        foot_scale=0.5,
    ) == full

    scaled = course_layout(course, _scenario(friction_scale=0.8), foot_scale=0.5)
    assert [s.friction for s in scaled.surfaces] == pytest.approx([0.16, 0.36, 0.4])
    assert [s.torsional for s in scaled.surfaces] == [0.005, 0.02, 0.005]
    overridden = course_layout(course, friction_override=0.5, foot_scale=0.5)
    assert [s.friction for s in overridden.surfaces] == pytest.approx([0.25, 0.25, 0.25])
    assert [s.condim for s in overridden.surfaces] == [3, 4, 3]
    assert course_layout(course, _scenario(ramp_angle_deg=0.0)).ramp is None
    assert course_layout(course, _scenario(ramp_run=0.3, ramp_at=2.0)).ramp == (10.0, 0.3, 2.0)

    with pytest.raises(ValueError, match="permutation"):
        course_layout(course, _scenario(course_order=(0, 0, 1)))
    with pytest.raises(ValueError, match="permutation"):
        course_layout(course, _scenario(course_order=(0, 1)))
    with pytest.raises(ValueError, match="permutation"):
        course_layout(course, _scenario(course_order=(0, 1, 2, 3)))
    with pytest.raises(ValueError, match="course_friction"):
        course_layout(course, _scenario(course_friction=(0.3, 1.2)))
    with pytest.raises(ValueError, match="course_torsional"):
        course_layout(course, _scenario(course_torsional=(0.01,) * 4))
    with pytest.raises(ValueError, match="ramp_at"):
        course_layout(course, _scenario(ramp_at=0.5))
    with pytest.raises(ValueError, match="ramp_angle_deg"):
        course_layout(course, _scenario(ramp_angle_deg=45.0))
    with pytest.raises(ValueError, match="course"):
        course_layout(TERRAINS["flat"])


def test_course_spawn_height_is_the_highest_point_near_the_start() -> None:
    assert course_spawn_height(TERRAINS["course"], 1.0) == 0.0
    stepped = _stepped_course()  # carpet 3 mm high in slot 1, no ramp
    assert course_spawn_height(stepped, 1.0) == 0.003  # slot 1 starts at y = 1 m
    assert course_spawn_height(stepped, 0.5) == 0.0
    first = Terrain.as_course(
        "c", (replace(TERRAINS["carpet"], height=0.004), TERRAINS["linoleum"], TERRAINS["flat"]),
    )
    assert course_spawn_height(first, 1.0) == 0.004
    assert course_spawn_height(first, 0.5) == 0.004
    ramped = _stepped_course(ramp_angle_deg=15.0, ramp_run=0.4, ramp_at=1.0)
    assert course_spawn_height(ramped, 1.0) == 0.003  # the foot is at the edge of the patch
    tan_15 = math.tan(math.radians(15))
    assert course_spawn_height(ramped, 1.2) == pytest.approx(0.003 + 0.2 * tan_15)
    assert course_spawn_height(ramped, 3.0) == pytest.approx(0.003 + 0.4 * tan_15)


def test_course_rollout_cap() -> None:
    course = TERRAINS["course"]
    assert max_rollout_seconds(course) == pytest.approx(49.25 / 1.5)
    assert max_rollout_seconds(course) == pytest.approx(
        (min(COURSE_BEHIND_M, COURSE_AHEAD_M) - TERRAIN_EDGE_MARGIN) / COURSE_MAX_SPEED,
    )
    check_duration(30.0, (course,))
    with pytest.raises(ValueError, match="at most"):
        check_duration(40.0, (course,))
    assert max_rollout_seconds(TERRAINS["flat"]) == math.inf
    assert max_rollout_seconds(TERRAINS["rugged_carpet"]) == pytest.approx(38.5)


# --- T10 --------------------------------------------------------------------


def _surface_of(model: mujoco.MjModel, geom: int) -> tuple[tuple[float, ...], int]:
    return tuple(model.geom_friction[geom]), int(model.geom_condim[geom])


def _expected_surface(section: Terrain) -> tuple[tuple[float, ...], int]:
    return (section.friction, section.torsional, section.rolling), section.condim


def test_course_world_geometry() -> None:
    course = TERRAINS["course"]
    sim = HexapodSim(terrain=course)
    model = sim.model
    assert model.nhfield == 0
    ids = floor_geom_ids(model)
    assert ids.shape == (53,)
    assert [model.geom(int(g)).name for g in ids] == [
        "floor", *(f"floor_{k}" for k in range(50)), *RAMP_GEOMS,
    ]
    assert ids[0] == floor_geom_id(model)
    assert np.all(model.geom_priority[ids] == 1)
    assert np.all(np.delete(model.geom_priority, ids) == 0)  # the robot's geoms
    assert np.all(model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX)
    # One box geom per static body (a child of the world without joints):
    # the configuration whose runtime mutation was verified.
    bodies = model.geom_bodyid[ids]
    assert len(set(bodies.tolist())) == len(ids)
    assert np.all(model.body_geomnum[bodies] == 1)
    assert np.all(model.body_jntnum[bodies] == 0)
    assert np.all(model.body_parentid[bodies] == 0)
    assert np.all(model.body_dofnum[bodies] == 0)

    half_width, half_slab = COURSE_WIDTH_M / 2, COURSE_SLAB_M / 2
    # The back pad: ARIEL's plane became one box covering y in [-50, 0]
    # carrying slot 0's surface, its top at z = 0.
    pad = int(ids[0])
    np.testing.assert_array_equal(
        model.geom_size[pad], [half_width, COURSE_BEHIND_M / 2, half_slab],
    )
    np.testing.assert_array_equal(model.geom_pos[pad], [0.0, -COURSE_BEHIND_M / 2, -half_slab])
    assert _surface_of(model, pad) == _expected_surface(course.sections[0])
    assert model.geom_friction[pad, 0] == course.friction == 0.4

    # Section boxes: 50 x 1 m along +y from the start line, slot k carrying
    # surface k mod 3 (carpet: condim 4, torsional 0.02), tops at z = 0.
    for k in range(50):
        geom = int(ids[1 + k])
        surface = course.sections[k % 3]
        np.testing.assert_array_equal(model.geom_size[geom], [half_width, 0.5, half_slab])
        np.testing.assert_array_equal(model.geom_pos[geom], [0.0, k + 0.5, -half_slab])
        assert _surface_of(model, geom) == _expected_surface(surface), k
        assert model.geom_pos[geom, 2] + model.geom_size[geom, 2] == surface.height == 0.0
    carpet_boxes = [int(ids[1 + k]) for k in range(1, 50, 3)]
    assert np.all(model.geom_condim[carpet_boxes] == 4)
    np.testing.assert_array_equal(model.geom_friction[carpet_boxes, 1], 0.02)
    np.testing.assert_array_equal(model.geom_friction[carpet_boxes, 0], 0.9)
    others = [int(ids[1 + k]) for k in range(50) if k % 3 != 1]
    assert np.all(model.geom_condim[others] == 3)

    # The ramp boxes are parked under the floor, unrotated, carrying the
    # surface of the slot that holds the nominal foot (1 m: slot 1, carpet),
    # and rotatable at runtime (geom_sameframe 0).
    for geom in ids[-2:]:
        geom = int(geom)
        np.testing.assert_array_equal(model.geom_pos[geom], [0.0, 0.0, RAMP_PARK_Z])
        np.testing.assert_array_equal(model.geom_quat[geom], [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(model.geom_size[geom], [half_width, 0.25, RAMP_SLAB_M / 2])
        assert model.geom_sameframe[geom] == 0
        assert _surface_of(model, geom) == _expected_surface(TERRAINS["carpet"])
    assert np.all(model.geom_sameframe[ids[:-2]] != 0)  # the others keep the compiled value

    # Every other preset keeps one floor geom (the lab and race courses have 53 too).
    for name, terrain in TERRAINS.items():
        if name in ("course", "lab", "race"):
            continue
        other = HexapodSim(terrain=terrain).model
        other_ids = floor_geom_ids(other)
        assert other_ids.shape == (1,)
        assert other_ids[0] == floor_geom_id(other)


def test_course_world_box_tops_follow_the_section_heights() -> None:
    # A 3 mm carpet in slot 1 raises every carpet box by 3 mm (its top is
    # at the section height); the back pad and the other boxes stay at 0.
    model = HexapodSim(terrain=_stepped_course()).model
    ids = floor_geom_ids(model)
    tops = model.geom_pos[ids, 2] + model.geom_size[ids, 2]
    expected = [0.0, *(0.003 if k % 3 == 1 else 0.0 for k in range(50))]
    np.testing.assert_allclose(tops[:-2], expected, atol=1e-12)  # height - 0.05 + 0.05
    np.testing.assert_array_equal(model.geom_pos[ids[1:-2], 2], [h - 0.05 for h in expected[1:]])
    np.testing.assert_array_equal(model.geom_pos[ids[-2:], 2], RAMP_PARK_Z)
    # A raised first section lifts the back pad with it (slot 0's surface).
    first = Terrain.as_course(
        "c", (replace(TERRAINS["carpet"], height=0.004), TERRAINS["linoleum"], TERRAINS["flat"]),
    )
    raised = HexapodSim(terrain=first).model
    raised_ids = floor_geom_ids(raised)
    assert raised.geom_pos[raised_ids[0], 2] == 0.004 - 0.05
    assert raised.geom_condim[raised_ids[0]] == 4
    # Section length sets the box count and size: 2 m sections give 25 boxes.
    long = HexapodSim(terrain=_stepped_course(section_length=2.0)).model
    long_ids = floor_geom_ids(long)
    assert long_ids.shape == (1 + 25 + 2,)
    np.testing.assert_array_equal(long.geom_size[long_ids[1:-2], 1], 1.0)
    np.testing.assert_array_equal(long.geom_pos[long_ids[1:-2], 1], np.arange(25) * 2.0 + 1.0)
    np.testing.assert_array_equal(
        long.geom_pos[long_ids[1:-2], 2], [(0.003 if k % 3 == 1 else 0.0) - 0.05 for k in range(25)],
    )


def test_course_world_places_a_nominal_ramp() -> None:
    # A terrain with a ramp builds the ramp boxes at their nominal pose
    # (course_design.md 2.2 / 2.3) on the surface of the slot under the foot.
    course = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3)
    model = HexapodSim(terrain=course).model
    ids = floor_geom_ids(model)
    up, down = ramp_boxes(10.0, 0.4, 1.3, 0.003)
    for geom, box in zip(ids[-2:], (up, down)):
        geom = int(geom)
        np.testing.assert_allclose(model.geom_pos[geom], box.pos, atol=1e-15)
        np.testing.assert_allclose(model.geom_quat[geom], box.quat, atol=1e-15)
        np.testing.assert_allclose(model.geom_size[geom], box.size, atol=1e-15)
        assert model.geom_sameframe[geom] == 0
        assert _surface_of(model, geom) == _expected_surface(course.sections[1])
        assert model.geom_priority[geom] == 1
        # The compiled bounding data matches the size (what a resize rewrites).
        assert model.geom_rbound[geom] == pytest.approx(float(np.linalg.norm(box.size)))
        np.testing.assert_allclose(model.geom_aabb[geom], [0.0, 0.0, 0.0, *box.size])
    # A ramp whose foot sits in slot 2 (flat, 10 deg at 2.5 m) carries flat's surface.
    flat_foot = HexapodSim(terrain=_stepped_course(ramp_angle_deg=10.0, ramp_at=2.5)).model
    for geom in floor_geom_ids(flat_foot)[-2:]:
        assert _surface_of(flat_foot, int(geom)) == _expected_surface(TERRAINS["flat"])


def test_spawn_height_uses_the_course_profile() -> None:
    world = build_world(TERRAINS["course"])
    assert spawn_height(world, terrain=TERRAINS["course"]) == 0.0
    assert spawn_height(world) == 0.0  # the old call still works on a course world
    stepped = _stepped_course()
    assert spawn_height(build_world(stepped), terrain=stepped) == 0.003
    assert spawn_height(build_world(stepped), 0.5, terrain=stepped) == 0.0
    first = Terrain.as_course(
        "c", (replace(TERRAINS["carpet"], height=0.004), TERRAINS["linoleum"], TERRAINS["flat"]),
    )
    assert spawn_height(build_world(first), terrain=first) == 0.004
    assert spawn_height(build_world(first), terrain=first) == course_spawn_height(first, 1.0)
    # Single floors: the terrain keyword changes nothing.
    flat = build_world(TERRAINS["flat"])
    assert spawn_height(flat, terrain=TERRAINS["flat"]) == spawn_height(flat) == 0.0
    rugged = build_world(TERRAINS["rugged_carpet"])
    assert spawn_height(rugged, terrain=TERRAINS["rugged_carpet"]) == spawn_height(rugged) > 0.0
    # The sim spawns the robot above the raised first section: the lowest
    # robot corner is ARIEL's 1 cm above the surface, as on a flat floor.
    sim = HexapodSim(terrain=first)
    mujoco.mj_forward(sim.model, sim.data)
    flat_sim = HexapodSim()
    mujoco.mj_forward(flat_sim.model, flat_sim.data)
    assert sim.model.qpos0[2] - flat_sim.model.qpos0[2] == pytest.approx(0.004, abs=1e-12)


@pytest.mark.parametrize("name", sorted(set(TERRAINS) - {"course", "lab", "race"}))
def test_floor_geom_ids_on_single_floor_presets(name: str) -> None:
    sim = HexapodSim(terrain=TERRAINS[name])
    ids = floor_geom_ids(sim.model)
    assert isinstance(ids, np.ndarray)
    assert ids.shape == (1,)
    assert ids[0] == floor_geom_id(sim.model)
    assert sim.model.geom(int(ids[0])).name == "floor"


def test_floor_geom_ids_needs_a_floor() -> None:
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><geom name='floor_3' type='box' size='1 1 1'/>"
        "<geom name='ramp_up' type='box' size='1 1 1'/></worldbody></mujoco>",
    )
    with pytest.raises(ValueError, match="floor"):
        floor_geom_ids(model)
    with pytest.raises(ValueError, match="floor"):
        floor_geom_id(model)


# --- T43 --------------------------------------------------------------------


# experiments/surface_design.md 5.1: ``TERRAINS["course"]`` is the generic
# placeholder course of 17-29 Oct that ``runs/course-fl`` and
# ``runs/course-legs`` were evolved on (their config.json / best.json hold
# this dict); the real course is a separate preset. The dict and the floor
# geoms of its world are literals here, not derived from the code's
# constants, so the real-surface presets, the bump-mat body and the plateau
# box cannot change them unnoticed.
COURSE_PRESET_DICT = {
    "name": "course", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001, "condim": 3,
    "relief": 0.0, "feature_size": 0.4, "seed": 0,
    "sections": [
        {"name": "linoleum", "friction": 0.4, "torsional": 0.005, "rolling": 0.0001,
         "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
        {"name": "carpet", "friction": 0.9, "torsional": 0.02, "rolling": 0.0001,
         "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0},
        {"name": "flat", "friction": 1.0, "torsional": 0.005, "rolling": 0.0001,
         "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0},
    ],
}
COURSE_FLOOR_GEOM_NAMES = (
    "floor",
    "floor_0", "floor_1", "floor_2", "floor_3", "floor_4", "floor_5", "floor_6", "floor_7",
    "floor_8", "floor_9", "floor_10", "floor_11", "floor_12", "floor_13", "floor_14", "floor_15",
    "floor_16", "floor_17", "floor_18", "floor_19", "floor_20", "floor_21", "floor_22", "floor_23",
    "floor_24", "floor_25", "floor_26", "floor_27", "floor_28", "floor_29", "floor_30", "floor_31",
    "floor_32", "floor_33", "floor_34", "floor_35", "floor_36", "floor_37", "floor_38", "floor_39",
    "floor_40", "floor_41", "floor_42", "floor_43", "floor_44", "floor_45", "floor_46", "floor_47",
    "floor_48", "floor_49",
    "ramp_up", "ramp_down",
)


def test_generic_course_preset_and_floor_geoms_are_pinned() -> None:
    course = TERRAINS["course"]
    # Values and key order (config.json of the stored runs is byte-identical).
    assert course.to_dict() == COURSE_PRESET_DICT
    assert json.dumps(course.to_dict()) == json.dumps(COURSE_PRESET_DICT)
    assert Terrain.from_dict(json.loads(json.dumps(COURSE_PRESET_DICT))) == course

    model = HexapodSim(terrain=course).model
    ids = floor_geom_ids(model)
    assert len(COURSE_FLOOR_GEOM_NAMES) == 53
    assert [model.geom(int(g)).name for g in ids] == list(COURSE_FLOOR_GEOM_NAMES)
    # The floor geoms are the world's only static bodies (one geom each,
    # named like it): no bump-mat body, no plateau box on the generic course.
    static = [
        b for b in range(1, model.nbody)
        if model.body_parentid[b] == 0 and model.body_jntnum[b] == 0
    ]
    assert [model.body(b).name for b in static] == list(COURSE_FLOOR_GEOM_NAMES)
    assert model.geom_bodyid[ids].tolist() == static
    # Body and geom numbering of the default body on the generic course (no
    # heightfield, no mesh assets).
    assert (model.nbody, model.ngeom, model.nhfield, model.nmesh) == (100, 86, 0, 0)


# --- T44, T46, T47 (experiments/surface_design.md 8, task S1) -----------------

# The real course of 28/29 Oct (surface_design.md 2.1, 2.2, 4.2): three plain
# surface presets with the literature nominals, the course ``lab`` of them
# (the 10 deg ramp tied to the turf, the bumpy mat's one tile pattern on
# section 2) and the pattern's numbers. They are literals here, not derived
# from the code: every stored lab run rebuilds its world from its own
# config.json plus ``BUMP_PATTERNS["sparse"]``, so a change of either is a
# visible event.
SPARSE_PATTERN = {
    "sizes": ((0.009, 0.030), (0.007, 0.025), (0.005, 0.020)),
    "pitch": 0.050, "jitter": 0.004, "strip_pitch": 0.055, "groove_width": 0.003,
    "strip_thickness": 0.002, "terrace": 0.001, "zigzag": (0.3, 1.0),
}
LAB_PRESET_DICT = {
    "name": "lab", "friction": 0.35, "torsional": 0.005, "rolling": 0.0001, "condim": 3,
    "relief": 0.0, "feature_size": 0.4, "seed": 0,
    "sections": [
        {"name": "cardboard", "friction": 0.35, "torsional": 0.005, "rolling": 0.0001,
         "condim": 3, "relief": 0.0, "feature_size": 0.4, "seed": 0, "height": 0.004},
        {"name": "turf", "friction": 0.4, "torsional": 0.02, "rolling": 0.0001,
         "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0, "height": 0.008},
        {"name": "bumpmat", "friction": 0.7, "torsional": 0.01, "rolling": 0.0001,
         "condim": 4, "relief": 0.0, "feature_size": 0.4, "seed": 0, "height": 0.003,
         "bumps": "sparse", "bump_strips": "across", "bump_patches": 2, "bump_seed": 2027},
    ],
    "ramp_angle_deg": 10.0, "ramp_run": 0.5, "ramp_at": 1.0, "ramp_in": "turf",
}
BUMP_KEYS = ("bumps", "bump_strips", "bump_patches", "bump_seed")
TAN_10 = math.tan(math.radians(10.0))
APEX = 0.003 + 0.009  # the plane through the mat's bump tops: base 3 mm + the tallest bump
SLAB = 0.003 - 0.002  # the mat's slab top (the groove floor): the floor where no patch is built


def _lab_with(**mat_fields: object) -> Terrain:
    """The lab course with its mat section changed."""
    lab = TERRAINS["lab"]
    return lab.with_sections((*lab.sections[:2], replace(lab.sections[2], **mat_fields)))


# --- T44 --------------------------------------------------------------------


def test_surface_presets_and_the_lab_course() -> None:
    cardboard, turf, bumpmat, lab = (
        TERRAINS[name] for name in ("cardboard", "turf", "bumpmat", "lab")
    )
    assert cardboard == Terrain("cardboard", friction=0.35, torsional=0.005, condim=3)
    assert turf == Terrain("turf", friction=0.40, torsional=0.02, condim=4)
    assert bumpmat == Terrain("bumpmat", friction=0.70, torsional=0.01, condim=4)
    for preset in (cardboard, turf, bumpmat):
        assert not preset.is_course
        assert (preset.rolling, preset.relief, preset.height) == (0.0001, 0.0, 0.0)
        assert (preset.bumps, preset.bump_strips, preset.bump_patches, preset.bump_seed) == (
            "", "across", 2, 2027,
        )
        assert (preset.ramp_in, preset.ramp_offset, preset.ramp_top, preset.ramp_surface,
                preset.pile) == ("", 0.0, 0.0, "", 0.0)
        assert tuple(preset.to_dict()) == OLD_TERRAIN_KEYS  # a plain floor: 8 keys
    assert sorted(TERRAINS) == [
        "bumpmat", "cardboard", "carpet", "course", "flat", "lab", "linoleum", "race",
        "rugged_carpet", "turf",
    ]
    assert TERRAINS["course"].to_dict() == COURSE_PRESET_DICT  # the generic course: untouched

    # The lab course: the three surfaces at their measured / assumed heights,
    # the mat with the sparse pattern, the 10 deg x 0.5 m ramp tied to the turf.
    assert lab.is_course
    assert [s.name for s in lab.sections] == ["cardboard", "turf", "bumpmat"]
    assert lab.sections == (
        replace(cardboard, height=0.004), replace(turf, height=0.008),
        replace(bumpmat, height=0.003, bumps="sparse"),
    )
    mat = lab.sections[2]
    assert (mat.bumps, mat.bump_strips, mat.bump_patches, mat.bump_seed) == (
        "sparse", "across", 2, 2027,
    )
    assert (lab.ramp_angle_deg, lab.ramp_run, lab.ramp_in, lab.ramp_offset, lab.ramp_top,
            lab.ramp_surface) == (10.0, 0.5, "turf", 0.0, 0.0, "")
    assert lab.ramp_at == 1.0  # the absolute field keeps its default: ignored while tied
    assert (lab.friction, lab.torsional, lab.condim, lab.section_length, lab.pile) == (
        0.35, 0.005, 3, 1.0, 0.0,
    )
    assert lab.to_dict() == LAB_PRESET_DICT
    assert json.dumps(lab.to_dict()) == json.dumps(LAB_PRESET_DICT)  # key order too
    assert tuple(lab.to_dict()) == (
        *OLD_TERRAIN_KEYS, "sections", "ramp_angle_deg", "ramp_run", "ramp_at", "ramp_in",
    )
    assert tuple(lab.to_dict()["sections"][0]) == (*OLD_TERRAIN_KEYS, "height")
    assert tuple(lab.to_dict()["sections"][2]) == (*OLD_TERRAIN_KEYS, "height", *BUMP_KEYS)
    assert Terrain.from_dict(json.loads(json.dumps(lab.to_dict()))) == lab
    assert Terrain.from_dict(LAB_PRESET_DICT) == lab
    assert hash(Terrain.from_dict(json.loads(json.dumps(LAB_PRESET_DICT)))) == hash(lab)
    assert isinstance(Terrain.from_dict(LAB_PRESET_DICT).sections, tuple)
    # A mat section writes its four bump keys even at their defaults (they fix
    # the world of a run); a flat section writes only what differs.
    flat_mat = replace(mat, bumps="")
    assert tuple(flat_mat.to_dict()) == (*OLD_TERRAIN_KEYS, "height")
    assert tuple(replace(flat_mat, bump_patches=1).to_dict()) == (
        *OLD_TERRAIN_KEYS, "height", "bump_patches",
    )
    along = replace(mat, bump_strips="along", bump_patches=1, bump_seed=7)
    assert along.to_dict() == {
        **LAB_PRESET_DICT["sections"][2], "bump_strips": "along", "bump_patches": 1, "bump_seed": 7,
    }
    tied = replace(lab, ramp_offset=0.25, ramp_top=0.1, ramp_surface="cardboard", pile=0.02)
    data = tied.to_dict()
    assert tuple(data) == (
        *OLD_TERRAIN_KEYS, "sections", "ramp_angle_deg", "ramp_run", "ramp_at", "ramp_in",
        "ramp_offset", "ramp_top", "ramp_surface", "pile",
    )
    assert Terrain.from_dict(json.loads(json.dumps(data))) == tied
    assert (tied.ramp_offset, tied.ramp_top, tied.ramp_surface, tied.pile) == (
        0.25, 0.1, "cardboard", 0.02,
    )
    assert replace(turf, pile=0.03).to_dict() == {**turf.to_dict(), "pile": 0.03}
    # with_sections keeps the tie and the course settings (--course-order).
    reordered = lab.with_sections((lab.sections[1], lab.sections[2], lab.sections[0]))
    assert (reordered.ramp_in, reordered.ramp_angle_deg, reordered.ramp_run) == ("turf", 10.0, 0.5)
    assert reordered.friction == turf.friction
    assert reordered.sections[1] == mat

    # The one tile pattern, pinned.
    assert BUMP_PATTERNS == {"sparse": BumpPattern()}
    assert BumpPattern() == BumpPattern(**SPARSE_PATTERN)
    sparse = BUMP_PATTERNS["sparse"]
    assert {f.name: getattr(sparse, f.name) for f in fields(sparse)} == SPARSE_PATTERN
    assert sparse.apex_height == 0.009
    assert sparse.strip_half_width == pytest.approx(0.026)
    assert COURSE_BUMP_WIDTH_M == 1.5
    assert (MAX_RAMP_TOP_M, MAX_PILE_M) == (2.0, 0.05)

    # Validation names the field.
    with pytest.raises(ValueError, match="bumps"):
        Terrain("mat", bumps="dense")
    with pytest.raises(ValueError, match="bumps"):
        Terrain("mat", bumps=None)
    with pytest.raises(ValueError, match="bump_strips"):
        Terrain("mat", bump_strips="diagonal")
    for bad in (0, -1, True, 1.5, "2", None):
        with pytest.raises(ValueError, match="bump_patches"):
            Terrain("mat", bump_patches=bad)
    for bad in (-1, True, 1.5, "2027", None):
        with pytest.raises(ValueError, match="bump_seed"):
            Terrain("mat", bump_seed=bad)
    # A mat's ``height`` is the walking base, the strip top (4.2): the slab
    # under the 2 mm strips cannot lie below the lab floor at z = 0, so a mat
    # (section or plain floor) needs height >= the pattern's strip_thickness.
    for low in (0.0, 0.001, 0.0019):
        with pytest.raises(ValueError, match="height"):
            replace(mat, height=low)
        with pytest.raises(ValueError, match="height"):
            Terrain("mat", bumps="sparse", height=low)
    assert replace(mat, height=0.002).height == 0.002  # the slab exactly at z = 0
    assert Terrain("mat", bumps="sparse", height=0.002).bumps == "sparse"
    assert replace(mat, bumps="", height=0.0).height == 0.0  # flat: any height
    assert course_layout(_lab_with(height=0.002)).surfaces[2].slab_height == 0.0
    with pytest.raises(ValueError, match="bumps"):  # one mat body: one section with bumps
        Terrain.as_course("c", (replace(lab.sections[0], bumps="sparse"), lab.sections[1], mat))
    with pytest.raises(ValueError, match="bump_patches"):  # 17 occurrences x 3 m > 50 m
        _lab_with(bump_patches=17)
    assert _lab_with(bump_patches=16).sections[2].bump_patches == 16
    with pytest.raises(ValueError, match="ramp_in"):
        Terrain.as_course("c", lab.sections, ramp_in="carpet")
    with pytest.raises(ValueError, match="ramp_in"):
        Terrain("turf", ramp_in="turf")  # a plain floor has no sections
    with pytest.raises(ValueError, match="ramp_in"):
        lab.with_sections((lab.sections[0], mat))  # the tie must survive a reorder
    for bad in (None, 3):
        with pytest.raises(ValueError, match="ramp_in"):
            replace(lab, ramp_in=bad)
    five = tuple(replace(TERRAINS["flat"], name=f"f{i}") for i in range(5))
    with pytest.raises(ValueError, match="ramp_in"):  # foot at 40 m + 2 x 5 m > 49.25 m
        Terrain.as_course("c", five, section_length=10.0, ramp_angle_deg=5.0, ramp_run=5.0,
                          ramp_in="f4")
    assert Terrain.as_course("c", five, section_length=10.0, ramp_angle_deg=5.0, ramp_run=4.0,
                             ramp_in="f4").ramp_in == "f4"
    # The tied section may be shuffled into the last slot (every permutation is
    # drawn with the shuffle on), so the ramp must fit the course from there:
    # (n - 1) L + ramp_offset + 2 ramp_run + ramp_top <= COURSE_END_M. A foot
    # that fits nominally (f0 in slot 0: 9.4 m) but not from slot 4 (49.4 m)
    # is rejected at construction, not by course_layout inside a rollout.

    def _five(**course_fields: object) -> Terrain:
        return Terrain.as_course("c", five, section_length=10.0, ramp_angle_deg=5.0,
                                 ramp_in="f0", **course_fields)

    for bad in ({"ramp_run": 4.7}, {"ramp_run": 4.0, "ramp_top": 1.5},
                {"ramp_run": 4.0, "ramp_offset": 1.5},
                {"ramp_run": 4.0, "ramp_offset": 1.0, "ramp_top": 0.5}):
        with pytest.raises(ValueError, match="ramp_in.*last slot"):
            _five(**bad)
    fits = _five(ramp_run=4.0, ramp_top=1.25)  # 40 + 8 + 1.25 = 49.25 m exactly
    assert (fits.ramp_run, fits.ramp_top) == (4.0, 1.25)
    assert _five(ramp_run=4.0, ramp_offset=1.25).ramp_offset == 1.25
    for order in itertools.permutations(range(5)):  # ... so every permutation resolves
        layout = course_layout(fits, _scenario(course_order=order))
        assert layout.ramp == (5.0, 4.0, float(order.index(0) * 10.0))
    with pytest.raises(ValueError, match="ramp_in"):  # a band past the bound stays course_layout's
        course_layout(fits, _scenario(ramp_top=1.5, course_order=(1, 2, 3, 4, 0)))
    for bad in (-0.1, 1.5, True, "0"):
        with pytest.raises(ValueError, match="ramp_offset"):
            replace(lab, ramp_offset=bad)
    assert replace(lab, ramp_offset=1.0).ramp_offset == 1.0  # up to the section length
    for bad in (-0.1, 2.5, "0"):
        with pytest.raises(ValueError, match="ramp_top"):
            replace(lab, ramp_top=bad)
    assert replace(lab, ramp_top=2.0).ramp_top == 2.0
    with pytest.raises(ValueError, match="ramp_top"):
        _stepped_course(ramp_angle_deg=10.0, ramp_at=48.0, ramp_run=0.5, ramp_top=0.5)
    with pytest.raises(ValueError, match="ramp_surface"):
        replace(lab, ramp_surface="plywood")
    with pytest.raises(ValueError, match="ramp_surface"):
        replace(lab, ramp_surface="course")  # a course is not a surface
    with pytest.raises(ValueError, match="ramp_surface"):
        replace(lab, ramp_surface=None)
    assert replace(lab, ramp_surface="carpet").ramp_surface == "carpet"  # a plain preset
    assert replace(lab, ramp_surface="bumpmat").ramp_surface == "bumpmat"  # a section
    for bad in (-0.01, 0.1, "0"):
        with pytest.raises(ValueError, match="pile"):
            replace(lab.sections[1], pile=bad)
    assert replace(turf, pile=0.03).pile == 0.03
    with pytest.raises(TypeError):
        Terrain.from_dict({**LAB_PRESET_DICT, "bumpiness": 1.0})


# --- T46 --------------------------------------------------------------------


def test_lab_envelope_follows_the_patches_and_the_tied_ramp() -> None:
    lab = TERRAINS["lab"]
    nominal = course_layout(lab)
    assert nominal.order == (0, 1, 2)
    # Surfaces: contact properties, the walking base, the slab top the box is
    # written at (the base minus the 2 mm strips on the mat) and the apex height.
    assert [tuple(s) for s in nominal.surfaces] == [
        (0.35, 0.005, 0.0001, 3, 0.004, 0.004, 0.0),
        (0.4, 0.02, 0.0001, 4, 0.008, 0.008, 0.0),
        (0.7, 0.01, 0.0001, 4, 0.003, 0.003 - 0.002, 0.009),
    ]
    assert nominal.surfaces[2].slab_height == pytest.approx(0.001)
    assert nominal.slot_heights == (0.004, 0.008, 0.003)
    assert nominal.slot_slab_heights == (0.004, 0.008, SLAB)
    assert nominal.ramp == (10.0, 0.5, 1.0)  # tied: the turf's slot (1) + offset 0
    assert (nominal.base_height, nominal.ramp_top, nominal.ramp_surface) == (0.008, 0.0, None)
    assert nominal.bump_windows == ((2.0, 3.0), (5.0, 6.0))
    assert nominal.bump_x == (0.0, 0.75)
    assert (nominal.bump_base, nominal.bump_height, nominal.bump_shift) == (
        0.003, 0.009, (0.0, 0.0, 0),
    )

    # The envelope (4.3, 4.5): the apex plane inside the two patch windows; the
    # bare slab (the groove floor, 1 mm: no strips are built there) everywhere
    # else the layout says "bumpmat" (the third occurrence on, |x| > 0.75).
    np.testing.assert_array_equal(_z(nominal, [-10.0, -0.5, 0.0, 0.5, 0.999]), 0.004)
    np.testing.assert_array_equal(_z(nominal, [2.0, 2.5, 2.999, 5.0, 5.5, 5.999]), APEX)
    np.testing.assert_array_equal(_z(nominal, [3.0, 3.5, 6.0, 6.5]), 0.004)
    np.testing.assert_array_equal(_z(nominal, [4.0, 4.5, 7.0]), 0.008)  # the ramp appears once
    np.testing.assert_array_equal(_z(nominal, [8.0, 8.5, 8.999, 11.5, 41.5]), SLAB)
    for x in (0.75, -0.75, 0.3):
        np.testing.assert_array_equal(_z(nominal, [2.5, 5.5], x), APEX)
    for x in (0.7501, -0.7501, 1.0, -19.9):
        np.testing.assert_array_equal(_z(nominal, [2.5, 5.5], x), SLAB)
    # The ramp: 10 deg over 0.5 m up and 0.5 m down from the turf's edge at 1 m, no top.
    u = np.array([0.0, 0.1, 0.25, 0.45])
    np.testing.assert_allclose(_z(nominal, 1.0 + u), 0.008 + u * TAN_10, atol=1e-12)
    np.testing.assert_allclose(_z(nominal, 1.5 + u), 0.008 + (0.5 - u) * TAN_10, atol=1e-12)
    assert _z(nominal, [1.5])[0] == pytest.approx(0.008 + 0.5 * TAN_10, abs=1e-12)
    assert _z(nominal, [1.0 - 1e-9])[0] == 0.004
    assert _z(nominal, [1.999])[0] == pytest.approx(0.008 + 0.001 * TAN_10, abs=1e-12)
    assert _z(nominal, [2.0])[0] == APEX  # the ramp's end meets the first patch window
    assert np.all(_z(nominal, np.linspace(-3, 12, 1501)) >= SLAB)

    # A permutation moves the windows, the pad's surface and the tied ramp with
    # their surfaces: mat in slot 0, turf in slot 2 (the foot at 2 m).
    raised = course_layout(lab, _scenario(course_order=(2, 0, 1)))
    assert raised.ramp == (10.0, 0.5, 2.0)
    assert raised.base_height == 0.008
    assert raised.bump_windows == ((0.0, 1.0), (3.0, 4.0))
    np.testing.assert_array_equal(_z(raised, [-5.0, -0.1]), SLAB)  # the pad: the bare slab
    np.testing.assert_array_equal(_z(raised, [0.0, 0.5, 0.999, 3.0, 3.5, 3.999]), APEX)
    np.testing.assert_array_equal(_z(raised, [1.0, 1.5, 4.0, 4.5]), 0.004)
    assert _z(raised, [2.0])[0] == 0.008
    assert _z(raised, [2.5])[0] == pytest.approx(0.008 + 0.5 * TAN_10, abs=1e-12)
    assert _z(raised, [2.99])[0] == pytest.approx(0.008 + 0.01 * TAN_10, abs=1e-12)
    np.testing.assert_array_equal(_z(raised, [6.0, 6.5, 9.5]), SLAB)  # the third occurrence
    for order in itertools.permutations(range(3)):
        layout = course_layout(lab, _scenario(course_order=order))
        turf_slot, mat_slot = order.index(1), order.index(2)
        assert layout.ramp == (10.0, 0.5, float(turf_slot))
        assert layout.base_height == 0.008
        assert layout.bump_windows == (
            (float(mat_slot), mat_slot + 1.0), (mat_slot + 3.0, mat_slot + 4.0),
        )

    # A scenario's absolute ramp_at is drawn and ignored on a tied ramp (but
    # still range-checked); ramp_offset moves the foot inside the turf; angle
    # and run apply; a parked ramp keeps the turf's base height.
    assert course_layout(lab, _scenario(ramp_at=1.7)) == nominal
    assert course_layout(lab, _scenario(ramp_at=1.7, ramp_offset=0.3)).ramp == (10.0, 0.5, 1.3)
    assert course_layout(lab, _scenario(ramp_angle_deg=8.0, ramp_run=0.45)).ramp == (8.0, 0.45, 1.0)
    parked = course_layout(lab, _scenario(ramp_angle_deg=0.0))
    assert (parked.ramp, parked.base_height, parked.ramp_top) == (None, 0.008, 0.0)
    np.testing.assert_array_equal(_z(parked, [1.0, 1.5, 1.999]), 0.008)
    assert course_layout(lab, _scenario(ramp_angle_deg=0.0, ramp_top=0.5)).ramp_top == 0.0
    with pytest.raises(ValueError, match="ramp_offset"):
        course_layout(lab, _scenario(ramp_offset=1.2))
    with pytest.raises(ValueError, match="ramp_offset"):
        course_layout(lab, _scenario(ramp_offset=-0.1))
    with pytest.raises(ValueError, match="ramp_top"):
        course_layout(lab, _scenario(ramp_top=2.5))
    with pytest.raises(ValueError, match="ramp_at"):
        course_layout(lab, _scenario(ramp_at=0.5))
    with pytest.raises(ValueError, match="ramp_in"):  # the tied ramp past the course end
        course_layout(
            Terrain.as_course("c", tuple(replace(TERRAINS["flat"], name=f"f{i}") for i in range(5)),
                              section_length=10.0, ramp_angle_deg=5.0, ramp_run=4.0, ramp_in="f4"),
            _scenario(ramp_run=5.0),
        )

    # A plateau (3.4): the crest height held over ramp_top metres, then the descent.
    top = course_layout(lab, _scenario(ramp_top=0.2, ramp_run=0.3, ramp_offset=0.1))
    assert top.ramp == (10.0, 0.3, 1.1)
    assert top.ramp_top == 0.2
    crest = 0.008 + 0.3 * TAN_10
    v = np.array([0.0, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(_z(top, 1.1 + v), 0.008 + v * TAN_10, atol=1e-12)
    np.testing.assert_allclose(_z(top, [1.4, 1.45, 1.5, 1.55, 1.6]), crest, atol=1e-12)
    np.testing.assert_allclose(_z(top, 1.6 + v), 0.008 + (0.3 - v) * TAN_10, atol=1e-12)
    np.testing.assert_array_equal(_z(top, [1.9 + 1e-9, 1.95, 1.999]), 0.008)
    assert _z(top, [2.0])[0] == APEX
    assert course_layout(replace(lab, ramp_top=0.2, ramp_run=0.3, ramp_offset=0.1)) == top
    # ... and on the generic fixture (no windows): the profile and the box poses.
    stepped = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3, ramp_top=0.5)
    flat_top = course_layout(stepped)
    assert flat_top.ramp == (10.0, 0.4, 1.3)
    assert (flat_top.ramp_top, flat_top.bump_windows, flat_top.ramp_surface) == (0.5, (), None)
    crest = 0.003 + 0.4 * TAN_10
    np.testing.assert_allclose(_z(flat_top, [1.7, 1.9, 2.2]), crest, atol=1e-12)
    np.testing.assert_allclose(
        _z(flat_top, [2.3, 2.5]), [0.003 + 0.3 * TAN_10, 0.003 + 0.1 * TAN_10], atol=1e-12,
    )
    assert _z(flat_top, [2.599])[0] == pytest.approx(0.003 + 0.001 * TAN_10, abs=1e-12)
    assert _z(flat_top, [2.601])[0] == 0.0  # slot 2 (flat) past the ramp's end at 2.6 m
    up, down = ramp_boxes(10.0, 0.4, 1.3, 0.003, top=0.5)
    up0, down0 = ramp_boxes(10.0, 0.4, 1.3, 0.003)
    for box, box0 in ((up, up0),):
        np.testing.assert_array_equal(box.pos, box0.pos)
        np.testing.assert_array_equal(box.quat, box0.quat)
        np.testing.assert_array_equal(box.size, box0.size)
    np.testing.assert_allclose(down.pos, down0.pos + [0.0, 0.5, 0.0], atol=1e-15)
    np.testing.assert_array_equal(down.quat, down0.quat)
    np.testing.assert_array_equal(down.size, down0.size)
    for box, box0 in zip(ramp_boxes(10.0, 0.4, 1.3, 0.003, top=0.0), (up0, down0)):
        np.testing.assert_array_equal(box.pos, box0.pos)
    plateau = ramp_top_box(10.0, 0.4, 1.3, 0.003, 0.5)
    np.testing.assert_allclose(plateau.pos, [0.0, 1.3 + 0.4 + 0.25, crest - RAMP_SLAB_M / 2],
                               atol=1e-15)
    np.testing.assert_array_equal(plateau.quat, [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(plateau.size, [COURSE_WIDTH_M / 2, 0.25, RAMP_SLAB_M / 2])
    for parked_box in (ramp_top_box(10.0, 0.4, 1.3, 0.003, 0.0),
                       ramp_top_box(0.0, 0.4, 1.3, 0.003, 0.5)):
        np.testing.assert_array_equal(parked_box.pos, [0.0, 0.0, RAMP_PARK_Z])
        np.testing.assert_array_equal(parked_box.quat, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(parked_box.size, [COURSE_WIDTH_M / 2, 0.25, RAMP_SLAB_M / 2])
    with pytest.raises(ValueError, match="ramp_top"):
        ramp_top_box(10.0, 0.4, 1.3, 0.003, -0.1)
    with pytest.raises(ValueError, match="ramp_top"):
        ramp_boxes(10.0, 0.4, 1.3, 0.003, top=-0.1)

    # bump_shift (4.6): (u, v, flip) moves the windows by u strip pitches along
    # the course and the patch by v bump pitches across it (strips across);
    # the flip swaps the occurrences and leaves the windows alone.
    shifted = course_layout(lab, _scenario(bump_shift=(0.5, 0.25, 0)))
    np.testing.assert_allclose(shifted.bump_windows, [[2.0275, 3.0275], [5.0275, 6.0275]], atol=1e-12)
    assert shifted.bump_x == pytest.approx((0.0125, 0.75))
    assert shifted.bump_shift == (0.5, 0.25, 0)
    flipped = course_layout(lab, _scenario(bump_shift=(0.5, 0.25, 1)))
    assert flipped.bump_windows == shifted.bump_windows
    assert flipped.bump_x == shifted.bump_x
    assert flipped.bump_shift == (0.5, 0.25, 1)
    assert flipped == replace(shifted, bump_shift=(0.5, 0.25, 1))
    np.testing.assert_array_equal(_z(shifted, [2.0, 2.01, 2.027]), [0.008, SLAB, SLAB])
    # ... the overhang into slot 0 (cardboard, 4 mm) keeps the apex plane.
    np.testing.assert_array_equal(_z(shifted, [2.0275, 2.5, 3.0, 3.02]), APEX)
    np.testing.assert_array_equal(_z(shifted, [3.0275, 3.5]), 0.004)
    np.testing.assert_array_equal(_z(shifted, [2.5], 0.76), APEX)  # |x - 0.0125| <= 0.75
    np.testing.assert_array_equal(_z(shifted, [2.5], 0.77), SLAB)
    np.testing.assert_array_equal(_z(shifted, [2.5], -0.73), APEX)
    np.testing.assert_array_equal(_z(shifted, [2.5], -0.74), SLAB)
    along = _lab_with(bump_strips="along")
    assert course_layout(along) == nominal  # the orientation is the world's business
    along_shift = course_layout(along, _scenario(bump_shift=(0.5, 0.25, 0)))
    np.testing.assert_allclose(along_shift.bump_windows, [[2.025, 3.025], [5.025, 6.025]],
                               atol=1e-12)
    assert along_shift.bump_x == pytest.approx((0.01375, 0.75))
    for bad in ((1.0, 0.0, 0), (0.0, 1.0, 0), (-0.1, 0.0, 0), (0.1, 0.1, 2), (0.1, 0.1),
                (0.1,), (0.1, 0.1, 0.5), ("0", 0.1, 0)):
        with pytest.raises(ValueError, match="bump_shift"):
            course_layout(lab, _scenario(bump_shift=bad))
    assert course_layout(lab, _scenario(bump_shift=(0.5, 0.25, 1.0))).bump_shift == (0.5, 0.25, 1)
    # Without bumps a shift has nothing to move (one draw serves every course of a run).
    generic = course_layout(TERRAINS["course"], _scenario(bump_shift=(0.5, 0.5, 1)))
    assert generic == replace(course_layout(TERRAINS["course"]), bump_shift=(0.5, 0.5, 1))
    assert generic.bump_windows == ()
    # One patch: the speed option covers the first occurrence only.
    one = course_layout(_lab_with(bump_patches=1))
    assert one.bump_windows == ((2.0, 3.0),)
    np.testing.assert_array_equal(_z(one, [2.5, 5.5]), [APEX, SLAB])

    # ramp_surface: "" = the slot under the foot (None here: the writer's
    # business); a section's effective surface or a plain preset's otherwise.
    assert course_layout(replace(lab, ramp_surface="cardboard")).ramp_surface == nominal.surfaces[0]
    assert course_layout(
        replace(lab, ramp_surface="cardboard"), _scenario(course_friction=(0.3, 0.5, 0.9)),
    ).ramp_surface.friction == 0.3
    board = course_layout(replace(lab, ramp_surface="linoleum"), _scenario(friction_scale=0.5),
                          foot_scale=0.5)
    assert board.ramp_surface == Surface(0.4 * 0.5 * 0.5, 0.005, 0.0001, 3, 0.008)
    assert (board.ramp_surface.slab_height, board.ramp_surface.bump_height) == (0.008, 0.0)
    assert course_layout(replace(lab, ramp_surface="linoleum"),
                         friction_override=0.9).ramp_surface.friction == 0.9

    # Spawn (3.3, 4.5): the envelope's maximum over |y| <= radius, windows and
    # plateau included, on the nominal terrain and on an applied layout.
    assert course_spawn_height(lab, 1.0) == 0.008  # the turf's edge (and the foot) at 1 m
    assert course_spawn_height(lab, 0.5) == 0.004
    assert course_spawn_height(lab, 1.2) == pytest.approx(0.008 + 0.2 * TAN_10)
    mat_first = lab.with_sections((lab.sections[2], lab.sections[0], lab.sections[1]))
    assert course_spawn_height(mat_first, 1.0) == APEX
    assert course_spawn_height(mat_first, 0.5) == APEX
    mat_second = lab.with_sections((lab.sections[0], lab.sections[2], lab.sections[1]))
    assert course_spawn_height(mat_second, 1.0) == APEX
    assert course_spawn_height(mat_second, 0.5) == 0.004
    assert layout_spawn_height(nominal, 1.0) == 0.008
    assert layout_spawn_height(raised, 1.0) == APEX
    shifted_mat = course_layout(lab, _scenario(course_order=(0, 2, 1), bump_shift=(0.5, 0.0, 0)))
    assert layout_spawn_height(shifted_mat, 1.0) == 0.004  # the window starts at 1.0275 m
    assert layout_spawn_height(shifted_mat, 1.03) == APEX
    assert layout_spawn_height(top, 1.5) == pytest.approx(0.008 + 0.3 * TAN_10)  # the crest
    assert layout_spawn_height(top, 1.2) == pytest.approx(0.008 + 0.1 * TAN_10)
    # Stored generic course runs: the same float as the old slot-0 rule (0.0;
    # T42 replays them bit for bit).
    assert layout_spawn_height(course_layout(TERRAINS["course"]), 1.0) == 0.0
    assert layout_spawn_height(course_layout(
        TERRAINS["course"],
        _scenario(course_order=(1, 0, 2), ramp_angle_deg=12.0, ramp_run=0.5, ramp_at=1.0),
    ), 1.0) == 0.0
    assert course_spawn_height(_stepped_course(), 1.0) == 0.003
    # The positional construction of a layout keeps working, with the new
    # trailing fields at their defaults.
    positional = CourseLayout((0, 1, 2), nominal.surfaces, 1.0, None, 0.0)
    assert (positional.ramp_top, positional.ramp_surface, positional.bump_windows,
            positional.bump_x, positional.bump_base, positional.bump_height,
            positional.bump_shift) == (0.0, None, (), (0.0, 0.0), 0.0, 0.0, (0.0, 0.0, 0))
    assert Surface(0.4, 0.005, 0.0001, 3, 0.003) == (0.4, 0.005, 0.0001, 3, 0.003, 0.003, 0.0)


# --- T47 --------------------------------------------------------------------


def test_bump_patch_geometry_is_pure_and_inside_the_patch() -> None:
    sparse = BUMP_PATTERNS["sparse"]
    half_flat = (0.055 - 0.003) / 2
    across = bump_patch_geometry(sparse, "across", 2027, 2, 1.0, COURSE_BUMP_WIDTH_M, 3.0)
    # Counts: 18 strips across a 1 m patch, 30 bumps per strip (1.5 m / 5 cm)
    # = 540 bumps; two patches 3 m apart in one body.
    assert (across.strips, across.length, across.width, across.period, across.patches) == (
        "across", 1.0, 1.5, 3.0, 2,
    )
    assert across.strip_pos.shape == (36, 3) and across.strip_size.shape == (36, 3)
    assert across.bump_pos.shape == (1080, 3) and across.bump_quat.shape == (1080, 4)
    assert across.bump_size.shape == (1080, 2)
    assert across.bump_asset.shape == across.bump_strip.shape == across.bump_patch.shape == (1080,)
    assert across.strip_patch.tolist() == [0] * 18 + [1] * 18
    assert across.bump_patch.tolist() == [0] * 540 + [1] * 540
    assert len(across.assets) == 3
    # Deterministic in the seed; another seed moves and turns the bumps only.
    again = bump_patch_geometry(sparse, "across", 2027, 2, 1.0, COURSE_BUMP_WIDTH_M, 3.0)
    for name in ("strip_pos", "strip_size", "strip_patch", "bump_pos", "bump_quat", "bump_size",
                 "bump_asset", "bump_strip", "bump_patch"):
        np.testing.assert_array_equal(getattr(across, name), getattr(again, name))
    other = bump_patch_geometry(sparse, "across", 2028, 2, 1.0, COURSE_BUMP_WIDTH_M, 3.0)
    np.testing.assert_array_equal(other.strip_pos, across.strip_pos)
    np.testing.assert_array_equal(other.bump_asset, across.bump_asset)
    assert not np.array_equal(other.bump_pos, across.bump_pos)
    assert not np.array_equal(other.bump_quat, across.bump_quat)
    # Seed 2027 is the lab's layout: every stored lab run rebuilds its world
    # from its config.json (bump_seed, bump_patches, bump_strips) and this
    # function, so its draws are pinned as literals. Changing them (the order
    # of the three draws per bump, the clamp, the centring, the jitter range)
    # changes the world of every stored lab run: a visible event here.
    np.testing.assert_allclose(
        across.bump_pos[0], [-0.7289359563167538, 0.036878214930571605, 0.002], rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        across.bump_quat[0], [0.9665835011919376, 0.0, 0.0, 0.256351975267474], rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        across.bump_pos[539], [0.7240876454174974, 0.9709428710384409, 0.002], rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        across.bump_pos[1079], [0.7247587474960893, 3.971706317608114, 0.002], rtol=0, atol=1e-12,
    )
    assert float(np.sum(across.bump_pos)) == pytest.approx(2162.113438221145, abs=1e-9)
    assert float(np.sum(across.bump_pos[:, 0])) == pytest.approx(-0.019971528629397994, abs=1e-9)
    assert float(np.sum(across.bump_quat[:, 3])) == pytest.approx(706.5174328905105, abs=1e-9)
    assert float(np.sum(across.bump_quat[:, 0])) == pytest.approx(-7.164529542006405, abs=1e-9)

    # Strips: 2 mm thick boxes of the strip's flat width, centred in the patch,
    # on the slab (z = 0 is the body origin = the mat's slab top).
    np.testing.assert_allclose(across.strip_size, [[0.75, half_flat, 0.001]] * 36)
    np.testing.assert_array_equal(across.strip_pos[:, 0], 0.0)
    np.testing.assert_allclose(across.strip_pos[:, 2], 0.001)
    centres = 0.005 + (np.arange(18) + 0.5) * 0.055
    np.testing.assert_allclose(across.strip_pos[:18, 1], centres, atol=1e-12)
    np.testing.assert_allclose(across.strip_pos[18:, 1], centres + 3.0, atol=1e-12)
    for patch in (0, 1):
        rows = across.strip_patch == patch
        assert np.all(across.strip_pos[rows, 1] - half_flat >= patch * 3.0 - 1e-12)
        assert np.all(across.strip_pos[rows, 1] + half_flat <= patch * 3.0 + 1.0 + 1e-12)

    # Bumps: on the strip tops; their footprint (circumradius w / sqrt 3) at
    # least 1 mm inside the strip's flat part and inside the patch's 1 x 1.5 m;
    # sizes cycle L/M/S along each strip, staggered by one per strip; the
    # zigzag alternates sides; orientations are random about z.
    np.testing.assert_allclose(across.bump_pos[:, 2], 0.002)
    sizes = np.array(sparse.sizes)
    np.testing.assert_array_equal(across.bump_size, sizes[across.bump_asset])
    reach = across.bump_size[:, 1] / math.sqrt(3.0)
    strip_y = across.strip_pos[across.bump_strip, 1]
    lateral = across.bump_pos[:, 1] - strip_y
    assert np.all(np.abs(lateral) + reach <= half_flat - 0.001 + 1e-12)
    assert np.all(np.abs(lateral) >= 0.3 * (half_flat - reach - 0.001) - 1e-12)
    assert np.all(np.abs(across.bump_pos[:, 0]) + reach <= 0.75 + 1e-12)
    np.testing.assert_array_equal(across.bump_patch, across.strip_patch[across.bump_strip])
    for strip in range(36):
        rows = np.flatnonzero(across.bump_strip == strip)
        k = strip % 18
        assert len(rows) == 30
        assert across.bump_asset[rows].tolist() == [(i + k) % 3 for i in range(30)]
        assert np.sign(lateral[rows]).tolist() == [1.0 if (i + k) % 2 == 0 else -1.0
                                                  for i in range(30)]
        along_strip = across.bump_pos[rows, 0]
        np.testing.assert_allclose(along_strip, -0.75 + (np.arange(30) + 0.5) * 0.05,
                                   atol=0.004 + 1e-12)
        assert np.all(np.diff(along_strip) > 0.05 - 0.008 - 1e-12)
    assert np.bincount(across.bump_asset).tolist() == [360, 360, 360]
    np.testing.assert_allclose(np.linalg.norm(across.bump_quat, axis=1), 1.0)
    np.testing.assert_array_equal(across.bump_quat[:, 1:3], 0.0)  # about z only
    assert len(set(np.round(across.bump_quat[:, 3], 6).tolist())) > 500
    assert across.bump_pos.dtype == across.bump_quat.dtype == float

    # Strips along the course: 27 strips over 1.5 m, 20 bumps each.
    along = bump_patch_geometry(sparse, "along", 2027, 1, 1.0, COURSE_BUMP_WIDTH_M, 1.0)
    assert (along.strips, along.patches) == ("along", 1)
    assert along.strip_pos.shape == (27, 3) and along.bump_pos.shape == (540, 3)
    np.testing.assert_allclose(along.strip_size, [[half_flat, 0.5, 0.001]] * 27)
    np.testing.assert_allclose(along.strip_pos[:, 1], 0.5)
    np.testing.assert_allclose(
        along.strip_pos[:, 0], -27 * 0.055 / 2 + (np.arange(27) + 0.5) * 0.055, atol=1e-12,
    )
    assert np.all(np.abs(along.strip_pos[:, 0]) + half_flat <= 0.75)
    strip_x = along.strip_pos[along.bump_strip, 0]
    reach = along.bump_size[:, 1] / math.sqrt(3.0)
    assert np.all(np.abs(along.bump_pos[:, 0] - strip_x) + reach <= half_flat - 0.001 + 1e-12)
    assert np.all(along.bump_pos[:, 1] - reach >= 0.0)
    assert np.all(along.bump_pos[:, 1] + reach <= 1.0)
    assert [int(np.sum(along.bump_strip == k)) for k in range(27)] == [20] * 27
    assert np.bincount(along.bump_asset).tolist() == [180, 180, 180]
    np.testing.assert_array_equal(along.bump_asset[:20], [i % 3 for i in range(20)])
    np.testing.assert_allclose(  # seed 2027 along: pinned like the across layout
        along.bump_pos[0], [-0.7106217850694285, 0.021064043683246138, 0.002], rtol=0, atol=1e-12,
    )
    assert float(np.sum(along.bump_pos)) == pytest.approx(271.11045504233783, abs=1e-9)
    assert float(np.sum(along.bump_quat[:, 3])) == pytest.approx(355.03992175153786, abs=1e-9)

    # Mesh assets: the vertices whose convex hull is the stepped Reuleaux
    # pyramid (24 points per terrace ring, 1 mm terraces), the apex exact.
    for (height, width), vertices in zip(sparse.sizes, across.assets):
        levels = round(height / 0.001)
        assert vertices.shape == (levels * 48 + 1, 3)
        assert vertices.dtype == float
        assert np.any(np.all(vertices == [0.0, 0.0, height], axis=1))  # the exact apex
        assert vertices[:, 2].max() == height
        assert vertices[:, 2].min() == 0.0
        base = vertices[vertices[:, 2] == 0.0]
        assert base.shape == (24, 3)
        radius = np.hypot(base[:, 0], base[:, 1])
        assert radius.max() == pytest.approx(width / math.sqrt(3.0))  # a Reuleaux vertex
        assert radius.min() == pytest.approx(width - width / math.sqrt(3.0))  # the arc opposite
        np.testing.assert_allclose(np.diff(np.unique(vertices[:, 2])), 0.001, atol=1e-12)
        np.testing.assert_array_equal(vertices, bump_vertices(height, width, terrace=0.001))
    assert [tuple(a.shape) for a in across.assets] == [(433, 3), (337, 3), (241, 3)]
    np.testing.assert_array_equal(along.assets[0], across.assets[0])

    with pytest.raises(ValueError, match="bump_strips"):
        bump_patch_geometry(sparse, "diagonal", 2027, 1, 1.0, 1.5, 1.0)
    with pytest.raises(ValueError, match="bump_patches"):
        bump_patch_geometry(sparse, "across", 2027, 0, 1.0, 1.5, 1.0)
    with pytest.raises(ValueError, match="period"):
        bump_patch_geometry(sparse, "across", 2027, 2, 1.0, 1.5, 0.5)



# --- simulator (T12-T19, T25) --------------------------------------------------

# The race body (runs/fast-l-robust): knee 45 deg, 2 thigh bricks, 2 spine
# spacers; 1.20 m wide at rest (course_design.md 0).
RACE_BODY = HexapodConfig(
    upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=2,
)
PROBE_BOX = "probe_box"  # a free 5 cm box dropped on the floor in the contact tests
PROBE_HALF = 0.025
FLOOR_NAMES = ("floor", *(f"floor_{k}" for k in range(50)), *RAMP_GEOMS)
RUNS = Path(__file__).resolve().parents[1] / "runs"  # read-only


def _champion_or_skip(run: str) -> tuple[EvalSpec, object]:
    """The stored champion of ``runs/<run>`` (its spec and decoded gait), or skip."""
    path = RUNS / run / "best.json"
    if not path.is_file():
        pytest.skip(f"{path} is not available")
    record = json.loads(path.read_text())
    spec = EvalSpec.from_dict(record["spec"])
    genome = np.asarray(record["genome"], dtype=float)
    return spec, encoding_for(spec.controller, spec.symmetry).decode(genome)


def _all_flat_course() -> Terrain:
    """A course whose three sections are all ARIEL's ``flat`` floor."""
    flat = TERRAINS["flat"]
    return Terrain.as_course(
        "c", tuple(replace(flat, name=name) for name in ("flat_a", "flat_b", "flat_c")),
    )


class _Still:
    """Holds every servo at zero: the robot lies down where it is."""

    def reset(self) -> None:
        pass

    def __call__(self, t: float) -> np.ndarray:  # noqa: ARG002
        return np.zeros(NUM_JOINTS)


@pytest.fixture(scope="module")
def tripod() -> OscillatorController:
    encoding = GaitEncoding("bilateral")
    return OscillatorController(encoding.decode(encoding.prior()))


def _teleport(x: float | None = None, y: float | None = None):  # noqa: ANN202
    """An ``on_step`` hook that moves the core once, one second in."""

    def hook(sim: HexapodSim) -> None:
        if 1.0 <= sim.data.time < 1.02:
            if x is not None:
                sim.data.qpos[0] = x
            if y is not None:
                sim.data.qpos[1] = y

    return hook


def _place(sim: HexapodSim, x: float, y: float, lift: float = 0.0, *, level: bool = False) -> None:
    """Reset and move the robot to (x, y), ARIEL's spawn height above the
    local floor plus ``lift`` (``level``: identity orientation)."""
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    data.qpos[0], data.qpos[1] = x, y
    data.qpos[2] += float(sim.floor_height([[x, y]])[0] - sim.floor_height([[0.0, 0.0]])[0]) + lift
    if level:
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


def _settle(sim: HexapodSim, x: float, y: float, lift: float = 0.0, steps: int = 500) -> None:
    """``_place`` the robot and let it lie down with every servo at zero."""
    _place(sim, x, y, lift)
    sim.data.ctrl[:] = 0.0
    for _ in range(steps):
        mujoco.mj_step(sim.model, sim.data)


def _contacts(sim: HexapodSim) -> list[tuple[int, int, float, int, np.ndarray]]:
    """(geom1, geom2, sliding friction, dim, normal) of every current contact."""
    data = sim.data
    return [
        (int(data.contact.geom1[i]), int(data.contact.geom2[i]),
         float(data.contact.friction[i][0]), int(data.contact.dim[i]),
         np.array(data.contact.frame[i][:3]))
        for i in range(data.ncon)
    ]


def _sim_with_probe_box(
    monkeypatch: pytest.MonkeyPatch, terrain: Terrain, morphology: HexapodConfig | None = None,
) -> tuple[HexapodSim, int]:
    """A sim whose world also holds a free 5 cm box (parked 6 m to the side),
    and the qpos address of its free joint."""
    real_build_world = simulation.build_world

    def build_world_with_box(t: Terrain):
        world = real_build_world(t)
        body = world.spec.worldbody.add_body(name=PROBE_BOX, pos=[6.0, 0.0, 0.5])
        body.add_freejoint(name=PROBE_BOX)
        body.add_geom(
            name=PROBE_BOX, type=mujoco.mjtGeom.mjGEOM_BOX, size=[PROBE_HALF] * 3, mass=0.05,
        )
        return world

    monkeypatch.setattr(simulation, "build_world", build_world_with_box)
    sim = HexapodSim(morphology, terrain)
    return sim, int(sim.model.joint(PROBE_BOX).qposadr[0])


def _drop(sim: HexapodSim, adr: int, x: float, y: float, z: float, steps: int = 750) -> np.ndarray:
    """Drop the probe box from (x, y, z) and return where its centre rests."""
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    data.qpos[adr:adr + 3] = (x, y, z)
    data.qpos[adr + 3:adr + 7] = (1.0, 0.0, 0.0, 0.0)
    data.ctrl[:] = 0.0
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return data.qpos[adr:adr + 3].copy()


def _ray_down(sim: HexapodSim, x: float, y: float) -> tuple[float, int]:
    """Height of the first geom a ray from (x, y, 1) hits going down, and its id."""
    geomid = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(
        sim.model, sim.data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]),
        None, 1, -1, geomid,
    )
    return 1.0 - distance, int(geomid[0])


def _robot_corners(sim: HexapodSim) -> np.ndarray:
    """World positions (N, 3) of every corner of every robot box (``geom_aabb``)."""
    model, data = sim.model, sim.data
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
    corners = []
    for g in range(model.ngeom):
        if not model.geom(g).name.startswith(simulation.ROBOT_PREFIX):
            continue
        centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        rotation = data.geom_xmat[g].reshape(3, 3)
        corners.extend(data.geom_xpos[g] + rotation @ (centre + half * s) for s in signs)
    return np.array(corners)


def _robot_corner_zs(sim: HexapodSim) -> np.ndarray:
    """World z of every corner of every robot box."""
    return _robot_corners(sim)[:, 2]


# --- T12 --------------------------------------------------------------------


def test_floor_height_matches_mujoco_ray() -> None:
    carpet = replace(TERRAINS["carpet"], height=0.004)
    course = Terrain.as_course(
        "course", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]),
        ramp_angle_deg=12.0, ramp_run=0.4, ramp_at=1.3,
    )
    sim = HexapodSim(terrain=course)
    floors = set(floor_geom_ids(sim.model).tolist())
    # The robot stands at the origin: rays near it would hit it, so it is
    # moved 10 m aside (positions only; the floor is what is measured).
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[0] = 10.0
    mujoco.mj_forward(sim.model, sim.data)
    # Sample points between the box borders: at an exact border two box
    # faces touch and MuJoCo's ray may report either box, while the profile
    # is the upper envelope (the borders themselves are checked below).
    ys = -3.0 + (np.arange(2000) + 0.5) * (15.0 / 2000)

    def check(layout: object) -> None:
        mujoco.mj_forward(sim.model, sim.data)  # mj_ray reads the geom poses in data
        for x in (-1.5, 0.0, 1.7):
            xy = np.column_stack([np.full(ys.shape, x), ys])
            heights = sim.floor_height(xy)
            rays = [_ray_down(sim, x, y) for y in ys]
            np.testing.assert_allclose(heights, [h for h, _ in rays], atol=1e-9, rtol=0)
            assert all(geom in floors for _, geom in rays)
            # The sim's function is the pure profile (exact at the borders).
            np.testing.assert_allclose(heights, course_floor_height(layout, xy), atol=1e-12, rtol=0)
        borders = np.column_stack([np.zeros(6), [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]])
        np.testing.assert_array_equal(sim.floor_height(borders), course_floor_height(layout, borders))

    scenario = Scenario(course_order=(2, 0, 1), ramp_angle_deg=7.0, ramp_at=1.6)
    shuffled = course_layout(course, scenario)
    sim._apply_course(scenario)
    assert sim._course_layout == shuffled
    # The 4 mm carpet now covers the last 0.004 / tan 7 deg of the down-slope.
    assert sim.floor_height([[0.0, 2.38]])[0] == 0.004
    assert sim.floor_height([[0.0, 2.2]])[0] == pytest.approx(0.2 * math.tan(math.radians(7.0)))
    check(shuffled)

    nominal = course_layout(course)
    sim._apply_course(NOMINAL)
    assert sim._course_layout == nominal
    assert sim.floor_height([[0.0, 1.5]])[0] == pytest.approx(0.004 + 0.2 * math.tan(math.radians(12.0)))
    check(nominal)
    # (N, 2) in, (N,) out, on every terrain.
    assert sim.floor_height([[0.0, 0.5], [0.0, 1.5]]).shape == (2,)
    assert sim.floor_height(np.zeros((1, 2))).shape == (1,)
    assert HexapodSim().floor_height([[0.0, 0.0], [3.0, -2.0]]).tolist() == [0.0, 0.0]

    # The sim's function is the pure profile for any section length, at the
    # exact border floats and their neighbours too: with L = 0.3, k * L and
    # floor(y / L) round differently at some borders, so a tabulation keyed
    # on k * L would read another slot than course_floor_height there.
    fine = Terrain.as_course(
        "c", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]),
        section_length=0.3, ramp_angle_deg=12.0, ramp_run=0.4, ramp_at=1.3,
    )
    fine_sim = HexapodSim(terrain=fine)
    layout = course_layout(fine)
    borders = np.arange(math.ceil(COURSE_AHEAD_M / 0.3) + 1) * 0.3
    ys = np.concatenate([borders, np.nextafter(borders, -np.inf), np.nextafter(borders, np.inf)])
    xy = np.column_stack([np.zeros(ys.shape), ys])
    np.testing.assert_array_equal(fine_sim.floor_height(xy), course_floor_height(layout, xy))


# --- T13 --------------------------------------------------------------------


def test_spawn_and_edge_on_the_course() -> None:
    course = TERRAINS["course"]
    stepped = _stepped_course()  # carpet 3 mm high in slot 1
    first = Terrain.as_course(
        "c", (replace(TERRAINS["carpet"], height=0.004), TERRAINS["linoleum"], TERRAINS["flat"]),
    )
    for terrain in (course, stepped, first):
        layout = course_layout(terrain)
        assert spawn_height(build_world(terrain), terrain=terrain) == max(layout.slot_heights[:2])
    flat_sim = HexapodSim()
    nominal_sim = HexapodSim(terrain=course)
    np.testing.assert_array_equal(nominal_sim.model.qpos0, flat_sim.model.qpos0)
    raised = HexapodSim(terrain=first)
    assert raised.model.qpos0[2] - flat_sim.model.qpos0[2] == pytest.approx(0.004, abs=1e-12)
    for sim, floor_z in ((flat_sim, 0.0), (nominal_sim, 0.0), (raised, 0.004)):
        mujoco.mj_resetData(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        assert _robot_corner_zs(sim).min() == pytest.approx(floor_z + 0.01, abs=1e-9)

    still = _Still()
    for hook in (_teleport(y=49.5), _teleport(y=-49.5), _teleport(x=19.5), _teleport(x=-19.5)):
        fell = nominal_sim.rollout(still, on_step=hook)
        assert fell.off_terrain
        assert fell.failed
        assert fell.fitness == FAILURE_FITNESS
    stayed = nominal_sim.rollout(still)
    assert not stayed.off_terrain
    assert not nominal_sim.rollout(still, on_step=_teleport(y=48.0)).off_terrain
    assert not nominal_sim.rollout(still, on_step=_teleport(x=-18.0)).off_terrain
    assert nominal_sim._finite
    assert not flat_sim._finite
    assert HexapodSim(terrain=TERRAINS["rugged_carpet"])._finite

    assert max_rollout_seconds(course) == pytest.approx(49.25 / 1.5)
    check_duration(30.0, (course,))
    with pytest.raises(ValueError, match="at most"):
        check_duration(40.0, (course,))
    with pytest.raises(ValueError, match="at most"):
        nominal_sim.rollout(still, 40.0)
    assert max_rollout_seconds(TERRAINS["flat"]) == math.inf
    assert max_rollout_seconds(TERRAINS["rugged_carpet"]) == pytest.approx(38.5)


# --- T14 --------------------------------------------------------------------


def test_sections_change_the_contact_friction(tripod: OscillatorController) -> None:
    course = TERRAINS["course"]
    sim = HexapodSim(terrain=course)
    model = sim.model
    floors = floor_geom_ids(model)
    is_floor = np.zeros(model.ngeom, dtype=bool)
    is_floor[floors] = True
    feet = set(sim._feet)
    seen: dict[int, set[tuple[float, int]]] = {}

    def collect(s: HexapodSim) -> None:
        for g1, g2, sliding, dim, _ in _contacts(s):
            if is_floor[g1] == is_floor[g2]:
                continue  # robot/robot, or (never) floor/floor
            floor, other = (g1, g2) if is_floor[g1] else (g2, g1)
            if other in feet:
                seen.setdefault(floor, set()).add((sliding, dim))

    # Walking from 1.85 m: the feet land on boxes 1 and 2 as well as box 0.
    sim.rollout(tripod, on_step=collect)
    sim.rollout(tripod, on_step=lambda s: (_teleport(y=1.85)(s), collect(s)))
    touched = {model.geom(g).name for g in seen}
    assert {"floor_0", "floor_1", "floor_2"} <= touched
    for floor, values in seen.items():
        expected = (float(model.geom_friction[floor, 0]), int(model.geom_condim[floor]))
        assert values == {expected}, model.geom(floor).name
    by_name = {model.geom(g).name: g for g in floors}
    assert model.geom_friction[by_name["floor_0"], 0] == 0.4
    assert model.geom_condim[by_name["floor_1"]] == 4
    assert model.geom_friction[by_name["floor_1"], 0] == 0.9
    assert model.geom_friction[by_name["floor_2"], 0] == 1.0

    # Seam: a foot settled astride the box 0 | box 1 border gets contacts
    # from both boxes, each with its own surface, normals vertical.
    foot = sim._feet[0]
    mujoco.mj_resetData(model, sim.data)
    mujoco.mj_forward(model, sim.data)
    foot_y = float(sim.data.geom_xpos[foot][1])
    _settle(sim, 0.0, 1.0 - foot_y)
    astride = {}
    for g1, g2, sliding, dim, normal in _contacts(sim):
        if foot in (g1, g2):
            other = g2 if g1 == foot else g1
            if is_floor[other]:
                astride.setdefault(model.geom(other).name, set()).add((sliding, dim))
                assert abs(normal[2]) > 1 - 1e-4
    assert astride == {"floor_0": {(0.4, 3)}, "floor_1": {(0.9, 4)}}
    assert sim.foot_contacts()[0]

    # A course of three flat surfaces walks like the plane. MuJoCo's box-box
    # and plane-box colliders place their contact points differently, so the
    # paths agree to millimetres, not to the ulp: the default body with the
    # tripod prior lies on its belly (every belly box touches) and differs by
    # 4 mm over 0.26 m; the walking race body by 1e-4 m over 0.31 m; the
    # fast-l-robust champion (next test) by 1e-5 m over 4.05 m.
    all_flat = _all_flat_course()
    plane = HexapodSim().rollout(tripod)
    boxes = HexapodSim(terrain=all_flat).rollout(tripod)
    assert boxes.upright and not boxes.failed
    assert boxes.forward == pytest.approx(plane.forward, abs=0.01)
    assert boxes.lateral == pytest.approx(plane.lateral, abs=0.01)
    assert boxes.min_clearance == pytest.approx(plane.min_clearance, abs=0.002)
    race_plane = HexapodSim(RACE_BODY).rollout(tripod)
    race_boxes = HexapodSim(RACE_BODY, all_flat).rollout(tripod)
    assert race_boxes.upright and not race_boxes.failed
    assert race_boxes.forward == pytest.approx(race_plane.forward, abs=1e-3)
    assert race_boxes.lateral == pytest.approx(race_plane.lateral, abs=2e-3)
    assert race_boxes.min_clearance == pytest.approx(race_plane.min_clearance, abs=1e-4)


def test_all_flat_course_walks_like_the_plane_for_the_champion() -> None:
    # T14's "same forward distance as the plane", on the gait the design's
    # cost probe used (course_design.md 0: "identical to 4 decimals").
    spec, params = _champion_or_skip("fast-l-robust")
    results = []
    for terrain in (TERRAINS["flat"], _all_flat_course()):
        sim = HexapodSim(spec.morphology, terrain, spec.sim)
        controller = make_controller(spec.controller, params, sim.control_dt)
        results.append(sim.rollout(controller, spec.duration, measure_legs=True))
    plane, boxes = results
    assert plane.forward > 3.0 and plane.time_to_3m is not None
    assert not boxes.failed
    assert boxes.forward == pytest.approx(plane.forward, abs=1e-4)
    assert boxes.lateral == pytest.approx(plane.lateral, abs=1e-4)
    assert boxes.min_clearance == pytest.approx(plane.min_clearance, abs=1e-4)
    assert boxes.min_leg_gap == pytest.approx(plane.min_leg_gap, abs=1e-4)
    assert boxes.time_to_3m == plane.time_to_3m


# --- T15 --------------------------------------------------------------------


def test_step_is_a_real_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    carpet = replace(TERRAINS["carpet"], height=0.004)
    course = Terrain.as_course("course", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]))
    sim, adr = _sim_with_probe_box(monkeypatch, course)
    model = sim.model
    by_name = {model.geom(int(g)).name: int(g) for g in floor_geom_ids(model)}
    assert model.geom_pos[by_name["floor_1"], 2] == pytest.approx(0.004 - COURSE_SLAB_M / 2)

    def resting_z(y: float) -> float:
        return float(_drop(sim, adr, 3.0, y, 0.2)[2])

    on_box_0, on_box_1 = resting_z(0.5), resting_z(1.5)
    assert on_box_0 == pytest.approx(PROBE_HALF, abs=1e-3)
    assert on_box_1 - on_box_0 == pytest.approx(0.004, abs=1e-4)

    sim._apply_course(Scenario(course_order=(1, 0, 2)))
    assert model.geom_pos[by_name["floor_0"], 2] == pytest.approx(0.004 - COURSE_SLAB_M / 2)
    assert model.geom_pos[by_name["floor_1"], 2] == pytest.approx(-COURSE_SLAB_M / 2)
    assert model.geom_condim[by_name["floor_0"]] == 4
    assert model.geom_friction[by_name["floor_0"], 0] == 0.9
    assert model.geom_pos[by_name["floor"], 2] == pytest.approx(0.004 - COURSE_SLAB_M / 2)  # back pad = slot 0
    # The nominal spawn already clears the 4 mm carpet of slot 1 (the
    # envelope's maximum within 1 m, surface_design.md 3.3): no lift.
    assert model.qpos0[2] == sim._qpos0_z
    assert resting_z(0.5) - resting_z(1.5) == pytest.approx(0.004, abs=1e-4)

    sim._apply_course(NOMINAL)
    assert model.qpos0[2] == sim._qpos0_z
    assert resting_z(1.5) - resting_z(0.5) == pytest.approx(0.004, abs=1e-4)
    assert resting_z(0.5) == pytest.approx(on_box_0, abs=1e-6)


# --- T16 --------------------------------------------------------------------


def test_ramp_boxes_collide_where_the_profile_says(
    monkeypatch: pytest.MonkeyPatch, tripod: OscillatorController,
) -> None:
    carpet = replace(TERRAINS["carpet"], height=0.004)
    course = Terrain.as_course(
        "course", (TERRAINS["linoleum"], carpet, TERRAINS["flat"]),
        ramp_angle_deg=15.0, ramp_run=0.3, ramp_at=1.3,
    )
    sim, adr = _sim_with_probe_box(monkeypatch, course)
    model = sim.model
    by_name = {model.geom(int(g)).name: int(g) for g in floor_geom_ids(model)}
    ys = (1.45, 1.6, 1.75)  # up-slope, crest, down-slope

    def drops() -> list[np.ndarray]:
        return [_drop(sim, adr, 3.0, y, float(sim.floor_height([[3.0, y]])[0]) + 0.1) for y in ys]

    on_ramp = drops()
    for y, rest in zip(ys, on_ramp):
        assert abs(rest[1] - y) < 0.02  # carpet friction holds it on the slope
        floor_under = float(sim.floor_height([[rest[0], rest[1]]])[0])
        assert rest[2] - PROBE_HALF - floor_under == pytest.approx(0.0, abs=1e-3)
    assert on_ramp[1][2] > on_ramp[0][2] > 0.004 + PROBE_HALF + 0.02

    sim._apply_course(Scenario(ramp_angle_deg=0.0))
    np.testing.assert_array_equal(model.geom_pos[[by_name[n] for n in RAMP_GEOMS], 2], RAMP_PARK_Z)
    for y, rest in zip(ys, drops()):
        assert rest[2] - PROBE_HALF - 0.004 == pytest.approx(0.0, abs=1e-3)
    sim._apply_course(NOMINAL)
    np.testing.assert_allclose([r[2] for r in drops()], [r[2] for r in on_ramp], atol=1e-6)

    # Walking onto a 10 deg nominal ramp at 1 m: a foot lands on ramp_up and
    # the foot switch of that leg reports it. Without the probe box: its free
    # joint would take the first qpos slots and the teleport would move it.
    monkeypatch.undo()
    ramped = HexapodSim(terrain=_stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.0))
    ramp_up = ramped.model.geom("ramp_up").id
    ramp_ids = {ramped.model.geom(name).id for name in RAMP_GEOMS}
    feet = list(ramped._feet)
    landed: list[tuple[int, bool]] = []

    def watch(s: HexapodSim) -> None:
        _teleport(y=0.7)(s)
        switches = s.foot_contacts()
        for g1, g2, _, _, _ in _contacts(s):
            if ramp_up in (g1, g2):
                other = g2 if g1 == ramp_up else g1
                if other in feet:
                    landed.append((feet.index(other), bool(switches[feet.index(other)])))

    ramped.rollout(tripod, on_step=watch)
    assert landed
    assert all(switch for _, switch in landed)

    off = HexapodSim(terrain=_stepped_course())
    off_ids = {off.model.geom(name).id for name in RAMP_GEOMS}
    assert off_ids == ramp_ids
    touched_ramp = []

    def watch_off(s: HexapodSim) -> None:
        _teleport(y=0.7)(s)
        touched_ramp.extend(c for c in _contacts(s) if c[0] in off_ids or c[1] in off_ids)

    off.rollout(tripod, on_step=watch_off)
    assert touched_ramp == []


# --- T17 --------------------------------------------------------------------


def _nearest_floor_distance(sim: HexapodSim) -> float:
    model, data = sim.model, sim.data
    floors = floor_geom_ids(model)
    return min(
        mujoco.mj_geomDistance(model, data, int(g), int(f), 1.0, None)
        for g in sim._belly
        for f in floors
    )


def test_body_clearance_on_the_slope() -> None:
    angle = 15.0
    course = _stepped_course(ramp_angle_deg=angle, ramp_run=2.0, ramp_at=1.0)  # slope 1-3 m
    sim = HexapodSim(RACE_BODY, course)
    model, data = sim.model, sim.data
    cos_a = math.cos(math.radians(angle))

    # Level over the middle of the up-slope, 5 cm above it: the vertical gap
    # is the perpendicular one over cos a.
    _place(sim, 0.0, 2.0, 0.3, level=True)
    data.qpos[2] -= sim.body_clearance() - 0.05
    mujoco.mj_forward(model, data)
    assert sim.body_clearance() == pytest.approx(0.05, abs=1e-9)
    assert sim.body_clearance() == pytest.approx(_nearest_floor_distance(sim) / cos_a, abs=1e-6)
    data.qpos[2] += 0.04
    mujoco.mj_forward(model, data)
    assert sim.body_clearance() == pytest.approx(0.09, abs=1e-9)

    # Over a flat section (7-8 m, carpet) the two agree exactly.
    _place(sim, 0.0, 7.5, 0.1, level=True)
    assert sim.body_clearance() == pytest.approx(_nearest_floor_distance(sim), abs=1e-9)
    assert sim.body_clearance() > 0.05

    # The vertical gap is an upper bound on the true distance everywhere.
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(100):
        y = rng.uniform(0.5, 5.5)
        _place(sim, rng.uniform(-0.3, 0.3), y, rng.uniform(0.0, 0.2))
        quat = rng.normal(size=4) * [1, 0.15, 0.15, 1]
        data.qpos[3:7] = quat / np.linalg.norm(quat)
        data.qpos[7:] = rng.uniform(-1.5, 1.5, model.nq - 7)
        mujoco.mj_forward(model, data)
        exact = _nearest_floor_distance(sim)
        if exact > 0:
            checked += 1
            assert sim.body_clearance() >= exact - 1e-7
    assert checked > 50
    mujoco.mj_resetData(model, data)

    # Old floors keep the old floor-height function.
    for terrain in (TERRAINS["flat"], TERRAINS["rugged_carpet"]):
        old = HexapodSim(terrain=terrain)
        assert old._floor_height.__qualname__.startswith("_floor_height_function.")
        assert old._course_layout is None
    assert not sim._floor_height.__qualname__.startswith("_floor_height_function.")


# --- T18 --------------------------------------------------------------------


def test_foot_contacts_count_the_ramp_and_every_section() -> None:
    course = _stepped_course(ramp_angle_deg=10.0, ramp_run=1.5, ramp_at=1.0)  # slope 1-4 m
    sim = HexapodSim(terrain=course)
    model = sim.model
    floors = floor_geom_ids(model)
    is_floor = np.zeros(model.ngeom, dtype=bool)
    is_floor[floors] = True
    feet = list(sim._feet)

    def floors_under_feet() -> set[str]:
        names = set()
        for g1, g2, _, _, _ in _contacts(sim):
            if (g1 in feet and is_floor[g2]) or (g2 in feet and is_floor[g1]):
                names.add(model.geom(g2 if g1 in feet else g1).name)
        return names

    _settle(sim, 0.0, 5.5)  # box 5 (flat)
    assert sim.foot_contacts().all()
    assert floors_under_feet() == {"floor_5"}
    _settle(sim, 0.0, 2.0, lift=0.15)  # the middle of the up-slope
    assert sim.foot_contacts().all()
    assert floors_under_feet() == {"ramp_up"}
    sim.data.qpos[2] += 1.0
    mujoco.mj_forward(model, sim.data)
    assert not sim.foot_contacts().any()
    assert floors_under_feet() == set()
    mujoco.mj_resetData(model, sim.data)
    # On a single floor the switches read the one floor geom, as before.
    flat = HexapodSim()
    _settle(flat, 0.0, 0.0)
    assert flat.foot_contacts().all()


# --- T19 --------------------------------------------------------------------


@pytest.mark.slow
def test_benchmark_course_rollout_overhead(tripod: OscillatorController) -> None:
    # The race body walking (the design's cost probe): a body lying on its
    # belly costs more on boxes than on a plane (MuJoCo's box-box collider
    # on every touching pair; the default body with the tripod prior lies
    # down and runs at ~1.4 x), which is not the case the course is for.
    started = time.perf_counter()
    course = HexapodSim(RACE_BODY, TERRAINS["course"])
    build = time.perf_counter() - started
    assert build < 0.2
    plane = HexapodSim(RACE_BODY)

    def best_of_three(sim: HexapodSim) -> float:
        best = math.inf
        for _ in range(3):
            started = time.perf_counter()
            sim.rollout(tripod, 15.0)
            best = min(best, time.perf_counter() - started)
        return best

    plane_time, course_time = best_of_three(plane), best_of_three(course)
    print(f"\n15 s tripod rollout: plane {plane_time * 1000:.1f} ms, course "
          f"{course_time * 1000:.1f} ms ({course_time / plane_time:.3f} x), build {build * 1000:.1f} ms")
    assert course_time <= 1.25 * plane_time


# --- T25 --------------------------------------------------------------------


def test_lane_measures_the_lane_the_robot_needs() -> None:
    still = _Still()
    # The race body is 1.200 m wide at spawn; lying still, its 45 deg knees
    # sag 0.17 rad under ARIEL's soft servo and the feet splay 6.5 mm per
    # side (1.213 m). The short body's knee-0 legs do not sag.
    race = HexapodSim(RACE_BODY)
    mujoco.mj_resetData(race.model, race.data)
    mujoco.mj_forward(race.model, race.data)
    forward, left = race._heading()
    assert 2 * race._lateral_extent(race.data.xpos[race.core_body][:2], left) == pytest.approx(
        1.20, abs=1e-9,
    )
    assert race.rollout(still, measure_lane=True).lane == pytest.approx(1.20, abs=0.02)
    assert HexapodSim(RACE_BODY, TERRAINS["course"]).rollout(
        still, measure_lane=True,
    ).lane == pytest.approx(1.20, abs=0.02)
    # Exactly: twice the widest excursion, at t = 0 or after any control
    # step, of any corner of any robot box from the start line along the
    # t = 0 left vector (recomputed here from geom_aabb); the robot sags
    # while it lies still, so the lane is wider than at spawn.
    mujoco.mj_resetData(race.model, race.data)
    mujoco.mj_forward(race.model, race.data)
    origin = race.data.xpos[race.core_body][:2].copy()
    widest = [np.abs((_robot_corners(race)[:, :2] - origin) @ left).max()]

    def widen(s: HexapodSim) -> None:
        widest.append(np.abs((_robot_corners(s)[:, :2] - origin) @ left).max())

    sagged = race.rollout(still, on_step=widen, measure_lane=True)
    # The sim projects the corners with np.einsum, this recomputation with
    # a matmul: the same products summed in another order, so float
    # resolution, not bitwise (an exact lane is 1e-16, the sag 1e-3).
    assert sagged.lane == pytest.approx(2 * max(widest), abs=1e-12)
    assert sagged.lane > 1.2 + 1e-3
    # Measuring reads positions only: the state is untouched.
    data = race.data
    before = (data.qpos.copy(), data.qvel.copy(), data.time, data.ncon, data.geom_xpos.copy())
    race._lateral_extent(origin, left)
    after = (data.qpos.copy(), data.qvel.copy(), data.time, data.ncon, data.geom_xpos.copy())
    for a, b in zip(before, after, strict=True):
        np.testing.assert_array_equal(a, b)
    short = HexapodSim()
    assert short.rollout(still, measure_lane=True).lane == pytest.approx(0.80, abs=2e-3)
    moved = short.rollout(still, on_step=_teleport(x=-0.5), measure_lane=True)
    assert moved.lane == pytest.approx(2 * (0.5 + 0.4), abs=2e-3)
    # The lane is the widest excursion, not the final one.
    back = short.rollout(still, on_step=lambda s: (_teleport(x=-0.5)(s), _teleport(x=0.0)(s)
                                                   if s.data.time >= 5.0 else None), measure_lane=True)
    assert back.lane == pytest.approx(2 * (0.5 + 0.4), abs=2e-3)

    plain = short.rollout(still)
    assert plain.lane is None
    measured = short.rollout(still, measure_lane=True)
    assert replace(measured, lane=None) == plain  # measuring changes nothing else
    assert measured.to_dict()["lane"] == measured.lane
    assert "lane" in plain.to_dict()
    old_record = {k: v for k, v in plain.to_dict().items() if k not in ("lane", "fitness", "speed")}
    assert RolloutResult(**old_record) == plain
    assert RolloutResult.__dataclass_fields__["lane"].default is None


# --- scenarios on the course (T20-T24) --------------------------------------

# The model arrays a course scenario writes or could disturb; a rollout must
# leave every one bit-exactly as it found it (course_design.md 4.3; S14 adds
# the slab colours).
COURSE_ARRAYS = (
    "geom_friction", "geom_condim", "geom_pos", "geom_quat", "geom_size", "geom_aabb",
    "geom_rbound", "geom_priority", "geom_rgba", "qpos0",
)
PERTURBED = Scenario(
    course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7), course_torsional=(0.05, 0.01, 0.02),
    ramp_angle_deg=12.0, ramp_run=0.4, ramp_at=1.3, friction_scale=0.8,
)


def _floor_boxes(sim: HexapodSim) -> dict[str, int]:
    """Floor geom id by name (``floor``, ``floor_k``, ``ramp_up``, ``ramp_down``)."""
    return {sim.model.geom(int(g)).name: int(g) for g in floor_geom_ids(sim.model)}


def _snapshot(sim: HexapodSim) -> dict[str, np.ndarray]:
    return {name: getattr(sim.model, name).copy() for name in COURSE_ARRAYS}


def _assert_same_arrays(sim: HexapodSim, snapshot: dict[str, np.ndarray]) -> None:
    for name in COURSE_ARRAYS:
        np.testing.assert_array_equal(getattr(sim.model, name), snapshot[name], err_msg=name)


# --- T20 --------------------------------------------------------------------


def test_scenarios_are_restored_bit_exactly_on_the_course(tripod: OscillatorController) -> None:
    course = _stepped_course()
    sim = HexapodSim(terrain=course, config=SimConfig(foot_friction_scale=0.5))
    model = sim.model
    boxes = _floor_boxes(sim)
    before = _snapshot(sim)
    nominal_layout = course_layout(course, foot_scale=0.5)
    assert sim._course_layout == nominal_layout
    nominal = sim.rollout(tripod)
    _assert_same_arrays(sim, before)

    seen: dict[str, object] = {}

    def look(s: HexapodSim) -> None:
        seen.setdefault("layout", s._course_layout)
        seen.setdefault("back_pad", model.geom_friction[boxes["floor"]].copy())
        seen.setdefault("ramp_z", model.geom_pos[[boxes[n] for n in RAMP_GEOMS], 2].copy())
        seen.setdefault("feet", model.geom_priority[s._feet].copy())

    perturbed = sim.rollout(tripod, scenario=PERTURBED, on_step=look)
    # During the rollout the model held the scenario: slot 0 = surface 2
    # (sliding 0.7 x the 0.5 pad, torsional 0.02), the ramp up at 1.3 m.
    assert seen["layout"] == course_layout(course, PERTURBED, foot_scale=0.5)
    np.testing.assert_allclose(seen["back_pad"], [0.35, 0.02, 0.0001])
    assert (seen["ramp_z"] > RAMP_PARK_Z + 4.9).all()
    assert (seen["feet"] == 0).all()
    assert perturbed != nominal
    # Afterwards every array is back to the bit, and so is the nominal result.
    _assert_same_arrays(sim, before)
    assert sim._course_layout == nominal_layout
    assert sim.rollout(tripod) == nominal
    assert sim.rollout(tripod, scenario=NOMINAL) == nominal

    # The restore runs on the way out of a failing rollout too.
    def boom(s: HexapodSim) -> None:
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        sim.rollout(tripod, scenario=PERTURBED, on_step=boom)
    _assert_same_arrays(sim, before)
    assert sim.rollout(tripod) == nominal


# --- T21 --------------------------------------------------------------------


def test_scenario_permutation_moves_condim_step_and_spawn() -> None:
    course = _stepped_course()  # (linoleum, carpet 3 mm high, flat)
    sim = HexapodSim(terrain=course)
    model = sim.model
    boxes = _floor_boxes(sim)
    linoleum, carpet, flat = (TERRAINS[name] for name in ("linoleum", "carpet", "flat"))

    def lowest_corner() -> float:
        mujoco.mj_resetData(model, sim.data)
        mujoco.mj_forward(model, sim.data)
        return float(_robot_corner_zs(sim).min())

    # The nominal spawn clears the 3 mm carpet of slot 1 too (spawn_height
    # takes the highest slot within 1 m), so it is 1.3 cm above slot 0.
    nominal_corner = lowest_corner()
    assert nominal_corner == pytest.approx(0.003 + 0.01, abs=1e-9)

    def surface(name: str) -> tuple[list[float], int]:
        g = boxes[name]
        return model.geom_friction[g].tolist(), int(model.geom_condim[g])

    def top(name: str) -> float:
        return float(model.geom_pos[boxes[name], 2] + COURSE_SLAB_M / 2)

    def expected(section: Terrain) -> tuple[list[float], int]:
        return [section.friction, section.torsional, section.rolling], section.condim

    sim._apply_course(Scenario(course_order=(1, 0, 2)))
    assert surface("floor_0") == expected(carpet)  # condim 4, torsional 0.02
    assert top("floor_0") == pytest.approx(0.003, abs=1e-12)  # the step moved with it
    assert surface("floor_1") == expected(linoleum)
    assert top("floor_1") == pytest.approx(0.0, abs=1e-12)
    assert surface("floor_2") == expected(flat)
    assert surface("floor_3") == expected(carpet)  # periodic
    assert top("floor_3") == pytest.approx(0.003, abs=1e-12)
    assert surface("floor") == expected(carpet)  # the back pad is slot 0 too
    assert top("floor") == pytest.approx(0.003, abs=1e-12)
    # The parked ramp carries the surface of the slot under its foot
    # (ramp_at 1.0 -> slot 1 -> linoleum now).
    assert surface("ramp_up") == expected(linoleum)
    assert surface("ramp_down") == expected(linoleum)
    # The spawn follows the envelope's maximum within 1 m of the start line
    # (surface_design.md 3.3): the nominal spawn already clears the carpet in
    # slot 1, so the carpet moving into slot 0 lifts nothing (the old slot-0
    # rule over-lifted it by the step); the lowest corner is 1 cm above it.
    assert model.qpos0[2] == sim._qpos0_z
    assert lowest_corner() - nominal_corner == pytest.approx(0.0, abs=1e-9)
    floor_under_core = float(sim.floor_height([[0.0, 0.0]])[0])
    assert lowest_corner() - floor_under_core == pytest.approx(0.010, abs=1e-9)

    # A band applies per surface index and replaces friction_scale.
    sim._apply_course(Scenario(course_order=(1, 0, 2), course_friction=(0.3, 1.2, 0.7),
                               friction_scale=0.5))
    assert [surface(f"floor_{k}")[0][0] for k in range(3)] == [1.2, 0.3, 0.7]
    assert [surface(f"floor_{k}")[0][1] for k in range(3)] == [0.02, 0.005, 0.005]
    # Without the band the scale multiplies the nominal values.
    sim._apply_course(Scenario(course_order=(1, 0, 2), friction_scale=0.5))
    assert [surface(f"floor_{k}")[0][0] for k in range(3)] == pytest.approx([0.45, 0.2, 0.5])
    sim._apply_course(Scenario(course_torsional=(0.05, 0.01, 0.02)))
    assert [surface(f"floor_{k}")[0][1] for k in range(3)] == [0.05, 0.01, 0.02]
    assert [surface(f"floor_{k}")[0][0] for k in range(3)] == [0.4, 0.9, 1.0]
    assert [surface(f"floor_{k}")[1] for k in range(3)] == [3, 4, 3]

    # Bad scenarios are refused before a float is written.
    sim._apply_course(NOMINAL)
    before = _snapshot(sim)
    for bad, message in (
        (Scenario(course_order=(0, 0, 1)), "permutation"),
        (Scenario(course_order=(0, 1)), "permutation"),
        (Scenario(course_order=(0, 1, 2, 3)), "permutation"),
        (Scenario(course_friction=(0.3, 1.2)), "course_friction"),
        (Scenario(course_torsional=(0.01,) * 4), "course_torsional"),
        (Scenario(ramp_at=0.5), "ramp_at"),
    ):
        with pytest.raises(ValueError, match=message):
            sim._apply_course(bad)
        with pytest.raises(ValueError, match=message):
            sim.rollout(_Still(), scenario=bad)
        _assert_same_arrays(sim, before)


# --- T22 --------------------------------------------------------------------


def test_course_fields_are_ignored_on_other_floors(tripod: OscillatorController) -> None:
    plain = Scenario(friction_scale=0.9, phase=0.3)
    with_course = replace(
        plain, course_order=(2, 0, 1), course_friction=(0.3, 1.2, 0.7),
        course_torsional=(0.05, 0.01, 0.02), ramp_angle_deg=12.0, ramp_run=0.4, ramp_at=1.3,
    )
    assert with_course != plain
    for name in ("flat", "carpet"):
        sim = HexapodSim(terrain=TERRAINS[name])
        before = _snapshot(sim)
        seen = []
        expected = sim.rollout(
            tripod, scenario=plain, on_step=lambda s: seen.append(float(s.model.geom_friction[s._floor, 0])),
        )
        assert sim.rollout(tripod, scenario=with_course) == expected
        assert seen[0] == pytest.approx(TERRAINS[name].friction * 0.9)
        _assert_same_arrays(sim, before)
        assert sim._course_layout is None


# --- T23 --------------------------------------------------------------------


def test_foot_friction_scale_folds_into_every_section(tripod: OscillatorController) -> None:
    course = TERRAINS["course"]
    sim = HexapodSim(terrain=course, config=SimConfig(foot_friction_scale=0.5))
    model = sim.model
    boxes = _floor_boxes(sim)
    sections = course.sections

    def sliding(name: str) -> float:
        return float(model.geom_friction[boxes[name], 0])

    for k in range(50):
        assert sliding(f"floor_{k}") == pytest.approx(0.5 * sections[k % 3].friction)
        assert model.geom_condim[boxes[f"floor_{k}"]] == sections[k % 3].condim
        assert model.geom_friction[boxes[f"floor_{k}"], 1] == sections[k % 3].torsional
    assert sliding("floor") == pytest.approx(0.5 * 0.4)
    for name in RAMP_GEOMS:  # the nominal ramp foot at 1 m rests in slot 1 (carpet)
        assert sliding(name) == pytest.approx(0.5 * 0.9)
        assert model.geom_condim[boxes[name]] == 4
    # The feet stay priority 0 with their built friction (the floor's wins).
    assert (model.geom_priority[sim._feet] == 0).all()
    assert (model.geom_friction[sim._feet] == model.geom_friction[sim._belly[0]]).all()
    seen: set[tuple[str, float, int]] = set()

    def collect(s: HexapodSim) -> None:
        for g1, g2, mu, dim, _ in _contacts(s):
            if g1 in s._feet and s._is_floor[g2]:
                seen.add((model.geom(g2).name, round(mu, 9), dim))
            elif g2 in s._feet and s._is_floor[g1]:
                seen.add((model.geom(g1).name, round(mu, 9), dim))

    sim.rollout(tripod, on_step=lambda s: (_teleport(y=0.85)(s), collect(s)))
    assert {("floor_0", 0.2, 3), ("floor_1", 0.45, 4)} <= seen
    assert all(mu in (0.2, 0.45, 0.5) for _, mu, _ in seen)

    # A uniform override (replay --friction) reaches all 53 geoms, times the
    # pad scale, and keeps every section's condim and torsional friction.
    sim.set_friction(0.5)
    assert all(sliding(name) == pytest.approx(0.25) for name in boxes)
    assert [model.geom_condim[boxes[f"floor_{k}"]] for k in range(3)] == [3, 4, 3]
    assert [model.geom_friction[boxes[f"floor_{k}"], 1] for k in range(3)] == [0.005, 0.02, 0.005]
    assert (model.geom_priority[sim._feet] == 0).all()
    assert (model.geom_priority[list(boxes.values())] == 1).all()
    overridden = _snapshot(sim)
    # A scenario band replaces the override for its rollout, a scale
    # multiplies it; both restore the override afterwards.
    during: dict[str, list[float]] = {}

    def look(key: str):  # noqa: ANN202
        return lambda s: during.setdefault(key, [sliding(f"floor_{k}") for k in range(3)])

    sim.rollout(tripod, scenario=Scenario(course_friction=(0.3, 1.2, 0.7)), on_step=look("band"))
    sim.rollout(tripod, scenario=Scenario(friction_scale=0.8), on_step=look("scale"))
    assert during["band"] == pytest.approx([0.15, 0.6, 0.35])
    assert during["scale"] == pytest.approx([0.2, 0.2, 0.2])
    _assert_same_arrays(sim, overridden)
    with pytest.raises(ValueError, match="friction"):
        sim.set_friction(0.0)
    _assert_same_arrays(sim, overridden)

    # Single floors keep the priority-2 feet (the existing behaviour).
    linoleum = HexapodSim(terrain=TERRAINS["linoleum"], config=SimConfig(foot_friction_scale=0.5))
    assert (linoleum.model.geom_priority[linoleum._feet] == 2).all()
    assert linoleum.model.geom_friction[linoleum._feet[0], 0] == pytest.approx(0.2)


# --- T24 --------------------------------------------------------------------


def test_race_clock_is_horizontal_on_the_ramp(
    tripod: OscillatorController, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(simulation, "RACE_DISTANCE", 1.5)
    course = replace(TERRAINS["course"], ramp_angle_deg=15.0, ramp_run=0.4, ramp_at=1.0)  # 1.0-1.8 m
    sim = HexapodSim(terrain=course)
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    start = data.xpos[sim.core_body][:2].copy()
    forward, _ = sim._heading()
    spawn_z = float(data.qpos[2])
    # Carry the robot along the course 15 cm above the profile, 5 mm of
    # horizontal distance per control step (positions only: the velocity
    # is zeroed, so nothing drifts between the teleports).
    step_y, lift = 0.005, 0.15
    ahead: list[float] = []  # what the race check saw at each control step
    path: list[float] = []  # path[i]: distance along the profile to y = step_y (i + 1)

    def carry(s: HexapodSim) -> None:
        ahead.append(float((s.data.xpos[s.core_body][:2] - start) @ forward))
        y_old, y_new = step_y * len(path), step_y * (len(path) + 1)
        z_old, z_new = (float(s.floor_height([[0.0, y]])[0]) for y in (y_old, y_new))
        path.append((path[-1] if path else 0.0) + math.hypot(y_new - y_old, z_new - z_old))
        s.data.qpos[0:3] = (0.0, y_new, spawn_z + z_new + lift)
        s.data.qvel[:] = 0.0

    result = sim.rollout(_Still(), on_step=carry)
    assert not result.failed
    crossed = next(i for i, distance in enumerate(ahead) if distance >= 1.5)
    assert ahead[crossed] == pytest.approx(1.5, abs=1e-9)
    assert result.time_to_3m == pytest.approx((crossed + 1) * sim.control_dt, abs=1e-9)
    # The horizontal distance crossed later than the slope length: at 1.5 m
    # the robot is 0.5 m up the 15 deg slope, 0.5 (1 / cos 15 deg - 1) =
    # 1.7 cm of path more than the tape, which the slope-length rule would
    # have credited 3-4 control steps earlier (the whole ramp adds 2.8 cm).
    cos_a = math.cos(math.radians(15.0))
    assert path[crossed - 1] == pytest.approx(1.0 + 0.5 / cos_a, abs=1e-9)
    assert path[-1] - step_y * len(path) == pytest.approx(0.8 / cos_a - 0.8, abs=1e-9)
    along_slope = next(i for i, distance in enumerate(path) if distance >= 1.5) + 1
    assert 3 <= crossed - along_slope <= 4
    assert result.time_to_3m > (along_slope + 1) * sim.control_dt

    # Walking off the end of a (tiny) course after the finish keeps the race
    # time, as on the rugged floor (test_walking_off_the_floor_after_the_finish...).
    monkeypatch.setattr(simulation, "COURSE_AHEAD_M", TERRAIN_EDGE_MARGIN + 0.05)
    monkeypatch.setattr(simulation, "RACE_DISTANCE", 0.02)
    fell = HexapodSim(terrain=_all_flat_course()).rollout(tripod)
    assert fell.off_terrain
    assert fell.failed and fell.fitness == FAILURE_FITNESS
    assert fell.time_to_3m is not None
    assert fell.time_to_3m < fell.duration


# --- CLI: a course trains randomised and replays with --friction -------------


def test_cli_trains_a_randomised_course(tmp_path: Path) -> None:
    """``--terrains course --randomize``: the scenarios reach the course
    rollouts (the interim preflight guard of task 3 is gone) and the
    validation set is recorded with ``Scenario.to_dict``."""
    args = ["--out", str(tmp_path), "--name", "rc", "--terrains", "course",
            "--randomize", "--randomize-samples", "1",
            "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main(args) == 0
    record = json.loads((tmp_path / "rc" / "best.json").read_text())
    assert set(record["terrains"]) == {"course#0", "course#1"}
    scenarios = [Scenario.from_dict(d) for d in record["validation_scenarios"]]
    assert scenarios[0] == NOMINAL
    assert scenarios[1].friction_scale != 1.0
    assert scenarios[1].course_order == ()  # course draws arrive with task 5
    course = EvalSpec(HexapodConfig(), (TERRAINS["course"],))
    preflight(course, EvolutionConfig(randomization=Randomization()))
    preflight(course, EvolutionConfig(friction_range=(0.3, 1.2)))


def test_cli_random_frictions_still_train_on_a_course(tmp_path: Path) -> None:
    """The flat random-friction floors are a separate sim with
    ``scenarios == ()``; a course run can add them."""
    args = ["--out", str(tmp_path), "--name", "ok", "--terrains", "course",
            "--randomize-friction", "0.3", "1.2", "--friction-samples", "1",
            "--generations", "1", "--popsize", "4", "--workers", "1"]
    assert evolve_module.main(args) == 0
    record = json.loads((tmp_path / "ok" / "best.json").read_text())
    assert "course" in record["terrains"]
    assert record["spec"]["terrains"][0]["name"] == "course"


def test_replay_applies_a_friction_override_on_a_course(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """replay ``--friction`` on a course is the uniform override of every
    section (``HexapodSim.set_friction``); the row prints like any other."""
    run_dir = tmp_path / "run"
    evolve(EvalSpec(HexapodConfig(), (TERRAINS["flat"],)),
           EvolutionConfig(generations=1, popsize=4, seed=2), run_dir)
    capsys.readouterr()  # drop the run's own generation line
    assert replay.main([str(run_dir), "--terrains", "flat", "course", "--friction", "0.5"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    rows = [line for line in captured.out.splitlines() if line.split()[:1] in (["flat"], ["course"])]
    assert len(rows) == 2
    assert replay.main([str(run_dir), "--terrains", "course", "--friction", "-1"]) == 2
    assert capsys.readouterr().err.startswith("error:")


# --- T48 (experiments/surface_design.md 8, task S2) ---------------------------

# The lab world (surface_design.md 4.1-4.4, 3.4): the 53 floor geoms of the
# generic course, plus the bumpy mat as ONE static body ``bumpmat`` holding
# every strip box and one convex mesh hull per bump (three mesh assets, one
# per bump size), built once at its nominal place and moved at runtime by
# ``body_pos`` / ``body_quat``; and a plateau box ``ramp_top`` in a static
# body of its own only when the nominal ramp has a plateau. The numbers are
# literals: the ``bumpmat`` preset's triple, 18 strips x 2 patches, 30
# bumps per strip.
MAT_FRICTION = (0.7, 0.01, 0.0001)
MAT_CONDIM = 4
MAT_STRIPS, MAT_BUMPS = 36, 1080
MAT_SLOT_Y = 2.0  # the mat is section 2 of the lab course: slot 2 starts at 2 m


def _lab_patch() -> BumpPatch:
    """The pure layout the lab's mat body is built from: patch 0 over the
    mat's slot, patch 1 one period (three 1 m sections) further."""
    mat = TERRAINS["lab"].sections[2]
    return bump_patch_geometry(
        BUMP_PATTERNS[mat.bumps], mat.bump_strips, mat.bump_seed, mat.bump_patches,
        1.0, COURSE_BUMP_WIDTH_M, 3.0,
    )


def _rays(sim: HexapodSim, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``_ray_down`` over (N, 2) points: the heights and the hit geom ids."""
    hits = [_ray_down(sim, float(x), float(y)) for x, y in np.asarray(points, dtype=float)]
    return np.array([z for z, _ in hits]), np.array([g for _, g in hits])


def test_lab_world_builds_the_mat_body(tripod: OscillatorController) -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model, data = sim.model, sim.data
    assert model.nhfield == 0
    assert model.nmesh == 3
    ids = floor_geom_ids(model)
    assert [model.geom(int(g)).name for g in ids] == list(FLOOR_NAMES)  # 53, as on `course`

    # Every strip and bump of the pure layout is a geom of the one static
    # body ``bumpmat`` (no joints, a child of the world), priority 1 with the
    # mat's friction triple and condim, outside ``floor_geom_ids``.
    patch = _lab_patch()
    assert (len(patch.strip_pos), len(patch.bump_pos)) == (MAT_STRIPS, MAT_BUMPS)
    mat = bump_geom_ids(model)
    assert isinstance(mat, np.ndarray)
    assert mat.shape == (MAT_STRIPS + MAT_BUMPS,)
    assert not set(mat.tolist()) & set(ids.tolist())
    assert not any(model.geom(int(g)).name.startswith(simulation.ROBOT_PREFIX) for g in mat)
    body = model.body(BUMP_BODY).id
    assert set(model.geom_bodyid[mat].tolist()) == {body}
    assert model.body_geomnum[body] == len(mat)
    assert model.body_parentid[body] == 0
    assert model.body_jntnum[body] == 0
    assert model.body_dofnum[body] == 0
    assert np.all(model.geom_priority[mat] == 1)
    np.testing.assert_array_equal(model.geom_friction[mat], [MAT_FRICTION] * len(mat))
    assert np.all(model.geom_condim[mat] == MAT_CONDIM)
    strips, bumps = mat[:MAT_STRIPS], mat[MAT_STRIPS:]
    assert [model.geom(int(g)).name for g in strips] == [
        f"bumpmat_strip_{i}" for i in range(MAT_STRIPS)
    ]
    assert [model.geom(int(g)).name for g in bumps] == [
        f"bumpmat_bump_{i}" for i in range(MAT_BUMPS)
    ]
    assert np.all(model.geom_type[strips] == mujoco.mjtGeom.mjGEOM_BOX)
    assert np.all(model.geom_type[bumps] == mujoco.mjtGeom.mjGEOM_MESH)
    np.testing.assert_array_equal(model.geom_size[strips], patch.strip_size)
    np.testing.assert_array_equal(model.geom_pos[strips], patch.strip_pos)
    np.testing.assert_array_equal(model.geom_quat[strips], [[1.0, 0.0, 0.0, 0.0]] * MAT_STRIPS)
    # One mesh asset per bump size (the hull of ``bump_vertices``), each bump
    # referencing its size's asset. MuJoCo recentres a mesh and folds the
    # shift into geom_pos / geom_quat, so the bumps are checked by rays.
    assert [model.mesh(i).name for i in range(3)] == [f"bumpmat_hull_{i}" for i in range(3)]
    np.testing.assert_array_equal(model.geom_dataid[bumps], patch.bump_asset)
    assert np.bincount(model.geom_dataid[bumps]).tolist() == [360, 360, 360]
    assert model.mesh_vertnum.tolist() == [len(vertices) for vertices in patch.assets]
    # The body origin: x = 0, the start of the mat's slot, the slab top (the
    # groove floor, 2 mm under the walking base); unrotated.
    np.testing.assert_array_equal(model.body_pos[body], [0.0, MAT_SLOT_Y, SLAB])
    np.testing.assert_array_equal(model.body_quat[body], [1.0, 0.0, 0.0, 0.0])
    # The mat is the only extra static body: floors, ramps, bumpmat, then the robot.
    static = [
        b for b in range(1, model.nbody)
        if model.body_parentid[b] == 0 and model.body_jntnum[b] == 0
    ]
    assert [model.body(b).name for b in static] == [*FLOOR_NAMES, BUMP_BODY]

    # Rays: at every bump centre the hull's exact apex (the walking base, 3
    # mm, plus the bump's own height); on a strip between two bump positions
    # the strip top; in a groove the slab 2 mm down (floor_2 / floor_5); off
    # the lane and on the third occurrence of the mat slot the bare slab.
    # (The robot is moved 5 m to the side so no ray hits it.)
    _place(sim, 5.0, 0.0)
    centres = patch.bump_pos[:, :2] + model.body_pos[body, :2]
    zs, hits = _rays(sim, centres)
    np.testing.assert_allclose(zs, 0.003 + patch.bump_size[:, 0], atol=1e-8)
    assert hits.tolist() == bumps.tolist()
    floors = {k: model.geom(f"floor_{k}").id for k in (2, 4, 5, 7, 8)}
    zs, hits = _rays(sim, np.column_stack([np.zeros(MAT_STRIPS), patch.strip_pos[:, 1] + MAT_SLOT_Y]))
    np.testing.assert_allclose(zs, 0.003, atol=1e-12)
    assert hits.tolist() == strips.tolist()
    groove = MAT_SLOT_Y + 0.005 + 0.055  # between strips 0 and 1 of patch 0
    zs, hits = _rays(sim, [(0.0, groove), (0.0, groove + 3.0), (0.8, 2.5), (0.0, 8.5)])
    np.testing.assert_allclose(zs, SLAB, atol=1e-12)
    assert hits.tolist() == [floors[2], floors[5], floors[2], floors[8]]

    # The body moves at runtime: body_pos y + 2 m puts patch 0 over slot 4
    # and patch 1 over slot 7 (turf, slab 8 mm); the apexes of the large and
    # medium bumps (10 / 12 mm) still show above it and the old places read
    # the bare mat slab. A 180 deg body_quat about z then mirrors the patches
    # through the origin. set_payload's mj_setConst keeps both.
    tall = np.flatnonzero(patch.bump_size[:, 0] >= 0.007)[::7]
    local = patch.bump_pos[tall, :2]
    apex = 0.003 + patch.bump_size[tall, 0]
    moved = np.array([0.0, MAT_SLOT_Y + 2.0])
    model.body_pos[body] = [*moved, SLAB]
    mujoco.mj_forward(model, data)
    zs, hits = _rays(sim, local + moved)
    np.testing.assert_allclose(zs, apex, atol=1e-8)
    assert hits.tolist() == bumps[tall].tolist()
    zs, hits = _rays(sim, local + [0.0, MAT_SLOT_Y])
    np.testing.assert_allclose(zs, SLAB, atol=1e-12)
    assert set(hits.tolist()) <= {floors[2], floors[5]}
    model.body_quat[body] = [0.0, 0.0, 0.0, 1.0]
    mujoco.mj_forward(model, data)
    zs, hits = _rays(sim, moved - local)
    np.testing.assert_allclose(zs, apex, atol=1e-8)
    assert hits.tolist() == bumps[tall].tolist()
    zs, hits = _rays(sim, local + moved)
    np.testing.assert_allclose(zs, 0.008, atol=1e-12)
    assert set(hits.tolist()) <= {floors[4], floors[7]}
    sim.set_payload(0.0)  # mj_setConst (it also puts the robot back at qpos0)
    _place(sim, 5.0, 0.0)
    np.testing.assert_array_equal(model.body_pos[body], [*moved, SLAB])
    np.testing.assert_array_equal(model.body_quat[body], [0.0, 0.0, 0.0, 1.0])
    zs, hits = _rays(sim, moved - local)
    np.testing.assert_allclose(zs, apex, atol=1e-8)
    assert hits.tolist() == bumps[tall].tolist()
    model.body_pos[body] = [0.0, MAT_SLOT_Y, SLAB]
    model.body_quat[body] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)
    zs, hits = _rays(sim, local + [0.0, MAT_SLOT_Y])
    np.testing.assert_allclose(zs, apex, atol=1e-8)
    assert hits.tolist() == bumps[tall].tolist()

    # The default arena holds the mat (surface_design.md 4.8): a 15 s rollout
    # on the lab course raises no MuJoCo warning and uses a fraction of it.
    result = sim.rollout(tripod)
    assert not result.diverged
    assert np.all(data.warning.number == 0)
    assert data.maxuse_arena < model.narena / 4

    # The generic course builds no mat body and no mesh (T43 pins its bodies).
    course = HexapodSim(terrain=TERRAINS["course"]).model
    assert floor_geom_ids(course).shape == (53,)
    assert bump_geom_ids(course).shape == (0,)
    assert mujoco.mj_name2id(course, mujoco.mjtObj.mjOBJ_BODY, BUMP_BODY) == -1
    assert course.nmesh == 0


def test_plateau_builds_a_ramp_top_body_written_by_name(tripod: OscillatorController) -> None:
    # A nominal ramp_top > 0 adds one static body ``ramp_top`` with one box
    # (surface_design.md 3.4): the plateau at the crest height from the top
    # of the up slope, carrying the surface under the foot, the 54th floor
    # geom; a rollout then writes the 51 slabs and the three ramp boxes by
    # name (``_write_course``), and the nominal poses come back afterwards.
    course = _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3, ramp_top=0.5)
    sim = HexapodSim(terrain=course)
    model = sim.model
    ids = floor_geom_ids(model)
    assert ids.shape == (54,)
    assert [model.geom(int(g)).name for g in ids] == [*FLOOR_NAMES, RAMP_TOP_GEOM]
    assert bump_geom_ids(model).shape == (0,)
    assert model.nmesh == 0
    top = int(ids[-1])
    body = int(model.geom_bodyid[top])
    assert model.body(body).name == RAMP_TOP_GEOM
    assert model.body_geomnum[body] == 1
    assert model.body_parentid[body] == 0
    assert model.body_jntnum[body] == 0
    box = ramp_top_box(10.0, 0.4, 1.3, 0.003, 0.5)
    np.testing.assert_allclose(model.geom_pos[top], box.pos, atol=1e-15)
    np.testing.assert_array_equal(model.geom_quat[top], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(model.geom_size[top], box.size, atol=1e-15)
    assert model.geom_type[top] == mujoco.mjtGeom.mjGEOM_BOX
    assert model.geom_priority[top] == 1
    assert model.geom_sameframe[top] == 0
    assert _surface_of(model, top) == _expected_surface(course.sections[1])  # carpet under the foot
    assert model.geom_rbound[top] == pytest.approx(float(np.linalg.norm(box.size)))
    np.testing.assert_allclose(model.geom_aabb[top], [0.0, 0.0, 0.0, *box.size])
    # The plateau is a real collision surface at the crest height.
    mujoco.mj_forward(model, sim.data)
    crest = 0.003 + 0.4 * math.tan(math.radians(10.0))
    z, hit = _ray_down(sim, 0.0, 1.3 + 0.4 + 0.25)
    assert z == pytest.approx(crest, abs=1e-12)
    assert hit == top
    assert sim.floor_height([[0.0, 1.95]])[0] == pytest.approx(crest, abs=1e-12)
    # Without a nominal plateau no such body exists (53 geoms: the lab and
    # a ramped course alike).
    for terrain in (TERRAINS["lab"], _stepped_course(ramp_angle_deg=10.0, ramp_run=0.4, ramp_at=1.3)):
        other = HexapodSim(terrain=terrain).model
        assert floor_geom_ids(other).shape == (53,)
        assert mujoco.mj_name2id(other, mujoco.mjtObj.mjOBJ_BODY, RAMP_TOP_GEOM) == -1

    arrays = (
        "geom_pos", "geom_quat", "geom_size", "geom_friction", "geom_condim", "geom_rbound",
        "geom_aabb",
    )
    nominal = {name: getattr(model, name)[ids].copy() for name in arrays}
    scenario = Scenario(course_order=(2, 0, 1), ramp_angle_deg=7.0, ramp_at=1.6)
    seen: dict[str, np.ndarray] = {}

    def capture(s: HexapodSim) -> None:
        if 1.0 <= s.data.time < 1.02 and not seen:
            seen.update({name: getattr(s.model, name)[ids].copy() for name in arrays})

    sim.rollout(tripod, scenario=scenario, on_step=capture)
    assert seen
    # The 51 slabs (the pad = slot 0, floor_k = slot k) follow the permutation.
    order = (2, 0, 1)
    sections = [course.sections[order[0]], *(course.sections[order[k % 3]] for k in range(50))]
    np.testing.assert_allclose(
        seen["geom_pos"][:51, 2], [s.height - COURSE_SLAB_M / 2 for s in sections], atol=1e-15,
    )
    assert seen["geom_condim"][:51].tolist() == [s.condim for s in sections]
    np.testing.assert_array_equal(
        seen["geom_friction"][:51], [(s.friction, s.torsional, s.rolling) for s in sections],
    )
    # The ramp foot at 1.6 m lies in slot 1, which holds surface 0 (linoleum,
    # height 0): the three boxes at the scenario's ramp on base 0, with the
    # nominal 0.5 m plateau, carrying linoleum.
    up, down = ramp_boxes(7.0, 0.4, 1.6, 0.0, 0.5)
    plateau = ramp_top_box(7.0, 0.4, 1.6, 0.0, 0.5)
    for row, expected in zip((51, 52, 53), (up, down, plateau)):
        np.testing.assert_allclose(seen["geom_pos"][row], expected.pos, atol=1e-15)
        np.testing.assert_allclose(seen["geom_quat"][row], expected.quat, atol=1e-15)
        np.testing.assert_allclose(seen["geom_size"][row], expected.size, atol=1e-15)
        assert seen["geom_rbound"][row] == pytest.approx(float(np.linalg.norm(expected.size)))
        np.testing.assert_allclose(seen["geom_aabb"][row], [0.0, 0.0, 0.0, *expected.size])
        assert tuple(seen["geom_friction"][row]) == (0.4, 0.005, 0.0001)
        assert seen["geom_condim"][row] == 3
    # up slope, plateau, down slope in that order along +y: the plateau moves the down box.
    assert seen["geom_pos"][51, 1] < seen["geom_pos"][53, 1] < seen["geom_pos"][52, 1]
    assert seen["geom_pos"][52, 1] - seen["geom_pos"][51, 1] == pytest.approx(0.4 + 0.5 - 2 * 0.05 * math.sin(math.radians(7.0)))
    for name, before in nominal.items():
        np.testing.assert_array_equal(getattr(model, name)[ids], before)


# --- T49-T54 (experiments/surface_design.md 8, task S3) -----------------------

# The simulator on the lab course (surface_design.md 3.3, 4.4-4.6): the mat
# geoms are floor for the foot switches, the floor-height function is the
# windowed envelope the rays confirm, the clearance is measured to the apex
# plane over a patch and to the bare slab elsewhere, and a scenario's
# bump_shift / bump_softness / ramp_offset / per-surface bands are written
# into the model for one rollout and restored bit-exactly: the mat body's
# pose, the mat rows of friction / condim, the bump rows of solref / solimp
# and the generalised qpos0 shift join the nine course arrays.
LAB_ARRAYS = (*COURSE_ARRAYS, "body_pos", "body_quat", "geom_solref", "geom_solimp")


def _lab_perturbed() -> Scenario:
    """Every course field at once on the lab course (the counterpart of
    ``PERTURBED``; built on demand so the module imports without the fields)."""
    return Scenario(
        course_order=(2, 0, 1), course_friction=(0.3, 0.5, 0.9),
        course_torsional=(0.01, 0.03, 0.02), ramp_angle_deg=12.0, ramp_run=0.45,
        ramp_offset=0.1, bump_shift=(0.3, 0.7, 1), bump_softness=1.0, friction_scale=0.8,
    )


# MuJoCo's defaults, which the rigid build (and a softness of 0 / None) carry
# (surface_design.md 4.4); literals so a drift of the defaults is visible.
RIGID_SOLREF = (0.02, 1.0)
RIGID_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)


def _lab_snapshot(sim: HexapodSim) -> dict[str, np.ndarray]:
    return {name: getattr(sim.model, name).copy() for name in LAB_ARRAYS}


def _assert_same_lab_arrays(sim: HexapodSim, snapshot: dict[str, np.ndarray]) -> None:
    for name in LAB_ARRAYS:
        np.testing.assert_array_equal(getattr(sim.model, name), snapshot[name], err_msg=name)


def _mat_rows(sim: HexapodSim) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(every mat geom, the strip boxes, the bump hulls) of the lab world."""
    mat = bump_geom_ids(sim.model)
    is_mesh = sim.model.geom_type[mat] == mujoco.mjtGeom.mjGEOM_MESH
    return mat, mat[~is_mesh], mat[is_mesh]


def _under_feet(sim: HexapodSim) -> dict[int, set[str]]:
    """Names of the geoms each foot (by LEG_NAMES index) touches right now."""
    feet = list(sim._feet)
    under: dict[int, set[str]] = {}
    for g1, g2, _, _, _ in _contacts(sim):
        for foot, other in ((g1, g2), (g2, g1)):
            if foot in feet:
                under.setdefault(feet.index(foot), set()).add(sim.model.geom(other).name)
    return under


def _lab_mat_with(**mat_fields: object) -> Terrain:
    lab = TERRAINS["lab"]
    mat = replace(lab.sections[2], **mat_fields)
    return lab.with_sections((lab.sections[0], lab.sections[1], mat))


def _aside(sim: HexapodSim) -> None:
    """Reset and move the robot 10 m to the side, so rays measure the floor."""
    mujoco.mj_resetData(sim.model, sim.data)
    sim.data.qpos[0] = 10.0
    mujoco.mj_forward(sim.model, sim.data)


# --- T49 --------------------------------------------------------------------


def test_foot_contacts_count_the_mat(monkeypatch: pytest.MonkeyPatch) -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model = sim.model
    mat, strips, bumps = _mat_rows(sim)
    # Every strip and bump hull is floor for the switches, like the 53 floor
    # geoms; nothing of the robot is.
    assert sim._is_floor[mat].all()
    assert sim._is_floor[floor_geom_ids(model)].all()
    assert not sim._is_floor[sim._robot_geoms].any()
    assert sim._is_floor.sum() == 53 + len(mat)

    # Lying on the mat every foot rests on bump hulls only (a flat 10 cm brick
    # spans two bump positions): all six switches read down.
    _settle(sim, 0.0, 2.5)
    under = _under_feet(sim)
    assert sorted(under) == list(range(6))
    assert all(name.startswith("bumpmat_bump_") for names in under.values() for name in names)
    assert sim.foot_contacts().all()
    # Lifted 1 m: in the air.
    sim.data.qpos[2] += 1.0
    mujoco.mj_forward(model, sim.data)
    assert not _under_feet(sim)
    assert not sim.foot_contacts().any()
    mujoco.mj_resetData(model, sim.data)

    # On a strip: a what-if pattern with one bump position per 1.4 m along
    # the strips, laid along the 1 m section, holds no bump at all; the feet
    # rest on the strip boxes.
    monkeypatch.setitem(BUMP_PATTERNS, "strips_only", BumpPattern(pitch=1.4))
    on_strips = HexapodSim(terrain=_lab_mat_with(bumps="strips_only", bump_strips="along"))
    mat, strips, bumps = _mat_rows(on_strips)
    assert (len(strips), len(bumps)) == (54, 0)
    assert on_strips._is_floor[strips].all()
    _settle(on_strips, 0.0, 2.5)
    under = _under_feet(on_strips)
    assert sorted(under) == list(range(6))
    assert all(name.startswith("bumpmat_strip_") for names in under.values() for name in names)
    assert on_strips.foot_contacts().all()

    # In a groove: strips 5 cm wide with 45 cm grooves between them; the feet
    # that lie in a groove touch the slab (floor_2, the groove floor) and the
    # others hang in the air, and the switches say exactly which.
    monkeypatch.setitem(
        BUMP_PATTERNS, "grooves", BumpPattern(pitch=1.4, strip_pitch=0.5, groove_width=0.45),
    )
    in_grooves = HexapodSim(terrain=_lab_mat_with(bumps="grooves"))
    _settle(in_grooves, 0.0, 2.6)
    under = _under_feet(in_grooves)
    assert under
    assert all(names == {"floor_2"} for names in under.values())
    expected = [i in under for i in range(6)]
    assert any(expected) and not all(expected)
    assert in_grooves.foot_contacts().tolist() == expected


# --- T50 --------------------------------------------------------------------


def test_lab_floor_height_is_the_envelope_the_rays_confirm() -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model = sim.model
    floors = set(floor_geom_ids(model).tolist()) | set(bump_geom_ids(model).tolist())
    body = model.body(BUMP_BODY).id
    patch = _lab_patch()
    tall = np.flatnonzero(patch.bump_size[:, 0] >= 0.009)
    rng = np.random.default_rng(50)
    points = np.column_stack([rng.uniform(-1.0, 1.0, 2000), rng.uniform(-3.0, 12.0, 2000)])

    def in_window(layout: CourseLayout, xy: np.ndarray) -> np.ndarray:
        x, y = xy.T
        inside = np.abs(x - layout.bump_x[0]) <= layout.bump_x[1]
        return inside & np.any([(y >= a) & (y < b) for a, b in layout.bump_windows], axis=0)

    def check(layout: CourseLayout) -> None:
        _aside(sim)
        assert sim._course_layout == layout
        heights = sim.floor_height(points)
        np.testing.assert_array_equal(heights, course_floor_height(layout, points))
        rays, hits = _rays(sim, points)
        assert all(int(g) in floors for g in hits)
        windowed = in_window(layout, points)
        assert 150 < windowed.sum() < 1000
        # Nothing is built above the envelope anywhere; outside the patch
        # windows (the flat slots, the ramp, the pad, past the lane's edge
        # and past the last patch) the ray reads exactly the envelope; inside
        # a window it reads a bump flank, a strip top or the groove floor,
        # at most apex + strip below the apex plane.
        assert np.all(rays <= heights + 1e-9)
        np.testing.assert_allclose(rays[~windowed], heights[~windowed], atol=1e-9, rtol=0)
        assert np.all(rays[windowed] >= heights[windowed] - 0.009 - 0.002 - 1e-9)
        assert rays[windowed].min() < heights[windowed].min() - 0.009  # grooves are hit
        # At the centres of the large bumps the ray meets the apex plane.
        flip = layout.bump_shift[2]
        origin = model.body_pos[body, :2]
        local = patch.bump_pos[tall, :2]
        centres = origin - local if flip else origin + local
        zs, hit = _rays(sim, centres)
        np.testing.assert_allclose(zs, sim.floor_height(centres), atol=1e-8, rtol=0)
        np.testing.assert_allclose(zs, APEX, atol=1e-8, rtol=0)
        assert all(model.geom(int(g)).name.startswith("bumpmat_bump_") for g in hit)

    nominal = course_layout(lab)
    check(nominal)
    # The ramp (1-2 m, no window) and the flat slots read the exact profile.
    on_ramp = np.column_stack([np.zeros(5), [1.1, 1.3, 1.5, 1.7, 1.9]])
    zs, _ = _rays(sim, on_ramp)
    np.testing.assert_allclose(zs, sim.floor_height(on_ramp), atol=1e-9, rtol=0)
    rise = np.array([0.1, 0.3, 0.5, 0.3, 0.1]) * TAN_10
    np.testing.assert_allclose(zs, 0.008 + rise, atol=1e-9)

    # The mat drawn into slot 0, shifted and flipped: the same holds, the old
    # mat slot (2) is the flat cardboard slab now, and where the layout says
    # "bumpmat" but no patch is built (the back pad, |x| > 0.75, the third
    # occurrence) the ray and the envelope both read the bare slab: no
    # phantom apex plane.
    scenario = Scenario(course_order=(2, 1, 0), bump_shift=(0.3, 0.7, 1))
    moved = course_layout(lab, scenario)
    sim._apply_course(scenario)
    check(moved)
    np.testing.assert_allclose(
        moved.bump_windows, [[0.0165, 1.0165], [3.0165, 4.0165]], atol=1e-12,
    )
    old_slot = np.column_stack([np.zeros(3), [2.1, 2.5, 2.9]])
    zs, hit = _rays(sim, old_slot)
    np.testing.assert_allclose(zs, 0.004, atol=1e-12)
    np.testing.assert_array_equal(sim.floor_height(old_slot), 0.004)
    assert {model.geom(int(g)).name for g in hit} == {"floor_2"}
    bare = np.array([
        (0.0, -5.0), (0.0, -0.5), (0.0, -0.01), (0.0, 0.01),  # the pad; before the patch
        (0.79, 0.5), (1.0, 0.5), (-0.9, 0.5), (0.79, 3.5),  # past the lane (x 0.035 +- 0.75)
        (0.0, 6.0165), (0.0, 6.5), (0.0, 6.99), (0.0, 9.5),  # the third occurrence on
    ])
    zs, hit = _rays(sim, bare)
    np.testing.assert_allclose(zs, SLAB, atol=1e-12)
    np.testing.assert_array_equal(sim.floor_height(bare), SLAB)
    mat_slabs = {"floor", "floor_0", "floor_3", "floor_6", "floor_9"}
    assert {model.geom(int(g)).name for g in hit} <= mat_slabs
    # ... and the shifted window's overhang into slot 1 keeps the apex plane
    # over the turf and the ramp foot (the strips stand on the mat slab
    # there, 7 mm under the turf: the ray meets the turf's ramp or a bump).
    overhang = np.column_stack([np.zeros(3), [1.0, 1.01, 1.016]])
    np.testing.assert_array_equal(sim.floor_height(overhang), APEX)
    zs, _ = _rays(sim, overhang)
    assert np.all((zs <= APEX + 1e-9) & (zs >= 0.008 - 1e-9))

    sim._apply_course(NOMINAL)
    check(nominal)


# --- T51 --------------------------------------------------------------------


def test_body_clearance_over_the_mat_is_to_the_apex_plane() -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model, data = sim.model, sim.data
    signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)

    def belly_at(x: float, y: float, bottom: float) -> None:
        """A level robot at (x, y) whose lowest belly corner is at z = bottom."""
        _place(sim, x, y, level=True)
        lowest = min(
            float((data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ (size * s))[2])
            for g, size in zip(sim._belly, model.geom_size[sim._belly])
            for s in signs
        )
        data.qpos[2] += bottom - lowest
        mujoco.mj_forward(model, data)

    # 2.5 cm over the mat's base between the bumps = 1.6 cm over the apex
    # plane, on both patches; over the cardboard the gap to its 4 mm top;
    # past the lane's edge and on the third occurrence of the mat slot the
    # gap to the bare slab (1 mm): no phantom apex plane there.
    belly_at(0.0, 2.5, 0.003 + 0.025)
    assert sim.body_clearance() == pytest.approx(0.016, abs=1e-9)
    belly_at(0.0, 5.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.016, abs=1e-9)
    belly_at(0.0, 0.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.024, abs=1e-9)
    belly_at(1.0, 2.5, 0.028)  # the belly spans x in [0.9, 1.1]
    assert sim.body_clearance() == pytest.approx(0.027, abs=1e-9)
    belly_at(0.0, 8.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.027, abs=1e-9)
    # Lifting the body lifts the clearance one for one.
    data.qpos[2] += 0.04
    mujoco.mj_forward(model, data)
    assert sim.body_clearance() == pytest.approx(0.067, abs=1e-9)

    # With the mat in slot 0 the pad is the bare slab and slot 0 the apex plane.
    sim._apply_course(Scenario(course_order=(2, 0, 1)))
    belly_at(0.0, -0.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.027, abs=1e-9)
    belly_at(0.0, 0.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.016, abs=1e-9)
    belly_at(0.0, 3.5, 0.028)  # the second patch
    assert sim.body_clearance() == pytest.approx(0.016, abs=1e-9)
    belly_at(0.0, 6.5, 0.028)  # the third occurrence: bare
    assert sim.body_clearance() == pytest.approx(0.027, abs=1e-9)
    sim._apply_course(NOMINAL)
    belly_at(0.0, 2.5, 0.028)
    assert sim.body_clearance() == pytest.approx(0.016, abs=1e-9)
    mujoco.mj_resetData(model, data)


# --- T52 --------------------------------------------------------------------


def test_lab_scenarios_are_restored_bit_exactly(tripod: OscillatorController) -> None:
    from hexapod.terrain import bump_contact_params

    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model = sim.model
    body = model.body(BUMP_BODY).id
    mat, strips, bumps = _mat_rows(sim)
    ramps = [model.geom(name).id for name in RAMP_GEOMS]
    before = _lab_snapshot(sim)
    # The rigid build carries MuJoCo's defaults on every bump hull.
    np.testing.assert_array_equal(model.geom_solref[bumps], [RIGID_SOLREF] * len(bumps))
    np.testing.assert_array_equal(model.geom_solimp[bumps], [RIGID_SOLIMP] * len(bumps))
    assert bump_contact_params(None) == (RIGID_SOLREF, RIGID_SOLIMP)
    assert bump_contact_params(0.0) == (RIGID_SOLREF, RIGID_SOLIMP)
    soft_solref, soft_solimp = bump_contact_params(1.0)
    assert (soft_solref, soft_solimp) != (RIGID_SOLREF, RIGID_SOLIMP)
    assert bump_contact_params(1.5)[0][0] > soft_solref[0] > RIGID_SOLREF[0]  # softer = slower
    nominal_layout = course_layout(lab)
    assert sim._course_layout == nominal_layout
    nominal = sim.rollout(tripod)
    _assert_same_lab_arrays(sim, before)

    seen: dict[str, object] = {}

    def look(s: HexapodSim) -> None:
        if seen:
            return
        seen["layout"] = s._course_layout
        seen["body_pos"] = model.body_pos[body].copy()
        seen["body_quat"] = model.body_quat[body].copy()
        seen["mat_friction"] = np.unique(model.geom_friction[mat], axis=0)
        seen["mat_condim"] = np.unique(model.geom_condim[mat])
        seen["bump_solref"] = np.unique(model.geom_solref[bumps], axis=0)
        seen["bump_solimp"] = np.unique(model.geom_solimp[bumps], axis=0)
        seen["strip_solref"] = np.unique(model.geom_solref[strips], axis=0)
        seen["ramp"] = (model.geom_friction[ramps].copy(), model.geom_condim[ramps].copy())
        seen["qpos0"] = float(model.qpos0[2])

    scenario = _lab_perturbed()
    perturbed = sim.rollout(tripod, scenario=scenario, on_step=look)
    assert seen["layout"] == course_layout(lab, scenario)
    # During the rollout: the mat in slot 0, shifted 0.3 strip pitches along
    # the course and 0.7 bump pitches across it and flipped (the origin at
    # the end of the last window, a half turn about z); the mat rows carry
    # the band (sliding 0.9, torsional 0.02, condim 4); the bump hulls are
    # soft (1 mm), the strips rigid; the ramp carries the turf's band values
    # (its foot in slot 2); the spawn rose by the apex plane over the pad's
    # nominal 8 mm.
    np.testing.assert_allclose(seen["body_pos"], [0.7 * 0.05, 0.3 * 0.055 + 3.0 + 1.0, SLAB],
                               atol=1e-12)
    np.testing.assert_array_equal(seen["body_quat"], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(seen["mat_friction"], [[0.9, 0.02, 0.0001]])
    assert seen["mat_condim"].tolist() == [4]
    np.testing.assert_array_equal(seen["bump_solref"], [soft_solref])
    np.testing.assert_array_equal(seen["bump_solimp"], [soft_solimp])
    np.testing.assert_array_equal(seen["strip_solref"], [RIGID_SOLREF])
    np.testing.assert_allclose(seen["ramp"][0], [[0.5, 0.03, 0.0001]] * 2)
    assert seen["ramp"][1].tolist() == [4, 4]
    assert seen["qpos0"] == pytest.approx(sim._qpos0_z + (APEX - 0.008), abs=1e-12)
    assert perturbed != nominal
    # Afterwards every array is back to the bit, and so is the nominal result.
    _assert_same_lab_arrays(sim, before)
    assert sim._course_layout == nominal_layout
    assert sim.rollout(tripod) == nominal
    assert sim.rollout(tripod, scenario=NOMINAL) == nominal

    # The restore runs on the way out of a failing rollout too.
    def boom(s: HexapodSim) -> None:
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        sim.rollout(tripod, scenario=scenario, on_step=boom)
    _assert_same_lab_arrays(sim, before)
    assert sim.rollout(tripod) == nominal

    # A softness of 0 is the rigid build to the bit; a soft mat alone is
    # written and restored like the rest; a bad softness is refused before
    # a float is written.
    sim._apply_course(Scenario(bump_softness=0.0))
    _assert_same_lab_arrays(sim, before)
    sim._apply_course(Scenario(bump_softness=1.5))
    solref, solimp = bump_contact_params(1.5)
    np.testing.assert_array_equal(model.geom_solref[bumps], [solref] * len(bumps))
    np.testing.assert_array_equal(model.geom_solimp[bumps], [solimp] * len(bumps))
    np.testing.assert_array_equal(model.geom_solref[strips], [RIGID_SOLREF] * len(strips))
    sim._apply_course(NOMINAL)
    _assert_same_lab_arrays(sim, before)
    for bad in (-0.1, 100.0, "1", float("nan"), True):
        with pytest.raises(ValueError, match="bump_softness"):
            sim._apply_course(Scenario(bump_softness=bad))
        with pytest.raises(ValueError, match="bump_softness"):
            sim.rollout(_Still(), scenario=Scenario(bump_softness=bad))
        _assert_same_lab_arrays(sim, before)

    # ramp_surface: the ramp boxes carry the named surface after the build,
    # after every rollout and during one (the band value of that surface);
    # "" keeps the surface of the slot under the foot (the turf).
    def ramp_rows(s: HexapodSim) -> tuple[list[float], list[int]]:
        ids = [s.model.geom(name).id for name in RAMP_GEOMS]
        rows = s.model.geom_friction[ids]
        assert (rows == rows[0]).all()
        return rows[0].tolist(), s.model.geom_condim[ids].tolist()

    board = HexapodSim(terrain=replace(lab, ramp_surface="cardboard"))
    cardboard = ([0.35, 0.005, 0.0001], [3, 3])
    assert ramp_rows(board) == cardboard
    during: dict[str, object] = {}
    board.rollout(
        tripod, scenario=Scenario(course_friction=(0.3, 0.5, 0.9)),
        on_step=lambda s: during.setdefault("rows", ramp_rows(s)),
    )
    assert during["rows"] == ([0.3, 0.005, 0.0001], [3, 3])
    assert ramp_rows(board) == cardboard
    board.rollout(tripod)
    assert ramp_rows(board) == cardboard
    assert ramp_rows(sim) == ([0.4, 0.02, 0.0001], [4, 4])
    unnamed = HexapodSim(terrain=replace(lab, ramp_surface=""))
    assert ramp_rows(unnamed) == ([0.4, 0.02, 0.0001], [4, 4])


# --- T53 --------------------------------------------------------------------


def test_scenario_permutation_moves_the_mat_body_and_the_tied_ramp() -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab)
    model = sim.model
    body = model.body(BUMP_BODY).id
    boxes = _floor_boxes(sim)
    half_slab = COURSE_SLAB_M / 2
    patch = _lab_patch()
    tall = np.flatnonzero(patch.bump_size[:, 0] >= 0.009)[::9]
    local = patch.bump_pos[tall, :2]
    _, _, bumps = _mat_rows(sim)

    def apexes_at(centres: np.ndarray) -> None:
        _aside(sim)
        zs, hit = _rays(sim, centres)
        np.testing.assert_allclose(zs, APEX, atol=1e-8)
        assert set(hit.tolist()) <= set(bumps.tolist())

    def bare_at(points: np.ndarray) -> None:
        _aside(sim)
        zs, _ = _rays(sim, points)
        np.testing.assert_allclose(zs, SLAB, atol=1e-12)

    def surface(name: str) -> tuple[list[float], int]:
        return model.geom_friction[boxes[name]].tolist(), int(model.geom_condim[boxes[name]])

    turf = ([0.4, 0.02, 0.0001], 4)
    np.testing.assert_array_equal(model.body_pos[body], [0.0, MAT_SLOT_Y, SLAB])

    # Mat in slot 0 (surface 2 first): the one body sits at the start line,
    # patch 1 at +3 m (the second occurrence), the third occurrence and the
    # pad bare; the turf in slot 2 takes the ramp foot to 2 m on its 8 mm;
    # the spawn follows the envelope's maximum within 1 m: the apex plane
    # (12 mm) against the nominal 8 mm.
    sim._apply_course(Scenario(course_order=(2, 0, 1)))
    np.testing.assert_array_equal(model.body_pos[body], [0.0, 0.0, SLAB])
    np.testing.assert_array_equal(model.body_quat[body], [1.0, 0.0, 0.0, 0.0])
    apexes_at(local)
    bare_at(np.array([(0.0, -0.5), (0.0, 6.5), (0.0, 9.5), (0.8, 0.5)]))
    up, down = ramp_boxes(10.0, 0.5, 2.0, 0.008)
    for name, box in zip(RAMP_GEOMS, (up, down)):
        np.testing.assert_allclose(model.geom_pos[boxes[name]], box.pos, atol=1e-15)
        np.testing.assert_allclose(model.geom_quat[boxes[name]], box.quat, atol=1e-15)
        assert surface(name) == turf
    assert model.geom_pos[boxes["floor"], 2] == pytest.approx(SLAB - half_slab, abs=1e-15)
    assert model.geom_pos[boxes["floor_0"], 2] == pytest.approx(SLAB - half_slab, abs=1e-15)
    assert model.geom_pos[boxes["floor_1"], 2] == pytest.approx(0.004 - half_slab, abs=1e-15)
    assert model.geom_pos[boxes["floor_2"], 2] == pytest.approx(0.008 - half_slab, abs=1e-15)
    assert surface("floor") == ([0.7, 0.01, 0.0001], 4)
    assert model.qpos0[2] == pytest.approx(sim._qpos0_z + (APEX - 0.008), abs=1e-12)
    assert sim.floor_height([[0.0, 0.5], [0.0, -0.5], [0.0, 2.5]]).tolist() == [
        APEX, SLAB, pytest.approx(0.008 + 0.5 * TAN_10),
    ]

    # Turf in slot 0: the ramp foot at the start line and the crest 0.5 m
    # ahead lift the spawn to the crest; the mat in slot 2 as built.
    sim._apply_course(Scenario(course_order=(1, 0, 2)))
    assert model.qpos0[2] == pytest.approx(sim._qpos0_z + 0.5 * TAN_10, abs=1e-12)
    np.testing.assert_array_equal(model.body_pos[body], [0.0, MAT_SLOT_Y, SLAB])
    up, _ = ramp_boxes(10.0, 0.5, 0.0, 0.008)
    np.testing.assert_allclose(model.geom_pos[boxes["ramp_up"]], up.pos, atol=1e-15)
    # A mat shuffled into slot 2 lifts nothing within 1 m; with the turf (and
    # the ramp foot) moved out of the first metre the spawn follows the
    # cardboard down, 4 mm under the nominal; a window starting at 1.0275 m
    # is out of reach, one starting at 1 m counts.
    sim._apply_course(Scenario(course_order=(0, 1, 2), bump_shift=(0.5, 0.0, 0)))
    assert model.qpos0[2] == sim._qpos0_z
    sim._apply_course(Scenario(course_order=(0, 2, 1), bump_shift=(0.5, 0.0, 0)))
    assert model.qpos0[2] == pytest.approx(sim._qpos0_z + (0.004 - 0.008), abs=1e-12)
    sim._apply_course(Scenario(course_order=(0, 2, 1)))
    assert model.qpos0[2] == pytest.approx(sim._qpos0_z + (APEX - 0.008), abs=1e-12)

    # The shift (u strip pitches along, v bump pitches across) moves the
    # body; the flip turns it half round about its origin, placed at the end
    # of the last window so the patches swap occurrences and the windows
    # (and the envelope) stay.
    sim._apply_course(Scenario(bump_shift=(0.5, 0.25, 0)))
    np.testing.assert_allclose(model.body_pos[body], [0.0125, 2.0275, SLAB], atol=1e-12)
    np.testing.assert_array_equal(model.body_quat[body], [1.0, 0.0, 0.0, 0.0])
    apexes_at(local + [0.0125, 2.0275])
    assert model.qpos0[2] == sim._qpos0_z
    sim._apply_course(Scenario(bump_shift=(0.5, 0.25, 1)))
    np.testing.assert_allclose(
        model.body_pos[body], [0.0125, 2.0275 + 3.0 + 1.0, SLAB], atol=1e-12,
    )
    np.testing.assert_array_equal(model.body_quat[body], [0.0, 0.0, 0.0, 1.0])
    apexes_at(np.array([0.0125, 6.0275]) - local)
    bare_at(np.array([(0.0, 2.01), (0.0, 8.5)]))  # before the first window; third occurrence
    zs, _ = _rays(sim, np.array([(0.0, 6.03)]))  # the last window ended at 6.0275: cardboard
    np.testing.assert_allclose(zs, 0.004, atol=1e-12)
    np.testing.assert_array_equal(sim.floor_height([[0.0, 2.5], [0.0, 5.5], [0.0, 3.02]]), APEX)
    np.testing.assert_array_equal(
        sim.floor_height([[0.0, 2.01], [0.0, 6.03], [0.0, 8.5]]), [SLAB, 0.004, SLAB],
    )
    sim._apply_course(NOMINAL)
    np.testing.assert_array_equal(model.body_pos[body], [0.0, MAT_SLOT_Y, SLAB])
    np.testing.assert_array_equal(model.body_quat[body], [1.0, 0.0, 0.0, 0.0])
    assert model.qpos0[2] == sim._qpos0_z
    apexes_at(local + [0.0, MAT_SLOT_Y])

    # A stored record gives the shift back as a tuple (equality and hashing
    # never depend on how the scenario was built).
    restored = Scenario.from_dict(json.loads(json.dumps(
        Scenario(bump_shift=(0.3, 0.7, 1), bump_softness=1.0, ramp_offset=0.1).to_dict(),
    )))
    assert isinstance(restored.bump_shift, tuple)
    assert restored == Scenario(bump_shift=[0.3, 0.7, 1], bump_softness=1.0, ramp_offset=0.1)
    assert hash(restored) == hash(
        Scenario(bump_shift=(0.3, 0.7, 1), bump_softness=1.0, ramp_offset=0.1),
    )
    with pytest.raises(ValueError, match="bump_shift"):
        Scenario(bump_shift=5)

    # The generic course has no body to move: a shift and a softness are
    # accepted (one draw serves every course of a run) and write nothing new.
    generic = HexapodSim(terrain=TERRAINS["course"])
    before = _lab_snapshot(generic)
    generic._apply_course(Scenario(bump_shift=(0.5, 0.5, 1), bump_softness=1.0))
    _assert_same_lab_arrays(generic, before)
    assert generic._course_layout.bump_shift == (0.5, 0.5, 1)
    generic._apply_course(NOMINAL)
    _assert_same_lab_arrays(generic, before)


# --- T54 --------------------------------------------------------------------


def test_friction_overrides_reach_the_mat(tripod: OscillatorController) -> None:
    lab = TERRAINS["lab"]
    sim = HexapodSim(terrain=lab, config=SimConfig(foot_friction_scale=0.5))
    model = sim.model
    body = model.body(BUMP_BODY).id
    mat, _, _ = _mat_rows(sim)
    boxes = _floor_boxes(sim)

    def sliding(name: str) -> float:
        return float(model.geom_friction[boxes[name], 0])

    # The pad scale folds into the mat geoms like into every floor geom; the
    # feet stay priority 0.
    np.testing.assert_array_equal(model.geom_friction[mat], [[0.35, 0.01, 0.0001]] * len(mat))
    assert np.all(model.geom_condim[mat] == 4)
    assert (model.geom_priority[mat] == 1).all()
    assert (model.geom_priority[sim._feet] == 0).all()
    assert [sliding(f"floor_{k}") for k in range(3)] == pytest.approx([0.175, 0.2, 0.35])
    assert sliding("floor") == pytest.approx(0.175)

    # A uniform override (replay --friction) reaches the mat geoms too, times
    # the pad scale, and keeps every surface's condim and torsional friction
    # and the mat body where it is.
    sim.set_friction(0.5)
    np.testing.assert_array_equal(model.geom_friction[mat], [[0.25, 0.01, 0.0001]] * len(mat))
    assert np.all(model.geom_condim[mat] == 4)
    assert all(sliding(name) == pytest.approx(0.25) for name in boxes)
    assert [model.geom_condim[boxes[f"floor_{k}"]] for k in range(3)] == [3, 4, 4]
    torsional = [model.geom_friction[boxes[f"floor_{k}"], 1] for k in range(3)]
    assert torsional == [0.005, 0.02, 0.01]
    np.testing.assert_array_equal(model.body_pos[body], [0.0, MAT_SLOT_Y, SLAB])
    overridden = _lab_snapshot(sim)

    # A scenario band replaces the override on the mat for its rollout, a
    # scale multiplies it; both restore the override afterwards.
    during: dict[str, np.ndarray] = {}

    def look(key: str):  # noqa: ANN202
        return lambda s: during.setdefault(key, np.unique(model.geom_friction[mat], axis=0))

    band = Scenario(course_friction=(0.3, 0.5, 0.9))
    sim.rollout(tripod, scenario=band, on_step=look("band"))
    sim.rollout(tripod, scenario=Scenario(friction_scale=0.8), on_step=look("scale"))
    np.testing.assert_allclose(during["band"], [[0.45, 0.01, 0.0001]])
    np.testing.assert_allclose(during["scale"], [[0.2, 0.01, 0.0001]])
    _assert_same_lab_arrays(sim, overridden)

    # The contacts say so: feet on the mat report the mat's (overridden)
    # friction and condim, the mat outranking the priority-0 feet.
    seen: set[tuple[float, int]] = set()

    def collect(s: HexapodSim) -> None:
        for g1, g2, mu, dim, _ in _contacts(s):
            other = g2 if g1 in s._feet else g1 if g2 in s._feet else None
            if other is not None and model.geom(other).name.startswith("bumpmat_"):
                seen.add((round(mu, 9), dim))

    sim.rollout(tripod, on_step=lambda s: (_teleport(y=2.3)(s), collect(s)))
    assert seen == {(0.25, 4)}
    _assert_same_lab_arrays(sim, overridden)


# --- T61 --------------------------------------------------------------------


@pytest.mark.slow
def test_benchmark_lab_rollout_overhead(tripod: OscillatorController) -> None:
    # The real course costs more than the generic one: the mat is two
    # patches of strip boxes and convex mesh hulls (~560 geoms each) in one
    # static body, seen by the broadphase in every step and collided with by
    # the feet once the robot is on it. The design's probe (surface_design.md
    # 0, 4.8) measured 2.40 x the course boxes with one patch under the race
    # body and 3.18 x with two; the bound here is 5 x the plane, best of
    # three, on the nominal lab course (the mat two slots ahead, the ramp at
    # 1 m) and with the mat under the robot from the start, the real race's
    # start (real_course.md, 30 Oct: the robot starts standing on the mat).
    started = time.perf_counter()
    lab = HexapodSim(RACE_BODY, TERRAINS["lab"])
    build = time.perf_counter() - started
    assert build < 1.0
    plane = HexapodSim(RACE_BODY)
    mat_first = Scenario(course_order=(2, 0, 1))  # the mat in slot 0, the turf (ramp) in slot 2

    def best_of_three(sim: HexapodSim, scenario: Scenario = NOMINAL) -> float:
        best = math.inf
        for _ in range(3):
            started = time.perf_counter()
            sim.rollout(tripod, 15.0, scenario=scenario)
            best = min(best, time.perf_counter() - started)
        return best

    plane_time = best_of_three(plane)
    lab_time = best_of_three(lab)
    mat_time = best_of_three(lab, mat_first)
    print(f"\n15 s tripod rollout: plane {plane_time * 1000:.1f} ms, lab nominal "
          f"{lab_time * 1000:.1f} ms ({lab_time / plane_time:.3f} x), lab with the mat first "
          f"{mat_time * 1000:.1f} ms ({mat_time / plane_time:.3f} x), build {build * 1000:.1f} ms")
    assert lab_time <= 5 * plane_time
    assert mat_time <= 5 * plane_time


# --- S12 (surface_design.md 4.4, 8): the mat softness calibration ---------


def _softness_probe(softness: float | None, seconds: float = 1.5) -> dict[str, float]:
    """The design's S12 probe, rebuilt in the real lab world: a 10 cm brick
    (0.055 kg) on a vertical slide joint, its body diagonal vertical so one
    corner rests on the top terrace of the large bump nearest the first
    patch's centre, released with the corner on the apex plane, loaded to
    12 N (``xfrc_applied``) and settled ``seconds``. Returns the apex
    penetration in mm (apex plane minus the corner), the total normal force
    on the brick and its number of contacts, with every bump hull carrying
    ``bump_contact_params(softness)``.
    """
    from hexapod.terrain import BUMP_HULL_GEOM, BUMP_MESH_ASSET, bump_contact_params

    world = build_world(TERRAINS["lab"])
    spec = world.spec
    mat_body = next(b for b in spec.bodies if b.name == BUMP_BODY)
    origin = np.array(mat_body.pos, dtype=float)
    large = [g for g in mat_body.geoms
             if g.name.startswith(BUMP_HULL_GEOM) and g.meshname == f"{BUMP_MESH_ASSET}0"]
    target = min(large, key=lambda g: math.hypot(g.pos[0], g.pos[1] - 0.5))
    x, y = (origin + np.array(target.pos, dtype=float))[:2].tolist()
    half, mass, load = 0.05, 0.055, 12.0
    diagonal = half * math.sqrt(3.0)
    axis = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)  # takes (1, 1, 1) to +z
    angle = math.acos(1.0 / math.sqrt(3.0))
    brick = spec.worldbody.add_body(name="probe_brick")
    brick.pos = [x, y, 0.5]
    brick.add_joint(name="probe_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    brick.add_geom(name="probe_brick", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, mass=mass,
                   quat=[math.cos(angle / 2), *(math.sin(angle / 2) * axis).tolist()])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("probe_brick").id
    geom = model.geom("probe_brick").id
    hit = np.zeros(1, dtype=np.int32)
    top = 1.0 - mujoco.mj_ray(model, data, np.array([x, y, 1.0]), np.array([0.0, 0.0, -1.0]), None, 1,
                              body, hit)
    assert model.geom(int(hit[0])).name == target.name
    assert top == pytest.approx(APEX, abs=1e-9)
    model.body_pos[body] = (x, y, top + diagonal)
    _, _, bumps = _mat_rows(SimpleNamespace(model=model))
    model.geom_solref[bumps], model.geom_solimp[bumps] = bump_contact_params(softness)
    mujoco.mj_resetData(model, data)
    data.xfrc_applied[body] = (0.0, 0.0, -(load - mass * abs(model.opt.gravity[2])), 0.0, 0.0, 0.0)
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    force = np.zeros(6)
    total, ncon = 0.0, 0
    for i in range(data.ncon):
        if geom in (data.contact[i].geom1, data.contact[i].geom2):
            mujoco.mj_contactForce(model, data, i, force)
            total += float(force[0])
            ncon += 1
    corner = float(data.xpos[body][2]) - diagonal
    return {"penetration_mm": (top - corner) * 1e3, "fn": total, "ncon": ncon}


def test_bump_softness_table() -> None:
    from hexapod.terrain import (
        BUMP_RIGID_PENETRATION_MM,
        BUMP_RIGID_SOLIMP,
        BUMP_RIGID_SOLREF,
        BUMP_SOFTNESS_TABLE,
        MAX_BUMP_SOFTNESS_MM,
        bump_contact_params,
    )

    # The table: (mm of apex penetration under the probe, solref timeconst)
    # rows from the rigid build's own penetration to the end of the
    # corner-on-terrace regime, strictly increasing in both. A softness is
    # RELATIVE: mm beyond the rigid build's own penetration, so 0 = the
    # defaults and every positive value is a distinct setting (no dead zone);
    # the mapping is linear interpolation of the timeconst at softness +
    # BUMP_RIGID_PENETRATION_MM, dampratio 1 and MuJoCo's default solimp (the
    # impedance axis costs 2 x the friction creep at the same penetration, S12 probe).
    assert (BUMP_RIGID_SOLREF, BUMP_RIGID_SOLIMP) == (RIGID_SOLREF, RIGID_SOLIMP)
    pens, tcs = zip(*BUMP_SOFTNESS_TABLE)
    assert BUMP_SOFTNESS_TABLE[0] == (BUMP_RIGID_PENETRATION_MM, RIGID_SOLREF[0])
    assert list(pens) == sorted(set(pens)) and list(tcs) == sorted(set(tcs))
    assert 0.4 < BUMP_RIGID_PENETRATION_MM < 0.7  # MuJoCo's defaults are not rigid at 12 N on 0.055 kg
    assert MAX_BUMP_SOFTNESS_MM == 3.0  # the lab band is 0-1.5; the cap ends the terrace regime
    assert pens[-1] >= MAX_BUMP_SOFTNESS_MM + BUMP_RIGID_PENETRATION_MM  # covers every valid softness
    assert pens[-1] < 3.6  # and stops before the flank regime (the jump at tc 0.0639, probe_transition)
    assert all(tc >= 0.02 for tc in tcs)  # never stiffer or faster than the defaults
    # 0 (and None) is the rigid build, bit for bit; any positive softness is not.
    for softness in (None, 0, 0.0):
        assert bump_contact_params(softness) == (RIGID_SOLREF, RIGID_SOLIMP)
    for softness in (1e-6, 0.1, 0.25, 0.3, 0.5):
        solref, solimp = bump_contact_params(softness)
        assert solimp == RIGID_SOLIMP and solref[1] == 1.0 and solref[0] > RIGID_SOLREF[0], softness
    # At the rows (shifted onto the relative scale) the row's timeconst,
    # interpolated between them, the solimp untouched; past the cap refused.
    for pen, tc in BUMP_SOFTNESS_TABLE:
        softness = pen - BUMP_RIGID_PENETRATION_MM
        if 0 < softness <= MAX_BUMP_SOFTNESS_MM:
            solref, solimp = bump_contact_params(softness)
            assert solref[0] == pytest.approx(tc, abs=1e-12) and solref[1] == 1.0 and solimp == RIGID_SOLIMP
    for past in (MAX_BUMP_SOFTNESS_MM + 1e-9, pens[-1], 100.0):
        with pytest.raises(ValueError, match="bump_softness"):
            bump_contact_params(past)
    assert bump_contact_params(1.0)[0][0] == pytest.approx(
        float(np.interp(1.0 + BUMP_RIGID_PENETRATION_MM, pens, tcs)))
    grid = np.linspace(0.0, MAX_BUMP_SOFTNESS_MM, 400)
    values = [bump_contact_params(float(s)) for s in grid]
    assert all(solimp == RIGID_SOLIMP and solref[1] == 1.0 for solref, solimp in values)
    timeconsts = [solref[0] for solref, _ in values]
    assert all(later > earlier for earlier, later in zip(timeconsts, timeconsts[1:]))
    assert RIGID_SOLREF[0] == timeconsts[0] < timeconsts[1] and timeconsts[-1] <= tcs[-1]
    assert bump_contact_params(MAX_BUMP_SOFTNESS_MM) == values[-1]


def test_bump_softness_is_calibrated_on_the_probe() -> None:
    """The S12 probe is a free 0.055 kg brick loaded to 12 N (a0 = F / m =
    218 m/s^2), NOT the lab's brick + bottle under gravity (LAB_CHECKLIST 7.3
    row 8, ~1.2 kg, a0 = g): MuJoCo's penetration scales with a0, so the
    lab's own probe reads ~0.1 x on this scale (experiments/results/
    s12_softness/probe_a0.log). A softness is mm of apex penetration beyond
    the rigid build's own under THIS probe."""
    from hexapod.terrain import BUMP_RIGID_PENETRATION_MM, MAX_BUMP_SOFTNESS_MM

    # The rigid build under the probe: one contact, the corner on the top
    # terrace (vertical normal: the 12 N come back as normal force), and the
    # table's first row is that penetration; softness 0 is the same build.
    rigid = _softness_probe(None)
    assert rigid["ncon"] == 1
    assert rigid["fn"] == pytest.approx(12.0, abs=1e-6)
    assert rigid["penetration_mm"] == pytest.approx(BUMP_RIGID_PENETRATION_MM, abs=0.01)
    assert _softness_probe(0.0) == rigid
    # A softness s is s mm of apex penetration beyond the rigid build's own,
    # to 0.05 mm, on a 0.25 mm grid over the whole scale (the lab block's
    # 0-1.5 band and up to the cap), every point in the corner-on-terrace
    # regime (one contact, vertical normal, 12.00 N): the cap is its end.
    # Just past it (tc 0.0639) the brick's faces drop onto the hull's flanks
    # (4.43 mm, 14.7 N: probe_transition.log), which the scale excludes.
    for softness in np.arange(0.25, MAX_BUMP_SOFTNESS_MM + 1e-9, 0.25).tolist():
        probe = _softness_probe(softness)
        assert probe["ncon"] == 1, softness
        assert probe["fn"] == pytest.approx(12.0, abs=1e-6), softness
        assert probe["penetration_mm"] == pytest.approx(
            softness + BUMP_RIGID_PENETRATION_MM, abs=0.05), softness


# --- the race course: mat first, whole robot on it (surface_design.md S14) -----
# T63-T74: the ``race`` preset, ``Terrain.start_offset`` and everything that
# follows it, ``Scenario.section_heights`` and the slab colours. The
# randomisation half (T75-T87) is at the end of tests/test_course_evolve.py.

RACE_START = 0.40
RACE_APEX = 0.003 + 0.009  # the mat's apex plane, as on ``lab``
RACE_SLAB = 0.003 - 0.002
# The compiled race body at spawn, bounding spheres (the design's measurement).
RACE_BODY_Y = (-0.337, 0.537)
RACE_BODY_X = 0.637
LANE_HALF = 0.75  # the real walls are 1.5 m apart
# sha256 over the model arrays of the compiled race body, computed with the
# code as it was before S14 (scratch: phase3/pre_literals.py): the s = 0
# worlds and their nominal writes are these, to the bit.
PRE_S14_WORLD_DIGESTS = {
    "course": "25f6f867d4ff9c5cef2429fac7a3d60b62c8a03a43112914330ba6221c278d89",
    "lab": "3758bbeac44dc5d6c9364c6352862afce09b0a2a850fb428bf4364e1be692b78",
}
PRE_S14_ARRAYS = (
    "geom_friction", "geom_condim", "geom_pos", "geom_quat", "geom_size", "geom_aabb",
    "geom_rbound", "geom_priority", "geom_rgba", "qpos0", "body_pos", "body_quat",
    "geom_solref", "geom_solimp",
)
RACE_DRAWS = 300


def _race_sim() -> HexapodSim:
    return HexapodSim(RACE_BODY, TERRAINS["race"])


def _geom_below_the_robot(sim: HexapodSim, x: float, y: float) -> int:
    """The first floor geom under (x, y), the ray starting just above the
    mat's apex plane: below every robot box at spawn, unlike ``_ray_down``."""
    geomid = np.array([-1], dtype=np.int32)
    mujoco.mj_ray(
        sim.model, sim.data, np.array([x, y, RACE_APEX + 1e-4]), np.array([0.0, 0.0, -1.0]),
        None, 1, -1, geomid,
    )
    return int(geomid[0])


def _footprint(sim: HexapodSim, box: int) -> np.ndarray:
    """(x, y) of a 7 x 7 x 7 grid through the box geom ``box`` at its current
    pose: what lies under it, however a knee rolls it."""
    axes = [np.linspace(-half, half, 7) for half in sim.model.geom_size[box]]
    local = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
    rotation = sim.data.geom_xmat[box].reshape(3, 3)
    return (sim.data.geom_xpos[box] + local @ rotation.T)[:, :2]


def _race_draws(count: int = RACE_DRAWS, seed: int = 5) -> tuple[Scenario, ...]:
    block = evolve_module.COURSE_BLOCKS["race"]
    return Randomization(samples=12, course=block).draw(np.random.default_rng(seed), count)


def _robot_spheres(sim: HexapodSim) -> tuple[float, float, float, float]:
    """(y min, y max, x min, x max) of the robot's bounding spheres at spawn."""
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    radius = sim.model.geom_rbound[sim._robot_geoms]
    xpos = sim.data.geom_xpos[sim._robot_geoms]
    return (float((xpos[:, 1] - radius).min()), float((xpos[:, 1] + radius).max()),
            float((xpos[:, 0] - radius).min()), float((xpos[:, 0] + radius).max()))


# --- T63 --------------------------------------------------------------------


def test_race_preset_is_the_real_course_with_the_mat_first() -> None:
    race, lab = TERRAINS["race"], TERRAINS["lab"]
    assert [s.name for s in race.sections] == ["bumpmat", "cardboard", "turf"]
    lab_by_name = {s.name: s for s in lab.sections}
    for section in race.sections:
        twin = lab_by_name[section.name]
        for field in ("friction", "torsional", "rolling", "condim", "height", "bumps",
                      "bump_strips", "bump_patches", "bump_seed", "relief"):
            assert getattr(section, field) == getattr(twin, field), (section.name, field)
    # Tied to the turf exactly as on lab; 1 m sections; the start 0.40 m into the mat.
    for field in ("ramp_angle_deg", "ramp_run", "ramp_in", "ramp_offset", "ramp_top",
                  "ramp_surface", "section_length"):
        assert getattr(race, field) == getattr(lab, field), field
    assert race.start_offset == RACE_START
    assert race.friction == race.sections[0].friction == 0.70  # slot 0's surface
    assert Terrain.from_dict(json.loads(json.dumps(race.to_dict()))) == race
    assert race.to_dict()["start_offset"] == RACE_START
    # The nominal order: the ramp's foot at 2 L - s, the base the turf's.
    layout = course_layout(race)
    assert layout.order == (0, 1, 2)
    assert layout.ramp == (10.0, 0.5, 2.0 - RACE_START)
    assert layout.base_height == 0.008
    # lab and course stay what they are (no new key on disk).
    assert lab.to_dict() == LAB_PRESET_DICT
    assert TERRAINS["course"].to_dict() == COURSE_PRESET_DICT
    assert "start_offset" not in lab.to_dict() and "bump_width" not in json.dumps(lab.to_dict())


# --- T64 --------------------------------------------------------------------


def test_start_offset_is_validated_and_old_terrains_read_zero() -> None:
    lab = TERRAINS["lab"]
    for bad in (-0.01, 1.0, 1.5, "0.4", True, float("nan")):
        with pytest.raises(ValueError, match="start_offset"):
            replace(lab, start_offset=bad)
    assert replace(lab, start_offset=0.0) == lab
    assert replace(lab, start_offset=0.999).start_offset == 0.999
    assert replace(lab, section_length=2.0, ramp_run=1.0, start_offset=1.5).start_offset == 1.5
    with pytest.raises(ValueError, match="start_offset"):
        Terrain("plain", start_offset=0.1)  # a plain floor has no slots
    # A pickled terrain from before the field reads the class attribute.
    old = pickle.loads(pickle.dumps(lab))
    del old.__dict__["start_offset"]
    assert old.start_offset == 0.0
    assert course_layout(old) == course_layout(lab)
    assert old.to_dict() == lab.to_dict()
    assert max_rollout_seconds(old) == max_rollout_seconds(lab)
    # A ramp tied to the section the robot stands on starts under the robot.
    with pytest.raises(ValueError, match="start"):
        Terrain.as_course(
            "t", (TERRAINS["turf"], TERRAINS["cardboard"]),
            ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", start_offset=0.4,
        )
    # ... but the flat preset of that order with no ramp is fine.
    Terrain.as_course("t", (TERRAINS["turf"], TERRAINS["cardboard"]), start_offset=0.4)
    # A mat wide enough for the shift is a section field, default the lab's.
    assert TERRAINS["bumpmat"].bump_width == COURSE_BUMP_WIDTH_M
    with pytest.raises(ValueError, match="bump_width"):
        replace(TERRAINS["bumpmat"], bump_width=0.0)


# --- T65 --------------------------------------------------------------------


def test_start_offset_moves_slots_ramps_windows_and_the_profile() -> None:
    race = TERRAINS["race"]
    layout = course_layout(race)
    assert layout.start_offset == RACE_START
    ys = [-50.0, -0.41, -0.4, -0.01, 0.0, 0.59, 0.6, 1.59, 1.6, 2.59, 2.6, 3.59, 3.6]
    assert layout.slot(np.array(ys)).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 1]
    np.testing.assert_allclose(layout.bump_windows, ((-0.4, 0.6), (2.6, 3.6)), atol=1e-12)
    assert layout.bump_x == (0.0, 0.8)
    tan_10 = math.tan(math.radians(10.0))
    expected = {
        -1.0: RACE_SLAB, -0.41: RACE_SLAB,  # the pad: the mat's bare slab
        -0.39: RACE_APEX, 0.0: RACE_APEX, 0.59: RACE_APEX,  # the patch
        0.6: 0.004, 1.59: 0.004,  # cardboard
        1.6: 0.008, 1.85: 0.008 + 0.25 * tan_10, 2.1: 0.008 + 0.5 * tan_10,  # up
        2.35: 0.008 + 0.25 * tan_10,  # down
        2.61: RACE_APEX,  # the second occurrence of the mat
        3.61: 0.004,
    }
    np.testing.assert_allclose(_z(layout, list(expected)), list(expected.values()), atol=1e-12)
    assert course_spawn_height(race) == RACE_APEX

    # The other order: the foot follows the turf's slot, the base its height.
    swapped = course_layout(race, Scenario(course_order=(0, 2, 1)))
    assert swapped.ramp == (10.0, 0.5, 1.0 - RACE_START)
    np.testing.assert_allclose(_z(swapped, [0.7, 1.61]), [0.008 + 0.1 * tan_10, 0.004], atol=1e-12)
    # A scenario's ramp offset moves it within the slot.
    assert course_layout(race, Scenario(ramp_offset=0.1)).ramp[2] == pytest.approx(1.7)

    # An absolute ramp keeps its meaning (distance from the start line, the
    # robot's own start) and rests on the slot under it, in the shifted slots.
    untied = replace(race, ramp_in="", ramp_at=1.2)
    assert course_layout(untied).ramp == (10.0, 0.5, 1.2)
    assert course_layout(untied).base_height == 0.004  # y = 1.2 is slot 1, cardboard
    assert course_layout(replace(race, ramp_in="", ramp_at=1.7)).base_height == 0.008  # slot 2
    # The course now ends s earlier: the far limit of an absolute ramp follows.
    far = 50.0 - RACE_START - TERRAIN_EDGE_MARGIN - 1.0
    replace(race, ramp_in="", ramp_at=far)
    with pytest.raises(ValueError, match="ramp_at"):
        replace(race, ramp_in="", ramp_at=far + 0.01)
    replace(race, ramp_in="", ramp_at=far + 0.01, start_offset=0.0)

    # A mat drawn elsewhere (a what-if of the pure layout) follows too.
    other = course_layout(race, Scenario(course_order=(1, 0, 2)))
    np.testing.assert_allclose(other.bump_windows, ((0.6, 1.6), (3.6, 4.6)), atol=1e-12)
    shifted = course_layout(race, Scenario(bump_shift=(0.5, 0.5, 1)))
    assert shifted.bump_windows[0][0] == pytest.approx(-0.4 + 0.5 * 0.055)
    assert shifted.bump_x[0] == pytest.approx(0.5 * 0.05)


# --- T66 --------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(PRE_S14_WORLD_DIGESTS))
def test_worlds_at_start_offset_zero_are_the_pre_s14_worlds_to_the_bit(name: str) -> None:
    sim = HexapodSim(RACE_BODY, TERRAINS[name])
    digest = hashlib.sha256()
    for array in PRE_S14_ARRAYS:
        digest.update(array.encode())
        digest.update(getattr(sim.model, array).tobytes())
    assert digest.hexdigest() == PRE_S14_WORLD_DIGESTS[name]
    assert max_rollout_seconds(TERRAINS[name]) == 32.833333333333336
    assert course_spawn_height(TERRAINS[name]) == {"course": 0.0, "lab": 0.008}[name]


# --- T67 --------------------------------------------------------------------


def test_race_world_is_built_around_the_start_offset() -> None:
    sim = _race_sim()
    model = sim.model
    boxes = _floor_boxes(sim)
    pad = boxes["floor"]
    assert model.geom_pos[pad, 1] + model.geom_size[pad, 1] == pytest.approx(-RACE_START)
    assert 2 * model.geom_size[pad, 1] == COURSE_BEHIND_M
    for k in range(50):
        geom = boxes[f"floor_{k}"]
        assert model.geom_pos[geom, 1] - model.geom_size[geom, 1] == pytest.approx(k - RACE_START)
        assert model.geom_pos[geom, 1] + model.geom_size[geom, 1] == pytest.approx(k + 1 - RACE_START)
    assert model.body_pos[model.body(BUMP_BODY).id, 1] == pytest.approx(-RACE_START)
    mujoco.mj_forward(model, sim.data)
    # The rays meet what the pure profile says (outside the patches).
    for y in (-3.0, -0.41, 0.61, 1.0, 1.59, 1.7, 2.1, 2.5):
        height, _ = _ray_down(sim, 0.3, y)
        assert height == pytest.approx(float(sim.floor_height(np.array([[0.3, y]]))[0]), abs=1e-9), y
    assert _ray_down(sim, 0.3, -0.41)[1] == pad
    assert _ray_down(sim, 0.3, 0.61)[1] == boxes["floor_1"]
    assert _ray_down(sim, 0.3, 1.59)[1] == boxes["floor_1"]
    assert _ray_down(sim, 0.3, 1.7)[1] == boxes["ramp_up"]
    assert _ray_down(sim, 0.3, 2.5)[1] == boxes["ramp_down"]


# --- T68 --------------------------------------------------------------------


def test_the_whole_race_body_starts_on_the_mat() -> None:
    sim = _race_sim()
    y_min, y_max, x_min, x_max = _robot_spheres(sim)
    assert (y_min, y_max) == pytest.approx(RACE_BODY_Y, abs=0.001)
    assert (x_min, x_max) == pytest.approx((-RACE_BODY_X, RACE_BODY_X), abs=0.001)
    # The robot stands 0.063 m from the mat's rear edge and 0.937 m into it.
    assert y_min + RACE_START == pytest.approx(0.063, abs=0.001)
    assert y_max + RACE_START == pytest.approx(0.937, abs=0.001)
    layout = sim._course_layout
    assert layout.order[0] == 0 and TERRAINS["race"].sections[0].bumps
    start, end = layout.bump_windows[0]
    assert start <= y_min and y_max < end
    centre, half = layout.bump_x
    assert abs(x_min - centre) <= half and abs(x_max - centre) <= half
    # Every foot and the core: the patch under it, in the pure profile and in
    # the model. One ray can fall in a groove (the middle feet's do) and the
    # mat section's own slab lies under every point, mat or no mat, so the
    # model half scans each box's footprint: a strip or hull under it, and
    # nothing there but the mat and that slab.
    mat = set(bump_geom_ids(sim.model).tolist())
    slab = _floor_boxes(sim)["floor_0"]
    core_geoms = np.flatnonzero(sim.model.geom_bodyid == sim.core_body)
    assert len(core_geoms) >= 1
    for box in (*sim._feet, core_geoms[0]):
        point = sim.data.geom_xpos[box, :2].copy()
        assert float(sim.floor_height(point.reshape(1, 2))[0]) == RACE_APEX, point
        hits = {_geom_below_the_robot(sim, float(x), float(y)) for x, y in _footprint(sim, box)}
        assert hits & mat, (box, point)
        assert hits <= mat | {slab}, (box, point)
    # The spawn clears the apex plane by what the mat's other courses have.
    assert 0.0 <= _robot_corner_zs(sim).min() - RACE_APEX < 0.015


# --- T69 --------------------------------------------------------------------


def test_every_drawn_race_scenario_keeps_the_patch_under_the_robot_and_the_lane() -> None:
    race = TERRAINS["race"]
    sim = _race_sim()
    y_min, y_max, x_min, x_max = _robot_spheres(sim)
    reach = sim.front_reach()
    for scenario in _race_draws():
        layout = course_layout(race, scenario)
        assert layout.order[0] == 0
        start, end = layout.bump_windows[0]
        assert start <= y_min and y_max < end, scenario.bump_shift
        centre, half = layout.bump_x
        for x in (x_min, x_max, -LANE_HALF, LANE_HALF):  # the robot and the whole lane
            assert abs(x - centre) <= half, (x, scenario.bump_shift)
        assert layout.ramp[2] >= reach  # no scenario starts on the slope
        assert layout_spawn_height(layout) == RACE_APEX

    # The half turn and the extreme shifts, in the model: over the whole lane
    # a scan along y meets the mat (grooves apart) from behind the robot to
    # past its front, whatever the drawn pose.
    mat = set(bump_geom_ids(sim.model).tolist())
    ys = np.linspace(y_min, y_max, 80)
    for shift in ((0.0, 0.0, 0), (0.999, 0.999, 0), (0.0, 0.0, 1), (0.999, 0.999, 1), (0.3, 0.7, 1)):
        sim._apply_course(Scenario(bump_shift=shift))
        mujoco.mj_forward(sim.model, sim.data)
        for x in (-LANE_HALF + 0.001, -RACE_BODY_X, 0.0, RACE_BODY_X, LANE_HALF - 0.001):
            hits = [_geom_below_the_robot(sim, x, float(y)) for y in ys]
            share = sum(hit in mat for hit in hits) / len(hits)
            assert share > 0.85, (shift, x, share)
    sim._apply_course(NOMINAL)


# --- T70 --------------------------------------------------------------------


def test_race_spawn_follows_the_mat_not_the_ramp_ahead() -> None:
    # Within 1 m of the start line lies the ramp (its foot at 0.6 m when the
    # turf is drawn next, 7.8 cm high at 1 m): the spawn must not clear it.
    sim = _race_sim()
    nominal = float(sim.model.qpos0[2])
    swapped = Scenario(course_order=(0, 2, 1), section_heights=(None, None, 0.016))
    sim._apply_course(swapped)
    assert layout_spawn_height(sim._course_layout) == RACE_APEX
    assert float(sim.model.qpos0[2]) == nominal
    assert 0.0 <= _robot_corner_zs_after_reset(sim).min() - RACE_APEX < 0.015
    sim._apply_course(NOMINAL)
    # ... and at s = 0 the old rule stands: the maximum within 1 m.
    lab = course_layout(TERRAINS["lab"], Scenario(course_order=(2, 0, 1)))
    assert layout_spawn_height(lab) == APEX
    assert layout_spawn_height(course_layout(TERRAINS["lab"])) == 0.008


def _robot_corner_zs_after_reset(sim: HexapodSim) -> np.ndarray:
    mujoco.mj_resetData(sim.model, sim.data)
    mujoco.mj_forward(sim.model, sim.data)
    return _robot_corner_zs(sim)


# --- T71 --------------------------------------------------------------------


def test_race_edge_rule_and_duration_cap_follow_the_start_offset() -> None:
    race = TERRAINS["race"]
    cap = (COURSE_AHEAD_M - RACE_START - TERRAIN_EDGE_MARGIN) / COURSE_MAX_SPEED
    assert max_rollout_seconds(race) == pytest.approx(cap)
    check_duration(30.0, (race,))  # --race fits
    check_duration(32.8, (TERRAINS["lab"],))
    with pytest.raises(ValueError, match="at most"):
        check_duration(32.8, (race,))  # 32.57 s on race
    sim = _race_sim()
    far = COURSE_AHEAD_M - RACE_START - TERRAIN_EDGE_MARGIN
    near = COURSE_BEHIND_M + RACE_START - TERRAIN_EDGE_MARGIN

    def left(y: float, x: float = 0.0) -> bool:
        sim.data.xpos[sim.core_body, :2] = (x, y)
        return sim._left_the_terrain()

    assert not left(far - 0.01) and left(far + 0.01)
    assert not left(-(near - 0.01)) and left(-(near + 0.01))
    assert left(0.0, COURSE_WIDTH_M / 2 - TERRAIN_EDGE_MARGIN + 0.01)
    # s = 0: the old 49.25 m on both sides.
    lab = HexapodSim(terrain=TERRAINS["lab"])
    lab.data.xpos[lab.core_body, :2] = (0.0, 49.24)
    assert not lab._left_the_terrain()
    lab.data.xpos[lab.core_body, :2] = (0.0, 49.26)
    assert lab._left_the_terrain()
    lab.data.xpos[lab.core_body, :2] = (0.0, -49.26)
    assert lab._left_the_terrain()


# --- T72 --------------------------------------------------------------------


def test_section_heights_move_the_slabs_ramp_spawn_and_are_restored(  # noqa: PLR0915
    tripod: OscillatorController,
) -> None:
    race = TERRAINS["race"]
    tan_10 = math.tan(math.radians(10.0))
    scenario = Scenario(course_order=(0, 2, 1), section_heights=(None, None, 0.014))
    layout = course_layout(race, scenario)
    assert [s.height for s in layout.surfaces] == [0.003, 0.004, 0.014]
    assert layout.base_height == 0.014  # the ramp rests on the raised turf
    np.testing.assert_allclose(
        _z(layout, [0.7, 1.61]), [0.014 + 0.1 * tan_10, 0.004], atol=1e-12,
    )
    # A raised mat keeps its strips on its slab.
    raised_mat = course_layout(race, Scenario(section_heights=(0.005, None, None)))
    assert raised_mat.surfaces[0].slab_height == pytest.approx(0.003)
    assert raised_mat.bump_base == 0.005
    assert np.isclose(_z(raised_mat, [0.0])[0], 0.005 + 0.009)
    # None (the field, or an entry) is nominal, float for float.
    assert course_layout(race, Scenario(section_heights=None)) == course_layout(race)
    assert course_layout(race, Scenario(section_heights=(None, None, None))) == course_layout(race)
    assert course_layout(race, Scenario(section_heights=(0.003, 0.004, 0.008))) == course_layout(race)

    # The field: plain default, a tuple however built, on disk only when set.
    assert Scenario().section_heights is None
    assert "section_heights" not in Scenario().to_dict()
    assert Scenario(section_heights=[None, None, 0.01]) == Scenario(section_heights=(None, None, 0.01))
    assert hash(Scenario(section_heights=[None, 0.01])) == hash(Scenario(section_heights=(None, 0.01)))
    through_json = json.loads(json.dumps(scenario.to_dict()))
    assert through_json["section_heights"] == [None, None, 0.014]
    assert Scenario.from_dict(through_json) == scenario

    # Bad values fail in the layout, before a float is written.
    for bad, match in (
        ((0.01, 0.01), "section_heights"),
        ((None, None, 0.0161), "section_heights"),
        ((None, None, -0.001), "section_heights"),
        ((0.001, None, None), "section_heights"),  # below the mat's strip thickness
    ):
        with pytest.raises(ValueError, match=match):
            course_layout(race, Scenario(section_heights=bad))

    sim = _race_sim()
    model = sim.model
    boxes = _floor_boxes(sim)
    before = _lab_snapshot(sim)
    nominal_spawn = float(model.qpos0[2])
    nominal = sim.rollout(tripod)
    seen: dict[str, object] = {}

    def look(s: HexapodSim) -> None:
        if seen:
            return
        seen["tops"] = [float(model.geom_pos[boxes[f"floor_{k}"], 2] + COURSE_SLAB_M / 2)
                        for k in range(3)]
        seen["floor"] = s.floor_height(np.array([[0.2, 0.7], [0.2, 1.7]]))
        seen["ray"] = _ray_down(s, 0.2, 0.7)
        seen["spawn"] = float(model.qpos0[2])
        seen["clearance_floor"] = s._course_layout.surfaces[2].height

    raised = sim.rollout(tripod, scenario=scenario, on_step=look)
    np.testing.assert_allclose(seen["tops"], [RACE_SLAB, 0.014, 0.004], atol=1e-12)
    np.testing.assert_allclose(seen["floor"], [0.014 + 0.1 * tan_10, 0.004], atol=1e-12)
    assert seen["ray"][0] == pytest.approx(0.014 + 0.1 * tan_10, abs=1e-9)
    assert seen["ray"][1] == boxes["ramp_up"]
    assert seen["spawn"] == nominal_spawn  # the mat's apex decides it, not the turf
    assert seen["clearance_floor"] == 0.014
    plain = sim.rollout(tripod, scenario=replace(scenario, section_heights=None))
    assert raised != plain
    # Restored to the bit (T20 style), on the way out of a failing rollout too.
    _assert_same_lab_arrays(sim, before)

    def boom(s: HexapodSim) -> None:
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        sim.rollout(tripod, scenario=scenario, on_step=boom)
    _assert_same_lab_arrays(sim, before)
    assert sim.rollout(tripod) == nominal

    # A course without the field set anywhere, and a plain floor: ignored.
    flat = HexapodSim(terrain=TERRAINS["flat"])
    assert flat.rollout(tripod, scenario=scenario) == flat.rollout(tripod)


# --- T73 --------------------------------------------------------------------


def test_slab_colours_follow_the_section_and_touch_no_physics(tripod: OscillatorController) -> None:
    from hexapod.terrain import surface_rgba

    sim = _race_sim()
    model = sim.model
    boxes = _floor_boxes(sim)

    def rgba(k: int) -> np.ndarray:
        return model.geom_rgba[boxes[f"floor_{k}"]].copy()

    def expected(index: int) -> np.ndarray:
        return np.array(surface_rgba(index), dtype=model.geom_rgba.dtype)

    pad = model.geom_rgba[boxes["floor"]].copy()
    for k in range(7):
        np.testing.assert_array_equal(rgba(k), expected(k % 3), err_msg=str(k))
    before = _lab_snapshot(sim)
    assert "geom_rgba" in LAB_ARRAYS  # T20 / T52 restore it

    seen: dict[str, np.ndarray] = {}

    def look(s: HexapodSim) -> None:
        if not seen:
            seen.update({str(k): rgba(k) for k in range(4)})
            seen["pad"] = model.geom_rgba[boxes["floor"]].copy()

    scenario = Scenario(course_order=(0, 2, 1))
    result = sim.rollout(tripod, scenario=scenario, on_step=look)
    np.testing.assert_array_equal(seen["0"], expected(0))
    np.testing.assert_array_equal(seen["1"], expected(2))  # the turf is in slot 1 now
    np.testing.assert_array_equal(seen["2"], expected(1))
    np.testing.assert_array_equal(seen["3"], expected(0))
    np.testing.assert_array_equal(seen["pad"], pad)  # the pad keeps its look
    _assert_same_lab_arrays(sim, before)

    # Colour is no physics: scrambled during the rollout, the result is the same.
    def scramble(s: HexapodSim) -> None:
        model.geom_rgba[sim._slabs[sim._coloured]] = (0.1, 0.9, 0.2, 1.0)

    assert sim.rollout(tripod, scenario=scenario, on_step=scramble) == result
    _assert_same_lab_arrays(sim, before)


# --- T74 --------------------------------------------------------------------


def test_fifteen_second_race_rollouts_run_without_a_mujoco_warning(
    tripod: OscillatorController,
) -> None:
    sim = _race_sim()
    assert MIN_EVAL_SECONDS == 15.0
    warnings: list[int] = []

    def look(s: HexapodSim) -> None:
        warnings.append(int(sum(w.number for w in s.data.warning)))

    draws = _race_draws(4, seed=11)
    for scenario in (NOMINAL, *draws):
        warnings.clear()
        result = sim.rollout(tripod, 15.0, scenario=scenario, on_step=look)
        assert len(warnings) >= 15 * 50, scenario
        assert max(warnings) == 0, scenario
        assert not result.off_terrain, scenario
        assert result.lane is None


# --- T88 --------------------------------------------------------------------


def test_the_race_mat_body_follows_its_section_height(tripod: OscillatorController) -> None:
    # The profile (floor_height, clearance, spawn) and the physical bumps read
    # the mat's height separately: a ray down a tallest terrace clear of the
    # robot must meet the apex where the envelope says it is.
    sim = _race_sim()
    model = sim.model
    nominal_spawn = float(model.qpos0[2])
    nominal_z = float(model.body_pos[sim._mat_body, 2])
    assert nominal_z == pytest.approx(RACE_SLAB)
    _robot_spheres(sim)  # the model at spawn
    mat = bump_geom_ids(model)
    clear = mat[sim.data.geom_xpos[mat, 0] > RACE_BODY_X + 0.02]
    top = clear[np.argmax(sim.data.geom_xpos[clear, 2])]
    x, y = (float(v) for v in sim.data.geom_xpos[top, :2])
    assert _ray_down(sim, x, y) == (pytest.approx(RACE_APEX, abs=1e-6), top)
    for height in (0.005, 0.014, 0.016):
        seen: dict[str, float] = {}

        def look(s: HexapodSim, seen: dict[str, float] = seen) -> None:
            if seen:
                return
            seen["body"] = float(model.body_pos[s._mat_body, 2])
            seen["apex"], seen["geom"] = _ray_down(s, x, y)
            seen["floor"] = float(s.floor_height(np.array([[x, y]]))[0])
            seen["spawn"] = float(model.qpos0[2])

        sim.rollout(tripod, scenario=Scenario(section_heights=(height, None, None)), on_step=look)
        assert seen["body"] == pytest.approx(height - 0.002)
        assert seen["geom"] == top
        assert seen["apex"] == pytest.approx(height + 0.009, abs=1e-6)
        assert seen["floor"] == pytest.approx(height + 0.009, abs=1e-12)
        assert seen["spawn"] == pytest.approx(nominal_spawn + height - 0.003, abs=1e-12)
        assert float(model.body_pos[sim._mat_body, 2]) == nominal_z  # restored
        assert float(model.qpos0[2]) == nominal_spawn
