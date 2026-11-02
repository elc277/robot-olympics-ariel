"""Terrains for the walking experiments, built on ARIEL's world classes.

ARIEL has no friction API: every geom compiles with MuJoCo's default
``friction=[1.0, 0.005, 0.0001]`` and priority 0, and MuJoCo then uses the
element-wise *max* of the two touching geoms. Lowering only the floor's
friction would therefore do nothing, so the floor gets ``priority=1`` and its
coefficients win every robot/floor contact.

The friction numbers are placeholders (assumption) until they are calibrated
against the real lab surfaces.

Course model (experiments/course_design.md)
-------------------------------------------
A *course* is a ``Terrain`` whose ``sections`` hold the surfaces of the race
track: forward is world +y, the start line is y = 0, slot k (y in
[k L, (k + 1) L)) carries surface ``k mod n`` and the whole 50 m behind the
start carries slot 0's surface. A uniform two-sided ramp (angle, horizontal
run per side, foot position) can sit on top. The pure geometry lives here:
``CourseLayout`` (the surfaces per slot and the effective ramp of one
rollout), ``course_floor_height`` (the exact floor profile, the upper
envelope of the box top faces) and ``ramp_boxes`` (the pose of the two
sloped boxes). ``build_world`` lays the course out as one box geom per
static body (the back pad, ``floor_k`` per section, the two ramp boxes), the
configuration whose in-place mutation was verified; ``HexapodSim`` then
rewrites those geoms per scenario.

The real course (experiments/surface_design.md)
-----------------------------------------------
``TERRAINS["course"]`` is the generic placeholder course of 17-29 Oct (kept
for the stored runs evolved on it); ``TERRAINS["lab"]`` is the real course:
cardboard, fake grass (``turf``) and the bumpy rubber mat (``bumpmat``),
three plain presets usable alone as "quick look" floors. New course fields:
a ramp *tied* to a section (``ramp_in`` + ``ramp_offset``: the foot follows
that section's slot under every permutation; ``ramp_top`` adds a plateau;
``ramp_surface`` lets the ramp carry another surface), and per-section bump
fields (``bumps`` names a ``BumpPattern``, ``bump_strips`` the strip
orientation, ``bump_patches`` how many occurrences of the mat slot carry
bumps, ``bump_seed`` the layout seed). The mat is exact convex geometry
(``bump_patch_geometry``: strips and stepped Reuleaux-pyramid hulls, pure),
built by ``_add_course`` as the geoms of ONE static body ``bumpmat`` (three
mesh assets, one per bump size) that ``HexapodSim`` moves per scenario
through ``body_pos`` / ``body_quat``; ``bump_geom_ids`` lists its geoms and
``bump_contact_params`` maps a scenario's ``bump_softness`` (mm of apex
penetration under a 12 N brick corner beyond the rigid build's own) to the
hulls' solref / solimp through ``BUMP_SOFTNESS_TABLE``, calibrated by the
design's S12 probe. The
floor envelope (``course_floor_height``) is the plane through the bump tops
inside the built patch windows only; everywhere else the mat slot is its
flat slab. A nominal ``ramp_top > 0`` adds the plateau box ``ramp_top`` as
a third one-geom static body (``floor_geom_ids`` then ends with it).
``pile`` (the turf's unloaded pile above ``height``) is a field for the
compliance probe of the design's task S6a.

The race course (experiments/surface_design.md S14): ``TERRAINS["race"]`` is
the real course as the user described it on 30 Oct, the robot standing on the
mat. ``start_offset`` puts the start line (y = 0, where the core spawns) that
far into slot 0: slot k covers y in [k L - s, (k + 1) L - s) and everything
that hangs on the slots follows (back pad, slabs, tied ramp, mat body and
windows, floor profile, edge rule, duration cap). An absolute ``ramp_at``
stays a distance from the start line. With s > 0 the spawn clears only the
floor under the body (``COURSE_START_SPAWN_RADIUS_M``), not the ramp ahead.
At s = 0 every statement computes what it computed before, to the bit.
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import mujoco
import numpy as np
from ariel.simulation.environments import CompoundWorld, SimpleFlatWorld
from ariel.simulation.environments._base_world import BaseWorld
from ariel.utils.noise_gen import PerlinNoise

FLOOR_GEOM = "floor"
FLOOR_SIZE_M = 10.0  # visual size of the flat floors; MuJoCo planes are infinite
# Heightfields are finite, so the rugged floor is made large enough that a
# robot starting in the middle cannot reach the edge within a rollout.
# 40 m holds rollouts up to 38.5 s; each doubling of the side costs a
# process about 4x the heightfield memory (~0.2 GB at 40 m, ~0.7 GB at 80 m).
RUGGED_SIZE_M = 40.0
HEIGHTMAP_CELLS = 800  # 0.05 m per cell
TERRAIN_EDGE_MARGIN = 0.75  # m, more than a leg's reach
# Upper bound on walking speed used to size rollouts against the edge: about
# 2.5 times the fastest evolved gait so far (0.2 m/s).
MAX_PLAUSIBLE_SPEED = 0.5  # m/s

# Course geometry (course_design.md 2.1). Forward is world +y; x is lateral.
COURSE_SLAB_M = 0.10  # thickness of every floor box (half 0.05)
COURSE_WIDTH_M = RUGGED_SIZE_M  # boxes span x in [-20, 20]
COURSE_AHEAD_M = 50.0  # section boxes from y = 0 to 50 m
COURSE_BEHIND_M = 50.0  # the back pad, one box, y in [-50, 0]
# Forward speed bound for the course rollout cap: stiff geared gaits do
# 1.1-1.2 m/s, so 1.5 m/s cannot reach the 50 m edge within 32.8 s.
COURSE_MAX_SPEED = 1.5  # m/s
RAMP_SLAB_M = 0.10  # thickness of the two ramp boxes
RAMP_PARK_Z = -5.0  # z of a ramp box that is "off"
RAMP_PARKED_HALF_LENGTH_M = 0.25  # y half-size of a parked ramp box
COURSE_START_CLEAR_M = 1.0  # an absolute ramp foot is at least this far ahead of the start
# The far edge rule: nothing of the course model may lie past it.
COURSE_END_M = COURSE_AHEAD_M - TERRAIN_EDGE_MARGIN
# Validation bands of the course fields (the CLI/randomisation bands stay
# inside them): the step is a carpet edge, the box geometry is exact below
# 45 deg, a section shorter than a foot or longer than the course is a typo.
MAX_STEP_M = 0.01
# A scenario's drawn section height (S14) may go higher than a nominal step:
# the turf's firm top is unmeasured, the user measured 14 mm unloaded, and the
# drawn surfaces are boxes all the same (design 2.4 allows the raise; the
# nominal cap stays, so every validation of a preset or a flag stands).
MAX_SECTION_HEIGHT_M = 0.016
MAX_RAMP_ANGLE_DEG = 30.0
RAMP_RUN_RANGE_M = (0.05, 5.0)
SECTION_LENGTH_RANGE_M = (0.25, 10.0)
# Real-course fields (surface_design.md 3.2, 4.2, S6a): a plateau of up to
# 2 m, the mat patch is two tiles abreast = the lane (FILL-7.3-r5), the
# turf's unloaded pile is 20-32 mm (1.3; literature and photo guesses, the
# user measured 14 mm in total, 30 Oct, and the S6a probe found no reason to
# model a pile: S14, ``pile`` keeps only this range).
MAX_RAMP_TOP_M = 2.0
COURSE_BUMP_WIDTH_M = 1.5  # m, default width of the bump patch in x (centred on the lane)
# With a start offset the spawn clears the floor within this distance of the
# start line, not 1 m: the body is what stands there (the race body reaches
# +0.537 m at spawn), and a ramp's foot can lie 0.6 m ahead (surface_design.md
# 2.4 item 2, S14).
COURSE_START_SPAWN_RADIUS_M = 0.55
MAX_PILE_M = 0.05
BUMP_STRIPS = ("across", "along")  # strips across the course (user fact) or along it
BUMP_STRIP_MARGIN_M = 0.001  # a bump's footprint stays this far inside its strip's flat part
BUMP_BODY = "bumpmat"  # the one static body holding every strip and bump of the mat
# Its geoms are named after the rows of ``bump_patch_geometry`` (strip boxes
# ``bumpmat_strip_i``, bump hulls ``bumpmat_bump_i``) and the mesh assets
# after the pattern's size index (``bumpmat_hull_j``).
BUMP_STRIP_GEOM = f"{BUMP_BODY}_strip_"
BUMP_HULL_GEOM = f"{BUMP_BODY}_bump_"
BUMP_MESH_ASSET = f"{BUMP_BODY}_hull_"
BUMP_RGBA = (0.12, 0.12, 0.12, 1.0)  # the mat is black rubber (cosmetic)
RAMP_TOP_GEOM = "ramp_top"  # the plateau box (built only when the nominal ramp_top > 0)
# The mat's compliance (surface_design.md 4.4): a scenario's ``bump_softness``
# is mm of bump-apex penetration under the S12 probe BEYOND the rigid build's
# own (``BUMP_RIGID_PENETRATION_MM``), written per rollout into the bump
# hulls' solref / solimp (``bump_contact_params``); 0 or None = MuJoCo's
# defaults = the rigid build, bit for bit, and every positive value is a
# setting of its own (no dead zone: the band 0-1.5 mm of the lab block is
# continuous). The cap is the end of the corner-on-terrace regime below.
BUMP_RIGID_SOLREF = (0.02, 1.0)  # MuJoCo's default (timeconst, dampratio)
BUMP_RIGID_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)  # MuJoCo's default (d0, dwidth, width, ...)
MAX_BUMP_SOFTNESS_MM = 3.0
# The calibration (task S12, 30 Oct; durable record: the probe scripts and
# logs in experiments/results/s12_softness/ and
# tests/test_course.py::test_bump_softness_is_calibrated_on_the_probe, which
# rebuilds the probe): a 10 cm brick (0.055 kg) on a vertical slide joint,
# its body diagonal vertical so one corner rests on the top terrace of a
# large bump of the lab mat, loaded to 12 N by xfrc_applied and settled
# 1.5 s in the real ``lab`` world (ARIEL's solver, timestep 0.002); the rows
# are the measured apex penetration (mm, apex plane minus the corner) per
# solref timeconst with dampratio 1 and MuJoCo's default solimp
# (probe_softness.log, probe_fine.log, probe_transition.log). THE UNIT IS
# NOT THE LAB'S: the probe's unconstrained acceleration is a0 = F / m =
# 218 m/s^2, while LAB_CHECKLIST.md 7.3 row 8 squeezes a bump with the brick
# + bottle under gravity (~1.2 kg, a0 = g), and MuJoCo's soft-contact
# penetration scales with a0, not with the force: the lab's own probe,
# rebuilt in the sim, reads 0.035 mm at the defaults and 0.08 / 0.14 / 0.21 /
# 0.29 mm at the settings this scale calls 0.31 / 0.88 / 1.68 / 2.65 mm
# (~0.1 x; 7-11 x the other way along the table: probe_a0.log section 3
# has the row-by-row conversion). Convert a measured
# squeeze through that log, never by taking it as a softness; a measured
# squeeze beyond ~0.3 mm lies past this table (re-run probe_a0.py at the
# lab's a0, or re-base the scale: S8 / FILL-7.3-r8).
# Why the timeconst axis: MuJoCo's penetration grows ~quadratically with the
# timeconst and its friction creep (a 12 N corner under 3.1 N of tangential
# load on a flat at the mat's friction) only linearly, 38 mm/s at the
# defaults, 67 mm/s at tc 0.04 (0.88 mm beyond the defaults); the impedance
# axis (solimp d0 = dwidth lowered, timeconst 0.02) reaches the same
# penetration with 134 mm/s, 2 x the creep (3.3 x the creep added beyond the
# defaults), and a dampratio below 1 bounces (the probe never settles). The
# defaults are not rigid under this load: the first row is their own 0.533
# mm, which the relative scale subtracts. Up to
# tc 0.0638 (3.604 mm) the corner sits on the top terrace (one contact,
# vertical normal, 12.00 N); at 0.0639 the brick's faces drop onto the hull's
# flanks (4.43 mm, normal tilted 35 deg, 14.7 N): the table ends at tc 0.0632
# = the cap, 3.0 mm beyond the defaults, inside the terrace regime. Between
# rows the timeconst is interpolated linearly; the test pins the probe to
# 0.05 mm on a 0.25 mm grid over the whole scale. The race body's own feet
# see a0 = F x (J M^-1 J^T)_nn of 70-85 m/s^2 (tripod stance median; p95
# 170-180) and penetrate the hulls ~0.5 mm (median) at the defaults
# (probe_foot_mass.log), so a table value is the squeeze of a firm step, not
# of every step (assumption).
BUMP_RIGID_PENETRATION_MM = 0.533  # the defaults' own apex penetration under the probe
BUMP_SOFTNESS_TABLE: tuple[tuple[float, float], ...] = (  # (apex penetration mm, solref timeconst s)
    (0.533, 0.0200), (0.606, 0.0225), (0.681, 0.0250), (0.757, 0.0275), (0.841, 0.0300),
    (0.942, 0.0325), (1.084, 0.0350), (1.244, 0.0375), (1.416, 0.0400), (1.598, 0.0425),
    (1.792, 0.0450), (1.997, 0.0475), (2.212, 0.0500), (2.677, 0.0550), (2.977, 0.0580),
    (3.186, 0.0600), (3.293, 0.0610), (3.402, 0.0620), (3.512, 0.0630), (3.535, 0.0632),
)

# The fields a Terrain had before the course model, in order: to_dict always
# writes them, so old config.json / best.json entries round-trip unchanged.
_OLD_FIELDS = (
    "name", "friction", "torsional", "rolling", "condim", "relief", "feature_size", "seed",
)
_RAMP_FIELDS = ("ramp_angle_deg", "ramp_run", "ramp_at")
# The tied-ramp scenario fields course_layout reads (surface_design.md 3.2).
_TIED_RAMP_FIELDS = ("ramp_offset", "ramp_top")
# A section with ``bumps`` set writes all four to disk (as a ramped course
# writes _RAMP_FIELDS): config.json / best.json fix the world of a run.
_BUMP_FIELDS = ("bumps", "bump_strips", "bump_patches", "bump_seed")
# The surface properties a course copies from its first section (they
# describe slot 0, the surface under the robot at the start).
_SURFACE_FIELDS = ("friction", "torsional", "rolling", "condim")


def _check_number(terrain: str, field: str, value: object, low: float, high: float) -> float:
    """``value`` as a float, or ``ValueError`` naming ``field``."""
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value)):
        msg = f"terrain {terrain!r}: {field} must be a number, got {value!r}"
        raise ValueError(msg)
    if not low <= value <= high:
        msg = f"terrain {terrain!r}: {field} must be between {low:g} and {high:g}, got {value!r}"
        raise ValueError(msg)
    return float(value)


def _check_int(terrain: str, field: str, value: object, low: int) -> int:
    """``value`` as an int >= ``low``, or ``ValueError`` naming ``field``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < low:
        msg = f"terrain {terrain!r}: {field} must be an integer >= {low}, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _check_name(terrain: str, field: str, value: object) -> str:
    """``value`` as a str (any, "" included), or ``ValueError`` naming ``field``."""
    if not isinstance(value, str):
        msg = f"terrain {terrain!r}: {field} must be a name (a string), got {value!r}"
        raise ValueError(msg)
    return value


def _check_ramp(
    terrain: str, angle_deg: object, run: object, at: object, top: object = 0.0,
    start_offset: float = 0.0,
) -> tuple[float, float, float, float]:
    """The ramp parameters as floats, or ``ValueError`` naming the bad one.

    ``at`` is the absolute foot position (``ramp_at``), which must keep
    ``COURSE_START_CLEAR_M`` from the start line and leave the ramp on the
    course, which ends ``start_offset`` earlier when the start line lies
    inside slot 0. A tied ramp ignores ``ramp_at`` and has its foot checked by
    ``_check_tied_foot``: its callers pass ``start_offset`` 0 here (the number
    is drawn and stored, and only has to fit as on any other course; this is
    also what ``evolve.preflight`` checks).
    """
    end = COURSE_END_M - start_offset
    angle_deg = _check_number(terrain, "ramp_angle_deg", angle_deg, 0.0, MAX_RAMP_ANGLE_DEG)
    run = _check_number(terrain, "ramp_run", run, *RAMP_RUN_RANGE_M)
    at = _check_number(terrain, "ramp_at", at, COURSE_START_CLEAR_M, COURSE_END_M)
    top = _check_number(terrain, "ramp_top", top, 0.0, MAX_RAMP_TOP_M)
    if at + 2 * run + top > end:
        plateau = f" + {top:g} m ramp_top" if top else ""
        msg = (f"terrain {terrain!r}: ramp_at + 2 ramp_run{plateau} must stay within "
               f"{end:g} m of the start, got {at:g} + 2 x {run:g}{plateau}")
        raise ValueError(msg)
    return angle_deg, run, at, top


def _check_tied_foot(
    terrain: str, ramp_in: str, at: float, run: float, top: float,
) -> float:
    """The foot of a ramp tied to section ``ramp_in``, in metres from the start
    of slot 0, must leave the ramp inside the course (no start clearance: it
    may begin at the section's edge). A start offset moves foot and course
    end alike, so it changes nothing here."""
    if at + 2 * run + top > COURSE_END_M:
        plateau = f" + {top:g} m top" if top else ""
        msg = (f"terrain {terrain!r}: ramp_in {ramp_in!r}: the ramp (foot at {at:g} m, "
               f"2 x {run:g} m{plateau}) must stay within {COURSE_END_M:g} m of the start")
        raise ValueError(msg)
    return at


def _plain_preset(name: str) -> Terrain | None:
    """The single-surface preset called ``name``, if there is one (looked up
    at call time: the presets are built after the class)."""
    presets = globals().get("TERRAINS", {})
    terrain = presets.get(name)
    return None if terrain is None or terrain.is_course else terrain


@dataclass(frozen=True)
class BumpPattern:
    """One tile pattern of the bumpy mat (surface_design.md 4.2): strips of
    rubber ``strip_pitch`` apart separated by grooves, one stepped
    Reuleaux-triangular pyramid per ``pitch`` along every strip.

    Attributes
    ----------
    sizes
        ``(height, width)`` of the bump sizes, cycled along a strip (the
        user's three: 0.9 x 3, 0.7 x 2.5, 0.5 x 2 cm).
    pitch
        Metres centre to centre along a strip (the user: 2-3 cm gaps).
    jitter
        Metres of random offset along the strip, +- (assumption).
    strip_pitch, groove_width, strip_thickness
        Metres: strip + groove, the groove's width and its depth (= the strip's
        thickness above the slab; assumptions until FILL-Q4).
    terrace
        Metres per terrace of the stepped pyramid (the user: ~1 mm).
    zigzag
        Lateral offset of a bump inside its strip as a fraction of the free
        half-width, drawn uniformly, alternating sides.
    """

    sizes: tuple[tuple[float, float], ...] = ((0.009, 0.030), (0.007, 0.025), (0.005, 0.020))
    pitch: float = 0.050
    jitter: float = 0.004
    strip_pitch: float = 0.055
    groove_width: float = 0.003
    strip_thickness: float = 0.002
    terrace: float = 0.001
    zigzag: tuple[float, float] = (0.3, 1.0)

    def __post_init__(self) -> None:
        sizes = tuple((float(h), float(w)) for h, w in self.sizes)
        if not sizes or any(h <= 0 or w <= 0 for h, w in sizes):
            msg = f"bump pattern: sizes must hold positive (height, width) pairs, got {self.sizes!r}"
            raise ValueError(msg)
        object.__setattr__(self, "sizes", sizes)
        for name in ("pitch", "strip_pitch", "groove_width", "strip_thickness", "terrace"):
            if not (isinstance(getattr(self, name), numbers.Real) and getattr(self, name) > 0):
                msg = f"bump pattern: {name} must be positive, got {getattr(self, name)!r}"
                raise ValueError(msg)
        if not (isinstance(self.jitter, numbers.Real) and self.jitter >= 0):
            msg = f"bump pattern: jitter must be >= 0, got {self.jitter!r}"
            raise ValueError(msg)
        if self.groove_width >= self.strip_pitch:
            msg = "bump pattern: groove_width must be smaller than strip_pitch"
            raise ValueError(msg)
        lo, hi = self.zigzag
        if not 0 <= lo <= hi <= 1:
            msg = f"bump pattern: zigzag must be 0 <= lo <= hi <= 1, got {self.zigzag!r}"
            raise ValueError(msg)

    @property
    def apex_height(self) -> float:
        """The tallest bump above the strip top (the walking base)."""
        return max(height for height, _ in self.sizes)

    @property
    def strip_half_width(self) -> float:
        """Half of a strip's flat part (strip pitch minus the groove)."""
        return (self.strip_pitch - self.groove_width) / 2


# The one tile pattern of the real mat (user, 29 Oct: all tiles alike). Its
# numbers are pinned by a literal test: every stored lab run rebuilds its
# world from its config.json and this pattern, so a change is a visible event.
BUMP_PATTERNS: dict[str, BumpPattern] = {"sparse": BumpPattern()}


@dataclass(frozen=True)
class Terrain:
    """A floor surface, or a course of several (``sections``).

    Attributes
    ----------
    friction
        Sliding friction coefficient of robot/floor contacts.
    torsional, rolling
        MuJoCo torsional / rolling friction coefficients.
    condim
        MuJoCo contact dimensionality (3 = sliding only, 4 = + torsional).
    relief
        Peak-to-peak height of the bumps in metres. 0 = flat plane.
    feature_size
        Approximate horizontal size of one bump in metres.
    seed
        Seed of the Perlin heightmap, so a rugged terrain is reproducible.
    sections
        Empty for a single surface. For a course: the surfaces in slot
        order; slot k of ``section_length`` metres along +y carries
        ``sections[k mod n]``. A course's own ``friction``, ``torsional``,
        ``rolling`` and ``condim`` equal its first section's (slot 0, the
        surface under the robot at the start); build one with ``as_course``.
    section_length
        Metres per section (course only).
    height
        Top of this surface above z = 0, in metres (sections only: the
        carpet edge step, at most 1 cm). On a mat section it is the walking
        base, the strip top; the slab top lies ``strip_thickness`` lower, so
        with ``bumps`` set ``height`` must be at least that thickness.
    ramp_angle_deg, ramp_run, ramp_at
        Nominal ramp of a course: slope angle (0 = no ramp), horizontal run
        of each side and the distance from the start line to the foot of the
        up-slope (at least ``COURSE_START_CLEAR_M``). The ramp rests on the
        surface of the slot that contains its foot.
    ramp_in, ramp_offset
        A ramp tied to the section named ``ramp_in`` ("" = absolute
        ``ramp_at``): its foot lies ``ramp_offset`` metres from the start of
        that section's slot under every permutation, with that section's
        height as base; ``ramp_at`` is then ignored (surface_design.md 3.2).
        The ramp must fit the course from the last slot, since the shuffle
        may draw the section there.
    ramp_top
        Metres of flat top between the up and the down slope (0 = none).
    ramp_surface
        "" = the ramp carries the surface of the slot under its foot; else a
        section name or a plain preset name (a bare board).
    bumps, bump_strips, bump_patches, bump_seed
        A section with ``bumps`` naming a ``BUMP_PATTERNS`` entry is the
        bumpy mat: strips ``bump_strips`` ("across" the course or "along"
        it), bump geometry on the first ``bump_patches`` occurrences of its
        slot, laid out from ``bump_seed``. "" = a flat section. Bumps need a
        course: a plain floor with ``bumps`` set stays a plane.
    pile
        Metres of soft pile above ``height`` (the turf; a probe field, 0 =
        a rigid sheet).
    start_offset
        Metres from the start of slot 0 to the start line y = 0, where the
        core spawns, in [0, ``section_length``): slot k covers y in
        [k L - s, (k + 1) L - s) and the back pad ends at y = -s, so a whole
        robot can stand inside the first section (course only).
    bump_width
        Metres of bump patch across the course on a mat section; it must
        cover the lane plus the shift of ``CourseRandomization.bump_shift``
        to leave no flat stripe along a wall.

    The course fields have plain defaults and are validated on their own,
    so every pre-course construction and pickle still works; plain floors
    serialise to the eight old keys.
    """

    name: str
    friction: float = 1.0
    torsional: float = 0.005
    rolling: float = 0.0001
    condim: int = 3
    relief: float = 0.0
    feature_size: float = 0.4
    seed: int = 0
    sections: tuple[Terrain, ...] = ()
    section_length: float = 1.0
    height: float = 0.0
    ramp_angle_deg: float = 0.0
    ramp_run: float = 0.4
    ramp_at: float = 1.0
    ramp_in: str = ""
    ramp_offset: float = 0.0
    ramp_top: float = 0.0
    ramp_surface: str = ""
    bumps: str = ""
    bump_strips: str = "across"
    bump_patches: int = 2
    bump_seed: int = 2027
    pile: float = 0.0
    start_offset: float = 0.0
    bump_width: float = COURSE_BUMP_WIDTH_M

    def __post_init__(self) -> None:
        if isinstance(self.sections, (str, bytes, dict)) or not hasattr(self.sections, "__iter__"):
            msg = f"terrain {self.name!r}: sections must be a sequence of terrains"
            raise ValueError(msg)
        sections = tuple(
            Terrain(**section) if isinstance(section, dict) else section
            for section in self.sections
        )
        if any(not isinstance(section, Terrain) for section in sections):
            msg = f"terrain {self.name!r}: sections must hold Terrain values or their dicts"
            raise ValueError(msg)
        object.__setattr__(self, "sections", sections)

        _check_number(self.name, "section_length", self.section_length, *SECTION_LENGTH_RANGE_M)
        _check_number(self.name, "height", self.height, 0.0, MAX_STEP_M)
        _check_number(self.name, "start_offset", self.start_offset, 0.0, self.section_length)
        if self.start_offset >= self.section_length:
            msg = (f"terrain {self.name!r}: start_offset must lie inside slot 0, below "
                   f"section_length ({self.section_length:g} m), got {self.start_offset!r}")
            raise ValueError(msg)
        _check_ramp(self.name, self.ramp_angle_deg, self.ramp_run, self.ramp_at, self.ramp_top,
                    0.0 if self.ramp_in else self.start_offset)
        _check_number(self.name, "ramp_offset", self.ramp_offset, 0.0, self.section_length)
        _check_number(self.name, "pile", self.pile, 0.0, MAX_PILE_M)
        _check_number(self.name, "bump_width", self.bump_width, 0.5, COURSE_WIDTH_M)
        for field in ("ramp_in", "ramp_surface", "bumps", "bump_strips"):
            _check_name(self.name, field, getattr(self, field))
        if self.bumps and self.bumps not in BUMP_PATTERNS:
            msg = (f"terrain {self.name!r}: bumps must name a bump pattern "
                   f"({', '.join(BUMP_PATTERNS)}) or be empty, got {self.bumps!r}")
            raise ValueError(msg)
        if self.bumps and self.height < BUMP_PATTERNS[self.bumps].strip_thickness:
            # height is the walking base (the strip top): the slab under the
            # strips, height - strip_thickness, must not lie below z = 0.
            msg = (f"terrain {self.name!r}: height is the mat's walking base (the strip top) "
                   f"and must be at least the {self.bumps!r} pattern's strip_thickness "
                   f"({BUMP_PATTERNS[self.bumps].strip_thickness:g} m), so the slab under the "
                   f"strips stays at or above z = 0; got {self.height!r}")
            raise ValueError(msg)
        if self.bump_strips not in BUMP_STRIPS:
            msg = (f"terrain {self.name!r}: bump_strips must be one of {BUMP_STRIPS}, "
                   f"got {self.bump_strips!r}")
            raise ValueError(msg)
        _check_int(self.name, "bump_patches", self.bump_patches, 1)
        _check_int(self.name, "bump_seed", self.bump_seed, 0)
        if not sections:
            if self.start_offset != 0:
                msg = (f"terrain {self.name!r}: start_offset needs sections (a plain floor "
                       f"has no slots), got {self.start_offset!r}")
                raise ValueError(msg)
            if self.ramp_in:
                msg = (f"terrain {self.name!r}: ramp_in {self.ramp_in!r} names no section "
                       f"(a plain floor has none)")
                raise ValueError(msg)
            if self.ramp_surface and _plain_preset(self.ramp_surface) is None:
                msg = (f"terrain {self.name!r}: ramp_surface {self.ramp_surface!r} is not a "
                       f"plain preset")
                raise ValueError(msg)
            return

        if self.relief != 0:
            msg = (f"terrain {self.name!r}: a course has no relief (its sections are flat), "
                   f"got {self.relief!r}")
            raise ValueError(msg)
        names = [section.name for section in sections]
        if len(set(names)) != len(names):
            msg = f"terrain {self.name!r}: sections must have distinct names, got {names}"
            raise ValueError(msg)
        for section in sections:
            if section.relief != 0:
                msg = (f"terrain {self.name!r}: section {section.name!r} must be flat "
                       f"(relief 0), got {section.relief!r}")
                raise ValueError(msg)
            if section.sections:
                msg = (f"terrain {self.name!r}: section {section.name!r} is a course itself "
                       f"(sections must be plain floors)")
                raise ValueError(msg)
        for field in _SURFACE_FIELDS:
            if getattr(self, field) != getattr(sections[0], field):
                msg = (f"terrain {self.name!r}: {field} must equal its first section's "
                       f"({getattr(sections[0], field)!r}), got {getattr(self, field)!r}; "
                       f"build courses with Terrain.as_course")
                raise ValueError(msg)
        bumpy = [section.name for section in sections if section.bumps]
        if len(bumpy) > 1:
            msg = (f"terrain {self.name!r}: at most one section may have bumps (one mat "
                   f"body), got {bumpy}")
            raise ValueError(msg)
        for section in sections:
            if section.bumps:
                reach = section.bump_patches * len(sections) * self.section_length
                if reach > COURSE_AHEAD_M:
                    msg = (f"terrain {self.name!r}: bump_patches {section.bump_patches} of "
                           f"section {section.name!r} reaches {reach:g} m, past the "
                           f"{COURSE_AHEAD_M:g} m course")
                    raise ValueError(msg)
        if self.ramp_in:
            if self.ramp_in not in names:
                msg = (f"terrain {self.name!r}: ramp_in must name a section ({', '.join(names)}), "
                       f"got {self.ramp_in!r}")
                raise ValueError(msg)
            if self.start_offset > 0 and self.ramp_angle_deg != 0 and names[0] == self.ramp_in:
                msg = (f"terrain {self.name!r}: ramp_in {self.ramp_in!r} is the section the "
                       f"robot stands on (start_offset {self.start_offset:g} m into slot 0): "
                       f"it would start on the ramp")
                raise ValueError(msg)
            at = names.index(self.ramp_in) * self.section_length + self.ramp_offset
            _check_tied_foot(self.name, self.ramp_in, at, self.ramp_run, self.ramp_top)
            # Every permutation is drawn with the shuffle on, so the ramp must
            # also fit from the last slot; otherwise course_layout would raise
            # inside a rollout for some section orders (surface_design.md 3.2).
            last = (len(names) - 1) * self.section_length + self.ramp_offset
            if last + 2 * self.ramp_run + self.ramp_top > COURSE_END_M:
                plateau = f" + {self.ramp_top:g} m top" if self.ramp_top else ""
                msg = (f"terrain {self.name!r}: ramp_in {self.ramp_in!r}: the ramp (foot at "
                       f"{last:g} m when the section is drawn into the last slot, "
                       f"2 x {self.ramp_run:g} m{plateau}) must stay within {COURSE_END_M:g} m "
                       f"of the start under every section order")
                raise ValueError(msg)
        if (self.ramp_surface and self.ramp_surface not in names
                and _plain_preset(self.ramp_surface) is None):
            msg = (f"terrain {self.name!r}: ramp_surface must name a section "
                   f"({', '.join(names)}) or a plain preset, got {self.ramp_surface!r}")
            raise ValueError(msg)

    @property
    def is_course(self) -> bool:
        return bool(self.sections)

    def with_sections(self, sections: tuple[Terrain, ...] | list) -> Terrain:
        """This course with other surfaces (the same name and course
        settings; the surface fields follow the new first section)."""
        if not self.is_course:
            msg = f"terrain {self.name!r} is not a course (it has no sections)"
            raise ValueError(msg)
        course_fields = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name not in ("name", "sections", *_SURFACE_FIELDS)
        }
        return Terrain.as_course(self.name, sections, **course_fields)

    @classmethod
    def as_course(
        cls, name: str, sections: tuple[Terrain, ...] | list, **course_fields: object,
    ) -> Terrain:
        """A course of ``sections`` whose own surface fields are slot 0's.

        ``course_fields``: ``section_length``, ``ramp_angle_deg``,
        ``ramp_run``, ``ramp_at``, ``ramp_in``, ... (and any other Terrain
        field but the four surface ones, which are copied from
        ``sections[0]``).
        """
        sections = tuple(
            Terrain(**section) if isinstance(section, dict) else section for section in sections
        )
        if not sections:
            msg = f"terrain {name!r}: sections must hold at least one surface, got none"
            raise ValueError(msg)
        if any(not isinstance(section, Terrain) for section in sections):
            msg = f"terrain {name!r}: sections must hold Terrain values or their dicts"
            raise ValueError(msg)
        surface = {field: getattr(sections[0], field) for field in _SURFACE_FIELDS}
        return cls(name, **surface, sections=sections, **course_fields)

    def to_dict(self) -> dict[str, object]:
        """The eight pre-course keys always; a course field only when it is
        not at its default (sections as nested dicts; a ramp with all three
        of its keys, a mat section with all four bump keys), so plain floors
        serialise exactly as before."""
        data: dict[str, object] = {field: getattr(self, field) for field in _OLD_FIELDS}
        has_ramp = self.ramp_angle_deg != 0
        has_bumps = bool(self.bumps)
        for field in fields(self)[len(_OLD_FIELDS):]:
            value = getattr(self, field.name)
            if (value != field.default or (has_ramp and field.name in _RAMP_FIELDS)
                    or (has_bumps and field.name in _BUMP_FIELDS)):
                data[field.name] = (
                    [section.to_dict() for section in value] if field.name == "sections" else value
                )
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Terrain:
        """Inverse of ``to_dict``: missing keys take their defaults, unknown
        keys raise ``TypeError`` (as a direct construction does)."""
        return cls(**data)


TERRAINS: dict[str, Terrain] = {
    # Stock ARIEL floor: what every ARIEL example walks on.
    "flat": Terrain("flat"),
    # Smooth and slippery (assumption: mu ~ 0.4 for plastic on linoleum).
    "linoleum": Terrain("linoleum", friction=0.4),
    # Grippy, resists twisting feet (assumption: mu ~ 0.9).
    "carpet": Terrain("carpet", friction=0.9, torsional=0.02, condim=4),
    # "Rugged terrain covered with carpet": 3 cm bumps, carpet friction.
    "rugged_carpet": Terrain(
        "rugged_carpet", friction=0.9, torsional=0.02, condim=4, relief=0.03,
    ),
}
# The generic race course of 17-29 Oct: three 1 m surfaces of unknown
# friction, carpet in the middle slot (the ramp band of 1-2 m was "probably
# in the carpet section"), the two others the existing placeholders. Kept
# as it is for the runs evolved on it (surface_design.md 5.1); the real
# course is ``lab`` below.
TERRAINS["course"] = Terrain.as_course(
    "course", (TERRAINS["linoleum"], TERRAINS["carpet"], TERRAINS["flat"]),
)
# The real surfaces (surface_design.md 2.1; literature nominals, assumptions
# until the tilt tests of LAB_CHECKLIST.md 7.3 row 4 replace them through
# the calibration file). Alone they are planes with the material's friction:
# ``bumpmat`` alone has no bumps (the geometry needs a course).
TERRAINS["cardboard"] = Terrain("cardboard", friction=0.35, torsional=0.005, condim=3)
TERRAINS["turf"] = Terrain("turf", friction=0.40, torsional=0.02, condim=4)
TERRAINS["bumpmat"] = Terrain("bumpmat", friction=0.70, torsional=0.01, condim=4)
# The real course (surface_design.md 2.2): cardboard (C flute, 4 mm:
# assumption, FILL-Q3), fake grass (loaded pile + backing 8 mm: assumption),
# the rubber mat (base 3 mm: user; the sparse tile pattern, strips across:
# user) in a placeholder order (FILL-Q7: shuffled per rollout anyway); the
# 10 deg incline (user) as 0.5 m up and 0.5 m down with no top (the user's
# assumption of the build), tied to the turf from its edge (FILL-Q6).
TERRAINS["lab"] = Terrain.as_course(
    "lab",
    (
        replace(TERRAINS["cardboard"], height=0.004),
        replace(TERRAINS["turf"], height=0.008),
        replace(TERRAINS["bumpmat"], height=0.003, bumps="sparse"),
    ),
    ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", ramp_offset=0.0,
)
# The real course as the user described it on 30 Oct (real_course.md,
# surface_design.md S14): the robot starts standing on the mat, the first
# section; cardboard and grass follow in an order still unknown (FILL-Q7:
# this order is a placeholder, the shuffle draws both); 1 m each; the grass
# over the 10 deg ramp. Surfaces and heights as on ``lab``. The start line
# lies 0.40 m into the mat, so the whole race body stands on it (bounding
# spheres y -0.337 to +0.537 m at spawn: 0.063 m from the mat's rear edge,
# 0.937 m into it). The mat is 1.6 m wide, one bump pitch beyond the lane on
# either side of a shift, so the patch covers the lane under every draw.
# Where the 3 m finish lies is unknown (FILL-Q8): the race clock stays "core
# 3 m along the heading", conservative here (design S14).
TERRAINS["race"] = Terrain.as_course(
    "race",
    (
        replace(TERRAINS["bumpmat"], height=0.003, bumps="sparse", bump_width=1.6),
        replace(TERRAINS["cardboard"], height=0.004),
        replace(TERRAINS["turf"], height=0.008),
    ),
    ramp_angle_deg=10.0, ramp_run=0.5, ramp_in="turf", ramp_offset=0.0, start_offset=0.40,
)
# The floors of the default replay / report tables (surface_design.md 5.1):
# the five presets of before the real surfaces, in the (sorted) order the
# tables had, then the real course. The three plain surfaces are "quick
# look" floors (``bumpmat`` alone has no bumps) opted in by name.
DEFAULT_TABLE_TERRAINS = ("carpet", "course", "flat", "linoleum", "rugged_carpet", "lab")


def max_rollout_seconds(terrain: Terrain) -> float:
    """Longest rollout that cannot reach the edge of the terrain."""
    if terrain.is_course:
        behind, ahead = course_edges(terrain)
        return (min(behind, ahead) - TERRAIN_EDGE_MARGIN) / COURSE_MAX_SPEED
    if terrain.relief <= 0:
        return math.inf
    return (RUGGED_SIZE_M / 2 - TERRAIN_EDGE_MARGIN) / MAX_PLAUSIBLE_SPEED


def course_edges(terrain: Terrain) -> tuple[float, float]:
    """Metres of course behind and ahead of the start line: the boxes span y
    in [-(COURSE_BEHIND_M + s), COURSE_AHEAD_M - s]."""
    return COURSE_BEHIND_M + terrain.start_offset, COURSE_AHEAD_M - terrain.start_offset


def _heightmap(terrain: Terrain) -> np.ndarray:
    cell = RUGGED_SIZE_M / HEIGHTMAP_CELLS
    noise = PerlinNoise(seed=terrain.seed)
    return noise.as_grid(
        HEIGHTMAP_CELLS,
        HEIGHTMAP_CELLS,
        scale=terrain.feature_size / cell,
        normalize="linear",
    )


def build_world(terrain: Terrain) -> BaseWorld:
    """Create an empty ARIEL world for ``terrain`` (no robot spawned yet)."""
    if terrain.relief > 0:
        # MuJoCo normalises heightfield data to [0, 1] and scales it by
        # floor_size[2] / 2, so that value is the peak-to-peak relief.
        world: BaseWorld = CompoundWorld(
            name=f"hexapod-{terrain.name}",
            floor_size=(RUGGED_SIZE_M, RUGGED_SIZE_M, 2 * terrain.relief),
            floor_heightmap=_heightmap(terrain),
            checker_floor=False,
            load_precompiled=False,
        )
    else:
        world = SimpleFlatWorld(
            name=f"hexapod-{terrain.name}",
            floor_size=(FLOOR_SIZE_M, FLOOR_SIZE_M, 1),
            load_precompiled=False,
        )

    floor = world.spec.geom(FLOOR_GEOM)
    floor.friction = [terrain.friction, terrain.torsional, terrain.rolling]
    floor.condim = terrain.condim
    floor.priority = 1
    if terrain.is_course:
        _add_course(world.spec, floor, terrain)
    return world


# Shades of the course boxes in videos and the viewer (per surface index;
# the ramp has its own), cosmetic only.
_SURFACE_RGBA = (
    (0.75, 0.75, 0.70, 1.0), (0.45, 0.30, 0.25, 1.0), (0.35, 0.45, 0.55, 1.0),
    (0.60, 0.60, 0.40, 1.0), (0.50, 0.40, 0.55, 1.0), (0.40, 0.55, 0.40, 1.0),
)
_RAMP_RGBA = (0.80, 0.55, 0.20, 1.0)


def surface_rgba(index: int) -> tuple[float, float, float, float]:
    """The colour of a course slab carrying surface ``index`` (cosmetic)."""
    return _SURFACE_RGBA[index % len(_SURFACE_RGBA)]


def _set_surface(geom: mujoco.MjsGeom, surface: Surface) -> None:
    """Give a floor geom a surface's contact properties (priority 1, so they
    win every robot/floor contact, as on the single floors)."""
    geom.friction = [surface.friction, surface.torsional, surface.rolling]
    geom.condim = surface.condim
    geom.priority = 1


def _add_course(spec: mujoco.MjSpec, floor: mujoco.MjsGeom, terrain: Terrain) -> None:
    """Course branch of ``build_world`` (course_design.md 2.2).

    ARIEL's plane becomes the *back pad*: one box covering y in
    [-COURSE_BEHIND_M, 0] with slot 0's surface, so the whole robot starts on
    one surface. Ahead of the start line, ``ceil(COURSE_AHEAD_M / L)`` static
    bodies ``floor_k`` hold one box each over slot k (y in [k L, (k + 1) L))
    carrying surface ``k mod n``. A ``start_offset`` s moves all of them s
    back along y (S14): the pad ends at y = -s, slot k starts at k L - s.
    Two static bodies ``ramp_up`` / ``ramp_down`` hold the ramp boxes: at their nominal pose when the terrain
    has a ramp, parked at ``RAMP_PARK_Z`` otherwise; a third, ``ramp_top``,
    holds the plateau box only when the nominal ``ramp_top > 0``
    (surface_design.md 3.4: the generic course keeps its 53 floor geoms and
    their numbering). Every floor geom has its surface's friction triple and
    condim and priority 1. One geom per static body is deliberate: a
    scenario later moves, rotates and resizes these geoms in place
    (``HexapodSim``), which MuJoCo only honours for that configuration
    (world-body geoms are baked).

    The bumpy mat (surface_design.md 4.1-4.4): when a section has ``bumps``,
    one more static body ``BUMP_BODY`` holds every strip box and one convex
    mesh hull per bump of ``bump_patch_geometry`` (patch p at relative y =
    p n L, so the body covers the first ``bump_patches`` occurrences of the
    mat's slot), its origin at ``(0, slot start, slab top)``. Three mesh
    assets (one per bump size) serve every bump; MuJoCo collides a mesh as
    its convex hull, which is the stepped pyramid itself. Every mat geom has
    the mat's friction triple and condim and priority 1, like a floor geom.
    A whole body moves at runtime (``body_pos`` / ``body_quat``, verified),
    which is how ``HexapodSim`` shifts the mat per scenario.
    """
    layout = course_layout(terrain)
    half_width, half_slab = COURSE_WIDTH_M / 2, COURSE_SLAB_M / 2
    box = mujoco.mjtGeom.mjGEOM_BOX

    pad = layout.slot_surface(0)
    floor.type = box
    floor.size = [half_width, COURSE_BEHIND_M / 2, half_slab]
    floor.pos = [0.0, -COURSE_BEHIND_M / 2 - layout.start_offset, pad.slab_height - half_slab]
    _set_surface(floor, pad)

    length = layout.section_length
    for k in range(math.ceil(COURSE_AHEAD_M / length)):
        surface = layout.slot_surface(k)
        body = spec.worldbody.add_body(name=f"floor_{k}")
        geom = body.add_geom(
            name=f"floor_{k}", type=box,
            size=[half_width, length / 2, half_slab],
            pos=[0.0, (k + 0.5) * length - layout.start_offset, surface.slab_height - half_slab],
            rgba=surface_rgba(layout.order[k % layout.sections]),
        )
        _set_surface(geom, surface)

    # The ramp rests on the surface of the slot that holds its (effective)
    # foot unless the terrain names another surface for it.
    at = terrain.ramp_at if layout.ramp is None else layout.ramp[2]
    ramp_surface = layout.ramp_surface or layout.slot_surface(int(layout.slot(at)))
    if layout.ramp is None:
        boxes = ramp_boxes(0.0, terrain.ramp_run, at, layout.base_height)
    else:
        boxes = ramp_boxes(*layout.ramp, layout.base_height, layout.ramp_top)
    if terrain.ramp_top > 0:
        if layout.ramp is None:
            boxes = (*boxes, _parked_box())
        else:
            boxes = (*boxes, ramp_top_box(*layout.ramp, layout.base_height, layout.ramp_top))
    for name, ramp in zip((*RAMP_GEOMS, RAMP_TOP_GEOM), boxes):
        body = spec.worldbody.add_body(name=name)
        geom = body.add_geom(
            name=name, type=box, size=ramp.size, pos=ramp.pos, quat=ramp.quat, rgba=_RAMP_RGBA,
        )
        _set_surface(geom, ramp_surface)

    for index, section in enumerate(terrain.sections):
        if section.bumps:
            _add_bump_body(spec, terrain, layout, index)


def _add_bump_body(
    spec: mujoco.MjSpec, terrain: Terrain, layout: CourseLayout, index: int,
) -> None:
    """The mat's static body (see ``_add_course``) for section ``index`` of
    ``terrain`` at its nominal place in ``layout``."""
    section = terrain.sections[index]
    surface = layout.surfaces[index]
    n, length = len(terrain.sections), layout.section_length
    patch = bump_patch_geometry(
        BUMP_PATTERNS[section.bumps], section.bump_strips, section.bump_seed,
        section.bump_patches, length, section.bump_width, n * length,
    )
    for j, vertices in enumerate(patch.assets):
        mesh = spec.add_mesh(name=f"{BUMP_MESH_ASSET}{j}")
        mesh.uservert = vertices.flatten().tolist()
    body = spec.worldbody.add_body(name=BUMP_BODY)
    body.pos = [layout.bump_x[0], layout.bump_windows[0][0], surface.slab_height]
    for i, (pos, size) in enumerate(zip(patch.strip_pos, patch.strip_size)):
        geom = body.add_geom(
            name=f"{BUMP_STRIP_GEOM}{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=size.tolist(), pos=pos.tolist(), rgba=BUMP_RGBA,
        )
        _set_surface(geom, surface)
    for i, (pos, quat, asset) in enumerate(zip(patch.bump_pos, patch.bump_quat, patch.bump_asset)):
        geom = body.add_geom(
            name=f"{BUMP_HULL_GEOM}{i}", type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{BUMP_MESH_ASSET}{int(asset)}", pos=pos.tolist(), quat=quat.tolist(),
            rgba=BUMP_RGBA,
        )
        _set_surface(geom, surface)


def spawn_height(
    world: BaseWorld, radius: float = 1.0, *, terrain: Terrain | None = None,
) -> float:
    """Highest floor point within ``radius`` of the origin.

    ARIEL's spawn correction assumes the floor is at z = 0, so on a
    heightfield the robot has to be spawned above the local bumps, and on a
    course (``terrain`` given and ``terrain.is_course``) above the highest
    point of the nominal profile over |y| <= ``radius``
    (``course_spawn_height``: sections, bump windows, ramp and plateau).
    """
    if terrain is not None and terrain.is_course:
        return course_spawn_height(terrain, radius)
    model = world.spec.compile()
    if model.nhfield == 0:
        return 0.0
    nrow, ncol = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
    heights = model.hfield_data.reshape(nrow, ncol) * model.hfield_size[0][2]
    half = RUGGED_SIZE_M / 2
    rows = np.linspace(-half, half, nrow)
    cols = np.linspace(-half, half, ncol)
    patch = heights[np.ix_(np.abs(rows) <= radius, np.abs(cols) <= radius)]
    return float(patch.max())


def floor_geom_id(model: mujoco.MjModel) -> int:
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    if floor < 0:
        msg = f"World has no geom named {FLOOR_GEOM!r}"
        raise ValueError(msg)
    return floor


_SECTION_GEOM = re.compile(r"^floor_(\d+)$")
RAMP_GEOMS = ("ramp_up", "ramp_down")


def floor_slot(name: str) -> int | None:
    """The slot a floor box's geom name denotes: 0 for ``floor`` (the back
    pad carries slot 0's surface), k for ``floor_k``, ``None`` for any other
    geom (the ramp boxes, the mat, the robot)."""
    if name == FLOOR_GEOM:
        return 0
    match = _SECTION_GEOM.match(name)
    return int(match.group(1)) if match else None


def floor_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    """Every floor geom: ``floor`` first, then the course's ``floor_k`` in
    slot order, the two ramp boxes and, when the course has a plateau, the
    ``ramp_top`` box. Length 1 on a single-surface world. The mat's geoms
    are not floor geoms (``bump_geom_ids``)."""
    floor = floor_geom_id(model)
    sections: list[tuple[int, int]] = []
    ramps: dict[str, int] = {}
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        match = _SECTION_GEOM.match(name)
        if match:
            sections.append((int(match.group(1)), geom))
        elif name in RAMP_GEOMS or name == RAMP_TOP_GEOM:
            ramps[name] = geom
    ordered = [floor, *(geom for _, geom in sorted(sections))]
    ordered += [ramps[name] for name in (*RAMP_GEOMS, RAMP_TOP_GEOM) if name in ramps]
    return np.array(ordered, dtype=int)


def bump_contact_params(
    softness_mm: object,
) -> tuple[tuple[float, float], tuple[float, float, float, float, float]]:
    """The ``(solref, solimp)`` of every bump hull for a scenario's
    ``bump_softness``: mm of apex penetration under the S12 probe (a 12 N
    brick corner) BEYOND the rigid build's own ``BUMP_RIGID_PENETRATION_MM``
    (surface_design.md 4.4). ``None`` or 0 = MuJoCo's defaults (the rigid
    build, bit for bit); above 0, ``solref = (timeconst, 1)`` with the
    timeconst interpolated linearly in ``BUMP_SOFTNESS_TABLE`` at
    ``softness_mm + BUMP_RIGID_PENETRATION_MM`` and the default solimp.

    Raises
    ------
    ValueError
        If ``softness_mm`` is not a finite number in [0, MAX_BUMP_SOFTNESS_MM].
    """
    if softness_mm is None:
        return BUMP_RIGID_SOLREF, BUMP_RIGID_SOLIMP
    if (isinstance(softness_mm, bool) or not isinstance(softness_mm, numbers.Real)
            or not math.isfinite(softness_mm)
            or not 0 <= softness_mm <= MAX_BUMP_SOFTNESS_MM):
        msg = (f"scenario bump_softness must be a number between 0 and {MAX_BUMP_SOFTNESS_MM:g} "
               f"mm of apex penetration beyond the rigid build's own, got {softness_mm!r}")
        raise ValueError(msg)
    softness = float(softness_mm)
    if softness == 0.0:
        return BUMP_RIGID_SOLREF, BUMP_RIGID_SOLIMP
    penetrations, timeconsts = zip(*BUMP_SOFTNESS_TABLE)
    timeconst = float(np.interp(softness + BUMP_RIGID_PENETRATION_MM, penetrations, timeconsts))
    return (timeconst, BUMP_RIGID_SOLREF[1]), BUMP_RIGID_SOLIMP


def bump_body_id(model: mujoco.MjModel) -> int:
    """The id of the mat's static body ``BUMP_BODY``, or -1 without one."""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BUMP_BODY)


def bump_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    """Every geom of the mat's body (the strips, then the bump hulls, in the
    order of ``bump_patch_geometry``); empty on a world without a mat."""
    body = bump_body_id(model)
    if body < 0:
        return np.zeros(0, dtype=int)
    return np.flatnonzero(model.geom_bodyid == body).astype(int)


# --- pure course geometry ---------------------------------------------------- #


class _SurfaceFields(NamedTuple):
    friction: float
    torsional: float
    rolling: float
    condim: int
    height: float
    slab_height: float = 0.0
    bump_height: float = 0.0


class Surface(_SurfaceFields):
    """The effective contact properties of one course surface in one rollout,
    with its vertical levels (surface_design.md 4.2): ``height`` is the
    walking base (the strip top on the mat), ``slab_height`` the top of the
    floor box (``height`` minus the strips on the mat, ``height`` elsewhere:
    the default) and ``bump_height`` the tallest bump apex above the base
    (0 without bumps). The five contact fields are positional, as before.
    """

    __slots__ = ()

    def __new__(  # noqa: PLR0913
        cls, friction: float, torsional: float, rolling: float, condim: int, height: float,
        slab_height: float | None = None, bump_height: float = 0.0,
    ) -> Surface:
        if slab_height is None:
            slab_height = height
        return super().__new__(
            cls, friction, torsional, rolling, condim, height, slab_height, bump_height,
        )


class RampBox(NamedTuple):
    """Pose of one ramp box: MuJoCo ``geom_pos``, ``geom_quat`` (w, x, y, z)
    and ``geom_size`` (half-extents)."""

    pos: np.ndarray
    quat: np.ndarray
    size: np.ndarray


@dataclass(frozen=True)
class CourseLayout:
    """What one rollout's course looks like (internal, never persisted).

    ``order[k]`` is the surface index in slot k (``surfaces[order[k]]``),
    ``surfaces`` the effective properties per surface *index* (sliding
    friction with every scale folded in), ``ramp`` the effective
    ``(angle_deg, run, at)`` or ``None`` when parked (``at`` is the effective
    foot: the tied one when the terrain has ``ramp_in``), ``base_height``
    the height of the surface the ramp rests on. The trailing fields have
    defaults, so the positional construction of the five keeps working:
    ``ramp_top`` the plateau length (0 when parked or absent),
    ``ramp_surface`` the surface the ramp boxes carry when the terrain names
    one (``None`` = the slot under the foot), ``bump_windows`` the y
    intervals ``[start, end)`` of the built bump patches, ``bump_x`` the
    patch's centre and half-width in x, ``bump_base`` the mat's walking base
    and ``bump_height`` the apex height above it (the envelope inside a
    window is ``bump_base + bump_height``), ``bump_shift`` the applied
    ``(u, v, flip)`` of the scenario (surface_design.md 4.3, 4.6),
    ``start_offset`` the terrain's (slot k starts at ``k L - start_offset``;
    ``ramp`` and ``bump_windows`` are already in world y).
    """

    order: tuple[int, ...]
    surfaces: tuple[Surface, ...]
    section_length: float
    ramp: tuple[float, float, float] | None
    base_height: float
    ramp_top: float = 0.0
    ramp_surface: Surface | None = None
    bump_windows: tuple[tuple[float, float], ...] = ()
    bump_x: tuple[float, float] = (0.0, 0.0)
    bump_base: float = 0.0
    bump_height: float = 0.0
    bump_shift: tuple[float, float, int] = (0.0, 0.0, 0)
    start_offset: float = 0.0

    @property
    def sections(self) -> int:
        return len(self.order)

    @property
    def slot_heights(self) -> tuple[float, ...]:
        """Surface height (the walking base) per slot."""
        return tuple(self.surfaces[index].height for index in self.order)

    @property
    def slot_slab_heights(self) -> tuple[float, ...]:
        """Top of the floor box per slot: ``height`` on a flat surface, the
        groove floor (``height - strip_thickness``) on the mat, where the
        strips and bumps stand only inside the built patch windows
        (surface_design.md 4.2, 4.3)."""
        return tuple(self.surfaces[index].slab_height for index in self.order)

    def slot(self, y: np.ndarray) -> np.ndarray:
        """Slot index under forward coordinate(s) ``y``: 0 behind slot 0's
        start, ``floor((y + s) / L) mod n`` from it on (periodic; s = the
        start offset). With s > 0 a nanometre of tolerance keeps a border
        computed as ``k L - s`` in slot k, where the rounding of the sum
        could otherwise drop it into slot k - 1."""
        y = np.asarray(y, dtype=float)
        s = self.start_offset
        ahead = np.floor(np.maximum(y + s, 0.0) / self.section_length + (1e-9 if s else 0.0))
        return ahead.astype(int) % self.sections

    def slot_surface(self, slot: int) -> Surface:
        return self.surfaces[self.order[slot % self.sections]]

    def slot_of(self, index: int) -> int:
        """The first slot (0..n-1) carrying surface ``index``."""
        return self.order.index(index)


def _section_heights(terrain: Terrain, heights: object) -> tuple[float | None, ...]:
    """A scenario's ``section_heights`` per surface index (``None`` entries,
    or ``None`` for the field: nominal), or ``ValueError`` before a float is
    written. The cap is the drawn surfaces' ``MAX_SECTION_HEIGHT_M``; a mat's
    walking base must keep its slab at or above z = 0, as ``Terrain`` demands
    of a nominal one."""
    n = len(terrain.sections)
    if heights is None:
        return (None,) * n
    values = tuple(heights)
    if len(values) != n:
        msg = f"section_heights needs one value per section ({n}), got {len(values)}"
        raise ValueError(msg)
    for section, value in zip(terrain.sections, values, strict=True):
        if value is None:
            continue
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or not 0 <= value <= MAX_SECTION_HEIGHT_M):
            msg = (f"section_heights of {section.name!r} must be a number between 0 and "
                   f"{MAX_SECTION_HEIGHT_M:g} m, got {value!r}")
            raise ValueError(msg)
        if section.bumps and value < BUMP_PATTERNS[section.bumps].strip_thickness:
            msg = (f"section_heights of {section.name!r} must be at least its strip_thickness "
                   f"({BUMP_PATTERNS[section.bumps].strip_thickness:g} m), got {value!r}")
            raise ValueError(msg)
    return values


def _check_bump_shift(shift: object) -> tuple[float, float, int]:
    """A scenario's ``bump_shift`` as ``(u, v, flip)``: ``u``, ``v`` in
    [0, 1), ``flip`` 0 or 1 (surface_design.md 4.6); ``()`` = none."""
    values = tuple(shift or ())
    if not values:
        return (0.0, 0.0, 0)
    if len(values) != 3:
        msg = f"bump_shift must be (u, v, flip), got {values!r}"
        raise ValueError(msg)
    u, v, flip = values
    for name, value in (("u", u), ("v", v)):
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not 0 <= value < 1):
            msg = f"bump_shift {name} must be a number in [0, 1), got {value!r}"
            raise ValueError(msg)
    if isinstance(flip, bool) or not isinstance(flip, numbers.Real) or flip not in (0, 1):
        msg = f"bump_shift flip must be 0 or 1, got {flip!r}"
        raise ValueError(msg)
    return (float(u), float(v), int(flip))


def course_layout(
    terrain: Terrain,
    scenario: object | None = None,
    *,
    friction_override: float | None = None,
    foot_scale: float = 1.0,
) -> CourseLayout:
    """Resolve a course terrain and a rollout scenario into a ``CourseLayout``.

    ``scenario`` is a ``Scenario``-like object with ``friction_scale``, the
    six course fields of course_design.md 3.2 (``course_order``,
    ``course_friction``, ``course_torsional``, ``ramp_angle_deg``,
    ``ramp_run``, ``ramp_at``), the surface fields of surface_design.md
    (``ramp_offset``, ``ramp_top``, ``bump_shift``) and ``section_heights``
    (the walking base per surface index, ``None`` entries nominal: S14);
    missing attributes and ``None`` / ``()`` mean nominal. Sliding friction of surface i =
    ``(course_friction[i]`` if given, else ``nominal_i * friction_scale) *
    foot_scale`` where ``nominal_i`` is the section's friction or
    ``friction_override`` (a uniform replay value); torsional from
    ``course_torsional`` or the section; rolling, condim and height from
    the section; the ramp from the scenario fields that are set, the
    terrain's otherwise (angle 0 = parked, ``ramp = None``). A ramp tied to a
    section (``terrain.ramp_in``) has its foot at that section's slot plus
    ``ramp_offset`` and that section's height as base; ``ramp_at`` is then
    ignored (still range-checked). The bump windows follow the mat
    section's slot, its ``bump_patches`` and the scenario's ``bump_shift``.
    With a start offset, an order that puts the ramp's section in slot 0
    under the robot raises ``ValueError`` while the ramp is on (the rule
    ``Terrain`` applies to the nominal order and ``evolve`` to a drawn block,
    here for every other scenario: a stored or hand-made one).
    """
    if not terrain.is_course:
        msg = f"terrain {terrain.name!r} is not a course (it has no sections)"
        raise ValueError(msg)
    n = len(terrain.sections)
    order = tuple(int(k) for k in (getattr(scenario, "course_order", ()) or range(n)))
    if sorted(order) != list(range(n)):
        msg = f"course_order must be a permutation of 0..{n - 1}, got {order}"
        raise ValueError(msg)
    bands: dict[str, tuple[float, ...]] = {}
    for name in ("course_friction", "course_torsional"):
        band = tuple(float(v) for v in (getattr(scenario, name, ()) or ()))
        if band and len(band) != n:
            msg = f"{name} needs one value per section ({n}), got {len(band)}"
            raise ValueError(msg)
        bands[name] = band
    scale = float(getattr(scenario, "friction_scale", 1.0))
    heights = _section_heights(terrain, getattr(scenario, "section_heights", None))
    surfaces = []
    for i, section in enumerate(terrain.sections):
        nominal = section.friction if friction_override is None else float(friction_override)
        sliding = (bands["course_friction"][i] if bands["course_friction"] else nominal * scale)
        torsional = bands["course_torsional"][i] if bands["course_torsional"] else section.torsional
        height = section.height if heights[i] is None else heights[i]
        slab_height, bump_height = float(height), 0.0
        if section.bumps:
            pattern = BUMP_PATTERNS[section.bumps]
            slab_height = float(height - pattern.strip_thickness)
            bump_height = float(pattern.apex_height)
        surfaces.append(Surface(
            float(sliding * foot_scale), float(torsional), float(section.rolling),
            int(section.condim), float(height), slab_height, bump_height,
        ))
    length = float(terrain.section_length)
    names = [section.name for section in terrain.sections]
    start_offset = float(terrain.start_offset)

    ramp_values = []
    for name in (*_RAMP_FIELDS, *_TIED_RAMP_FIELDS):
        value = getattr(scenario, name, None)
        ramp_values.append(getattr(terrain, name) if value is None else value)
    angle_deg, run, at, top = _check_ramp(
        terrain.name, *ramp_values[:3], ramp_values[4], 0.0 if terrain.ramp_in else start_offset,
    )
    offset = _check_number(terrain.name, "ramp_offset", ramp_values[3], 0.0, length)
    layout = CourseLayout(order, tuple(surfaces), length, None, 0.0, start_offset=start_offset)
    if terrain.ramp_in:
        index = names.index(terrain.ramp_in)
        if start_offset > 0 and angle_deg != 0 and layout.slot_of(index) == 0:
            msg = (f"terrain {terrain.name!r}: section order {order} puts {terrain.ramp_in!r}, "
                   f"the ramp's section, in slot 0 under the robot (start_offset "
                   f"{start_offset:g} m into slot 0): it would start on the ramp")
            raise ValueError(msg)
        at = _check_tied_foot(
            terrain.name, terrain.ramp_in, layout.slot_of(index) * length + offset, run, top,
        ) - start_offset
        base_height = surfaces[index].height
    else:
        base_height = layout.slot_surface(int(layout.slot(at))).height
    ramp = None if angle_deg == 0 else (angle_deg, run, at)
    ramp_top = 0.0 if ramp is None else top

    ramp_surface: Surface | None = None
    if terrain.ramp_surface:
        if terrain.ramp_surface in names:
            ramp_surface = surfaces[names.index(terrain.ramp_surface)]
        else:
            preset = _plain_preset(terrain.ramp_surface)
            if preset is None:  # validated at construction; TERRAINS edited since
                msg = f"terrain {terrain.name!r}: ramp_surface {terrain.ramp_surface!r} is unknown"
                raise ValueError(msg)
            nominal = preset.friction if friction_override is None else float(friction_override)
            ramp_surface = Surface(
                float(nominal * scale * foot_scale), float(preset.torsional),
                float(preset.rolling), int(preset.condim), float(base_height),
            )

    shift = _check_bump_shift(getattr(scenario, "bump_shift", ()))
    windows: tuple[tuple[float, float], ...] = ()
    bump_x, bump_base, bump_height = (0.0, 0.0), 0.0, 0.0
    for index, section in enumerate(terrain.sections):
        if not section.bumps:
            continue
        pattern = BUMP_PATTERNS[section.bumps]
        u, v, _ = shift
        if section.bump_strips == "along":
            x_shift, y_shift = v * pattern.strip_pitch, u * pattern.pitch
        else:
            x_shift, y_shift = v * pattern.pitch, u * pattern.strip_pitch
        start = layout.slot_of(index) * length - start_offset + y_shift
        windows = tuple(
            (start + p * n * length, start + p * n * length + length)
            for p in range(section.bump_patches)
        )
        bump_x = (float(x_shift), section.bump_width / 2)
        bump_base, bump_height = surfaces[index].height, surfaces[index].bump_height
    return CourseLayout(
        order, tuple(surfaces), length, ramp, base_height, ramp_top, ramp_surface,
        windows, bump_x, bump_base, bump_height, shift, start_offset,
    )


def _parked_box() -> RampBox:
    return RampBox(
        np.array([0.0, 0.0, RAMP_PARK_Z]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([COURSE_WIDTH_M / 2, RAMP_PARKED_HALF_LENGTH_M, RAMP_SLAB_M / 2]),
    )


def _check_ramp_geometry(angle_deg: float, run: float, top: float) -> None:
    if angle_deg < 0 or angle_deg > MAX_RAMP_ANGLE_DEG or run <= 0:
        msg = (f"ramp angle must be between 0 and {MAX_RAMP_ANGLE_DEG:g} deg with a positive "
               f"run, got {angle_deg!r} / {run!r}")
        raise ValueError(msg)
    if top < 0:
        msg = f"ramp_top must be >= 0, got {top!r}"
        raise ValueError(msg)


def ramp_boxes(
    angle_deg: float, run: float, at: float, base: float, top: float = 0.0,
) -> tuple[RampBox, RampBox]:
    """Poses of the ``ramp_up`` and ``ramp_down`` boxes (course_design.md 2.3).

    Each box is a slab of ``RAMP_SLAB_M`` whose top face is one side of the
    ramp: the up box's top face runs from the foot ``(at, base)`` to the
    crest ``(at + run, base + run tan a)``, the down box's back from
    ``(at + run + top, crest)`` to ``(at + 2 run + top, base)`` (``top`` =
    the plateau length, 0 = the boxes meet on the ridge); the end faces are
    perpendicular to the slopes. With ``angle_deg == 0`` both are parked at
    ``RAMP_PARK_Z``.
    """
    _check_ramp_geometry(angle_deg, run, top)
    half_width, half_thickness = COURSE_WIDTH_M / 2, RAMP_SLAB_M / 2
    if angle_deg == 0:
        return _parked_box(), _parked_box()
    a = math.radians(angle_deg)
    sin_a, cos_a = math.sin(a), math.cos(a)
    size = np.array([half_width, run / (2 * cos_a), half_thickness])
    mid_height = base + (run / 2) * math.tan(a)
    boxes = []
    for sign, centre_y in ((1.0, at + run / 2), (-1.0, at + 3 * run / 2 + top)):
        centre = np.array([0.0, centre_y, mid_height])
        normal = np.array([0.0, -sign * sin_a, cos_a])  # outward normal of the top face
        quat = np.array([math.cos(a / 2), sign * math.sin(a / 2), 0.0, 0.0])  # about +x
        boxes.append(RampBox(centre - normal * half_thickness, quat, size.copy()))
    return boxes[0], boxes[1]


def ramp_top_box(angle_deg: float, run: float, at: float, base: float, top: float) -> RampBox:
    """Pose of the ``ramp_top`` box (surface_design.md 3.4): a flat slab whose
    top face is the plateau at the crest height from ``y = at + run`` to
    ``at + run + top``; parked at ``RAMP_PARK_Z`` when ``top == 0`` or the
    ramp is off (``angle_deg == 0``)."""
    _check_ramp_geometry(angle_deg, run, top)
    if angle_deg == 0 or top == 0:
        return _parked_box()
    crest = base + run * math.tan(math.radians(angle_deg))
    return RampBox(
        np.array([0.0, at + run + top / 2, crest - RAMP_SLAB_M / 2]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([COURSE_WIDTH_M / 2, top / 2, RAMP_SLAB_M / 2]),
    )


def course_floor_height(layout: CourseLayout, xy: np.ndarray) -> np.ndarray:
    """Exact floor height under (N, 2) world xy points on a course.

    The upper envelope of what is built (course_design.md 2.4,
    surface_design.md 4.3, 4.5): ``max(slab top of slot(y), the plane
    through the bump apexes where (x, y) lies in a built patch window, ramp
    height)``. The slab top is the section height on a flat surface and the
    groove floor (``slab_height``) on the mat: outside the windows (the back
    pad, |x| past the patch, every occurrence past the last patch) the mat
    slot is the bare slab the robot really walks on, not a phantom strip or
    apex plane. The ramp rises over ``run``, holds the crest over
    ``ramp_top`` and descends over ``run``. Independent of x outside the
    bump windows.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    heights = np.array(layout.slot_slab_heights, dtype=float)
    z = heights[layout.slot(y)]
    if layout.bump_windows:
        inside = np.abs(x - layout.bump_x[0]) <= layout.bump_x[1]
        in_window = np.zeros(y.shape, dtype=bool)
        for start, end in layout.bump_windows:
            in_window |= (y >= start) & (y < end)
        z = np.where(inside & in_window, np.maximum(z, layout.bump_base + layout.bump_height), z)
    if layout.ramp is None:
        return z
    angle_deg, run, at = layout.ramp
    top = layout.ramp_top
    tan_a = math.tan(math.radians(angle_deg))
    u = y - at
    ramp = np.full(y.shape, -math.inf)
    rising = (u >= 0) & (u <= run)
    flat = (u > run) & (u <= run + top)
    falling = (u > run + top) & (u <= 2 * run + top)
    ramp[rising] = layout.base_height + u[rising] * tan_a
    ramp[flat] = layout.base_height + run * tan_a
    ramp[falling] = layout.base_height + (2 * run + top - u[falling]) * tan_a
    return np.maximum(z, ramp)


def layout_spawn_height(layout: CourseLayout, radius: float = 1.0) -> float:
    """Highest point of a layout's floor profile within ``radius`` of the
    start line (|y| <= radius, on the lane's centre line). With a start
    offset the radius is at most ``COURSE_START_SPAWN_RADIUS_M``: the robot
    stands inside slot 0 and the spawn clears what is under it, not the
    ramp that may begin just ahead (S14)."""
    # The profile is piecewise linear: its maximum lies at an end of the
    # patch or at a breakpoint (a slot border, the ramp foot / crest / end
    # of the plateau / end, the start of a bump window).
    s = layout.start_offset
    if s > 0:
        radius = min(radius, COURSE_START_SPAWN_RADIUS_M)
    ys = [-radius, radius]
    slots_touched = int(math.floor((radius + s) / layout.section_length)) + 1
    ys += [
        y for y in (k * layout.section_length - s for k in range(slots_touched))
        if -radius <= y <= radius
    ]
    if layout.ramp is not None:
        _, run, at = layout.ramp
        top = layout.ramp_top
        ys += [
            y for y in (at, at + run, at + run + top, at + 2 * run + top)
            if -radius <= y <= radius
        ]
    ys += [start for start, _ in layout.bump_windows if -radius <= start <= radius]
    xy = np.column_stack([np.zeros(len(ys)), ys])
    return float(course_floor_height(layout, xy).max())


def course_spawn_height(terrain: Terrain, radius: float = 1.0) -> float:
    """Highest point of the nominal course profile within ``radius`` of the
    start line (|y| <= radius), the course counterpart of ``spawn_height``."""
    return layout_spawn_height(course_layout(terrain), radius)


# --- the bumpy mat's patch geometry (surface_design.md 4.2) ------------------ #


def reuleaux_radius(theta: np.ndarray, width: float, d: float) -> np.ndarray:
    """Distance from the centre to the level-``d`` contour of a Reuleaux
    pyramid of base width ``width`` along directions ``theta`` (in the bump's
    own frame): the intersection of three discs of radius ``R + d (w - R)``
    around the triangle's vertices (``R = w / sqrt 3``; ``d`` = 1 at the base,
    0 at the apex)."""
    theta = np.asarray(theta, dtype=float)
    circumradius = width / math.sqrt(3.0)
    rho = circumradius + d * (width - circumradius)
    r = np.full(theta.shape, np.inf)
    for k in range(3):
        a = k * 2.0 * math.pi / 3.0
        vx, vy = circumradius * math.cos(a), circumradius * math.sin(a)
        udv = np.cos(theta) * vx + np.sin(theta) * vy
        disc = udv ** 2 - circumradius ** 2 + rho ** 2
        r = np.minimum(r, udv + np.sqrt(np.maximum(disc, 0.0)))
    return r


def bump_vertices(
    height: float, width: float, terrace: float = 0.001, points: int = 24,
) -> np.ndarray:
    """Vertices (V, 3) whose convex hull is one stepped Reuleaux pyramid,
    z from 0 at the base to the exact apex ``(0, 0, height)``.

    Terrace k spans heights ``(k terrace, (k + 1) terrace]``; its outer
    boundary is the contour where the smooth profile reaches its foot, so
    the hull lies 0-1 terrace above the smooth pyramid (the bumps stage's
    verified mesh). ``points`` ring points per level, two rings per level.
    """
    if height <= 0 or width <= 0 or terrace <= 0:
        msg = f"bump height, width and terrace must be positive, got {height!r} / {width!r} / {terrace!r}"
        raise ValueError(msg)
    theta = np.linspace(0.0, 2.0 * math.pi, points, endpoint=False)
    ratio = height / terrace
    levels = round(ratio) if math.isclose(ratio, round(ratio), rel_tol=0.0, abs_tol=1e-9) \
        else int(math.ceil(ratio))
    rings = []
    for k in range(levels):
        z_bot = k * terrace
        z_top = min((k + 1) * terrace, height)
        r = reuleaux_radius(theta, width, 1.0 - z_bot / height)
        xy = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
        rings.append(np.column_stack([xy, np.full(points, z_bot)]))
        rings.append(np.column_stack([xy, np.full(points, z_top)]))
    rings.append(np.array([[0.0, 0.0, float(height)]]))
    return np.concatenate(rings)


@dataclass(frozen=True)
class BumpPatch:
    """The geometry of the mat's bump patches, relative to the body origin
    (the slab top under the first patch's start corner on the lane's centre
    line): strip boxes (centre, half-extents) and bump meshes (position of
    the base centre, quaternion about z, size, asset index), with
    ``assets`` the vertex sets of one mesh per pattern size.
    ``strip_patch`` / ``bump_patch`` say which occurrence a geom belongs
    to, ``bump_strip`` which strip a bump sits on.
    """

    strips: str
    length: float
    width: float
    period: float
    strip_pos: np.ndarray
    strip_size: np.ndarray
    strip_patch: np.ndarray
    bump_pos: np.ndarray
    bump_quat: np.ndarray
    bump_size: np.ndarray
    bump_asset: np.ndarray
    bump_strip: np.ndarray
    bump_patch: np.ndarray
    assets: tuple[np.ndarray, ...]

    @property
    def patches(self) -> int:
        return int(self.strip_patch.max()) + 1 if len(self.strip_patch) else 0


def bump_patch_geometry(  # noqa: PLR0913, PLR0915
    pattern: BumpPattern, strips: str, seed: int, patches: int, length: float, width: float,
    period: float,
) -> BumpPatch:
    """The pure layout of ``patches`` bump patches of ``length`` x ``width``
    metres, ``period`` metres apart along +y, from ``seed``.

    A patch covers y in [0, length) and |x| <= width / 2 of the body frame
    (patch p at y + p period). Strips are boxes ``strip_thickness`` thick
    and ``strip_pitch - groove_width`` wide, centred in the patch:
    ``"along"`` lays them along y (``floor(width / strip_pitch)`` strips),
    ``"across"`` along x (``floor(length / strip_pitch)``). Every strip
    carries one bump per ``pitch`` (``floor(strip length / pitch)``
    positions, centred): sizes cycle through ``pattern.sizes`` with the
    strip index as offset, the lateral zigzag alternates sides starting
    with + on even strip + position sums, and three draws per bump in a
    fixed order (offset along the strip in +- ``jitter``, zigzag fraction,
    orientation about z) come from ``numpy.random.default_rng(seed)``,
    patch by patch, strip by strip, position by position. A bump's
    footprint (circumradius ``width / sqrt 3``) stays ``BUMP_STRIP_MARGIN_M``
    inside its strip's flat part and inside the patch. Bumps sit on the
    strip tops (``z = strip_thickness``).
    """
    if strips not in BUMP_STRIPS:
        msg = f"bump_strips must be one of {BUMP_STRIPS}, got {strips!r}"
        raise ValueError(msg)
    patches = _check_int("bump patch", "bump_patches", patches, 1)
    if not (length > 0 and width > 0):
        msg = f"bump patch length and width must be positive, got {length!r} x {width!r}"
        raise ValueError(msg)
    if patches > 1 and period < length:
        msg = f"period must be at least the patch length ({length:g} m), got {period!r}"
        raise ValueError(msg)
    along = strips == "along"
    half_flat = pattern.strip_half_width
    half_t = pattern.strip_thickness / 2
    # The strips are laid across the lateral extent, each running the along extent.
    lateral_lo, lateral_extent = (-width / 2, width) if along else (0.0, length)
    along_lo, along_extent = (0.0, length) if along else (-width / 2, width)
    n_strips = int(math.floor(lateral_extent / pattern.strip_pitch + 1e-9))
    lateral_start = lateral_lo + (lateral_extent - n_strips * pattern.strip_pitch) / 2
    n_positions = int(math.floor(along_extent / pattern.pitch + 1e-9))
    along_start = along_lo + (along_extent - n_positions * pattern.pitch) / 2
    sizes = pattern.sizes
    rng = np.random.default_rng(seed)

    strip_pos, strip_size, strip_patch = [], [], []
    bump_pos, bump_quat, bump_size, bump_asset, bump_strip, bump_patch = [], [], [], [], [], []
    for p in range(patches):
        y0 = p * period
        for k in range(n_strips):
            centre = lateral_start + (k + 0.5) * pattern.strip_pitch
            strip = p * n_strips + k
            if along:
                strip_pos.append((centre, along_lo + along_extent / 2 + y0, half_t))
                strip_size.append((half_flat, along_extent / 2, half_t))
            else:
                strip_pos.append((along_lo + along_extent / 2, centre + y0, half_t))
                strip_size.append((along_extent / 2, half_flat, half_t))
            strip_patch.append(p)
            for i in range(n_positions):
                jitter = rng.uniform(-pattern.jitter, pattern.jitter)
                zigzag = rng.uniform(*pattern.zigzag)
                theta = rng.uniform(0.0, 2.0 * math.pi)
                asset = (i + k) % len(sizes)
                height, bump_width = sizes[asset]
                reach = bump_width / math.sqrt(3.0)
                amplitude = max(half_flat - reach - BUMP_STRIP_MARGIN_M, 0.0)
                sign = 1.0 if (i + k) % 2 == 0 else -1.0
                u = along_start + (i + 0.5) * pattern.pitch + jitter
                u = min(max(u, along_lo + reach), along_lo + along_extent - reach)
                v = centre + sign * amplitude * zigzag
                if along:
                    bump_pos.append((v, u + y0, pattern.strip_thickness))
                else:
                    bump_pos.append((u, v + y0, pattern.strip_thickness))
                bump_quat.append((math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2)))
                bump_size.append((height, bump_width))
                bump_asset.append(asset)
                bump_strip.append(strip)
                bump_patch.append(p)
    assets = tuple(bump_vertices(height, bump_width, pattern.terrace) for height, bump_width in sizes)
    return BumpPatch(
        strips, float(length), float(width), float(period),
        np.array(strip_pos, dtype=float).reshape(-1, 3),
        np.array(strip_size, dtype=float).reshape(-1, 3),
        np.array(strip_patch, dtype=int),
        np.array(bump_pos, dtype=float).reshape(-1, 3),
        np.array(bump_quat, dtype=float).reshape(-1, 4),
        np.array(bump_size, dtype=float).reshape(-1, 2),
        np.array(bump_asset, dtype=int),
        np.array(bump_strip, dtype=int),
        np.array(bump_patch, dtype=int),
        assets,
    )
