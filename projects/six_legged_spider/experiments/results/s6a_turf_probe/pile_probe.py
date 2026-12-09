"""S6a turf compliance probe (surface_design.md section 8, S6a; read-only on
runs/, scratch only).

The turf section of ``TERRAINS["lab"]`` is a rigid 8 mm sheet (2.2). The real
turf is 14 mm thick in total (user, 30 Oct, experiments/real_course.md:55;
LAB_CHECKLIST.md 7.x row 2: "unloaded 1.4 cm"), so the physically consistent
what-if is a slab top at 14 mm: ``pile`` = 6 mm above the 8 mm loaded height
(assumption: the loaded height itself is unmeasured, FILL-Q3), a loaded foot
sinking at most ~6 mm. The design's 20-32 mm pile (1.3, S6a; 28 mm top) is a
literature value that this fact supersedes; pile 20 mm stays only as an upper
what-if labelled superseded.

A treatment has two independent axes, because raising and softening together
confound (review, 30 Oct):
  raise   ``pile`` > 0: every turf slab top at ``height + pile`` (geom_pos z)
          and both ramp boxes lifted straight up by ``pile / cos a``. Their top
          faces keep meeting on the ridge, the foot end stays at the slab's
          front face, nothing overhangs the cardboard and no size is written.
          (The earlier recipe, an offset along the normal plus ``pile tan a``
          of growth, pushed the foot end up to 6.9 mm past the slab's face: an
          undercut lip over the cardboard, unseen by the rays of that round.)
  soften  solref / solimp written per geom on the turf (and ramp) geoms.
Rigid raised rows have the first and not the second, soft no-raise rows the
second and not the first. ``floor_height`` (rules, clearance) and the spawn
keep ``height``, as the design says. ``turf_height`` instead builds the lab
terrain with another turf ``height`` through project code only (no probe write
at all): the control of the raise recipe.

A second, physically stricter pile (``Pile.layered``): the rigid slab and ramp
stay where they are (the backing) and a separate soft box per slab / ramp box
(one-geom static bodies ``pile_<name>``, parked when not turf) forms the pile
above them, so a loaded foot sinks through the pile onto the backing and only
brushes the pile while swinging.

Modes:
  calibrate / grid -> settings on fast-l-robust walking on flat soft turf
                      (order (1, 0, 2), ramp parked), 15 s: median sink of
                      foot-turf contacts carrying 10-14 N (and the pile's
                      share of the load when layered)
  compare          -> one rollout per cell (the published friction only)
  sweep            -> the same per cell, over FRICTIONS: every cell a
                      distribution of 7 rollouts with common turf friction
                      values for control and treatment (a 1 % friction change
                      flips a gait, so one rollout says nothing about the
                      design's 0.5 s threshold; sweep_analysis.py reads it)

Fix round (review findings, 30 Oct): MuJoCo applies a geom's solref / solimp
to the friction rows of its contacts as well (no per-geom solreffriction;
pair_solreffriction is ignored under the default pyramidal cone:
slope_creep_pairs.log), so a per-geom soft slab also creeps under a
tangential load inside the friction cone (S6a-review/slope_creep.log).
``Pile.elliptic`` + ``Pile.impratio`` switch the solver to elliptic cones
with a friction-to-normal impedance ratio (option/impratio), the one knob
that hardens the friction rows under a soft normal row
(slope_creep_elliptic.log: at impratio 100 the brick holds on the 10 deg
slope, 1.2 mm in 5 s, and the sink stays). Rigid rows under the same
options (``is_rigid``) are the control. The swing-foot, slip-on-ramp and
belly metrics are gated per foot / per body on their own position, not on
the core's (finding 2). Rays also read the cardboard, the mat and the slab
before the ramp foot (finding 3).

Second fix attempt (30 Oct): ``soften`` now restores the rigid values on every
slab and ramp box first, and ``check_softness`` asserts that only the applied
layout's turf is soft. Before it, ``install_pile`` softened the NOMINAL turf
slots and a later scenario added its own, so in every mat-first (and calibration
(1, 0, 2)) single-slab row the cardboard stayed soft as well.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))

import mujoco  # noqa: E402

import hexapod.simulation as simulation_module  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import NOMINAL, HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import (  # noqa: E402
    COURSE_SLAB_M, RAMP_GEOMS, RAMP_PARK_Z, RAMP_PARKED_HALF_LENGTH_M, TERRAINS, floor_slot,
)

CHAMPIONS = {  # the three of heldout.COURSE_RUNS decide (design S6a); the two hardening parents inform
    "fast-l-robust": "runs/fast-l-robust",
    "race24-cpg": "runs/race24-cpg",
    "race24-legs-forever": "runs/race24-legs-forever",
    "course-fl": "runs/course-fl",
    "course-legs": "runs/course-legs",
}
DECIDING = ("fast-l-robust", "race24-cpg", "race24-legs-forever")
TURF = "turf"
LOADED_N = (10.0, 14.0)  # a stance foot: 10.9 / 12.3 N per foot in tripod stance (design 0)
STANCE_N = 3.0  # N: a foot carrying at least this much stands on the floor
SWING_SPEED = 0.05  # m/s along the heading: a foot moving forward faster than this is swinging
RIGID_SOLREF = (0.02, 1.0)
RIGID_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
PILE_PREFIX = "pile_"
RAY_X = 0.72  # m: where the surface rays are cast (clear of the robot, inside the mat patch)
FRICTIONS = (0.38, 0.39, 0.395, 0.40, 0.405, 0.41, 0.42)  # turf sliding friction: published 0.40 +- 5 %
ARRIVAL_SCALES = (0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.05)  # every surface's friction x this: varies the arrival too
NOMINAL_FRICTIONS = (0.35, 0.40, 0.70)  # cardboard, turf, bumpmat of TERRAINS["lab"] (by surface index)
ORDERS = {"nominal": None, "mat-first": {"course_order": (2, 0, 1)}}
NORAMP_ORDERS = {"nominal-noramp": {"course_order": (0, 1, 2), "ramp_angle_deg": 0.0},
                 "mat-first-noramp": {"course_order": (2, 0, 1), "ramp_angle_deg": 0.0}}


@dataclass(frozen=True)
class Pile:
    """A turf what-if: raised ``pile`` m above ``height``; MuJoCo solref
    (timeconst, dampratio) and solimp (d0, dwidth, width, midpoint, power)
    (rigid values + ``pile`` > 0 = a rigid raise; ``pile`` 0 + soft values = a
    soft sheet, nothing raised). ``layered``: a separate soft box over the
    rigid slab / ramp (the backing) instead of softening the slab itself.
    ``turf_height``: the turf's ``height`` through project code, no probe write.
    ``force_install``: run ``install_pile`` even with nothing to install (the
    control that the installation itself changes nothing, bit for bit).
    ``spawn_lift``: the spawn raised, the course untouched: project-code
    ``turf_height`` shifts the spawn as well whenever the turf's slot touches
    |y| <= 1 m (``layout_spawn_height``), so nominal H rows carry both."""

    name: str
    pile: float
    timeconst: float
    d0: float
    dwidth: float = 0.95
    width: float | None = None  # None = the pile depth
    midpoint: float = 0.5
    power: float = 2.0
    dampratio: float = 1.0
    layered: bool = False
    elliptic: bool = False  # option/cone = elliptic: pure friction rows (pyramidal mixes them with the normal)
    impratio: float = 1.0  # option/impratio: friction-to-normal impedance ratio (elliptic cones)
    turf_height: float | None = None
    force_install: bool = False
    spawn_lift: float = 0.0  # m added to the spawn height (a project-code turf height in slot 1 moves the spawn too)

    @property
    def solref(self) -> tuple[float, float]:
        return (self.timeconst, self.dampratio)

    @property
    def is_rigid(self) -> bool:
        """No pile and MuJoCo's default contact: nothing to install (the
        solver options still apply: a rigid-elliptic row is the control)."""
        return (self.pile == 0.0 and self.solref == RIGID_SOLREF and self.solimp == RIGID_SOLIMP
                and not self.force_install)

    @property
    def is_soft(self) -> bool:
        return self.solref != RIGID_SOLREF or self.solimp != RIGID_SOLIMP

    @property
    def solimp(self) -> tuple[float, float, float, float, float]:
        width = self.pile if self.width is None else self.width
        return (self.d0, self.dwidth, width, self.midpoint, self.power)


RIGID = Pile("rigid", 0.0, RIGID_SOLREF[0], RIGID_SOLIMP[0], RIGID_SOLIMP[1], RIGID_SOLIMP[2])


def turf_index(sim: HexapodSim) -> int:
    return [s.name for s in sim.terrain.sections].index(TURF)


def turf_geoms(sim: HexapodSim) -> tuple[np.ndarray, list[int]]:
    """The slabs carrying the turf in the applied layout, and the ramp boxes
    when the ramp is up (it rests in the turf and carries its surface)."""
    layout = sim._course_layout
    index = turf_index(sim)
    slabs = np.array([
        g for g, slot in zip(sim._slabs, sim._floor_slots) if layout.order[slot] == index
    ], dtype=int)
    ramps: list[int] = []
    if layout.ramp is not None and layout.ramp_surface is None:
        at = layout.ramp[2]
        if layout.order[int(layout.slot(at))] == index:
            ramps = [sim._ramp_geoms[name] for name in RAMP_GEOMS]
    return slabs, ramps


_ORIGINAL_BUILD_WORLD = simulation_module.build_world


def build_world_with_pile_boxes(terrain):
    """``build_world`` plus one parked one-geom static body ``pile_<name>`` per
    slab (``floor``, ``floor_k``) and per ramp box, carrying the turf's
    surface at priority 1 (the layered what-if; moved by ``install_pile``)."""
    world = _ORIGINAL_BUILD_WORLD(terrain)
    spec = world.spec
    section = next(s for s in terrain.sections if s.name == TURF)
    box = mujoco.mjtGeom.mjGEOM_BOX
    half_width = None
    for geom in list(spec.geoms):
        if floor_slot(geom.name) is None and geom.name not in RAMP_GEOMS:
            continue
        size = list(geom.size)
        if geom.name in RAMP_GEOMS:
            size = [size[0], RAMP_PARKED_HALF_LENGTH_M, COURSE_SLAB_M / 2]
        body = spec.worldbody.add_body(name=PILE_PREFIX + geom.name)
        pile = body.add_geom(
            name=PILE_PREFIX + geom.name, type=box, size=size,
            pos=[float(geom.pos[0]), float(geom.pos[1]), RAMP_PARK_Z],
            rgba=[0.3, 0.7, 0.3, 0.4],
        )
        pile.friction = [section.friction, section.torsional, section.rolling]
        pile.condim = section.condim
        pile.priority = 1
    return world


def install_pile(sim: HexapodSim, pile: Pile) -> None:
    """Wrap ``sim._write_course`` so every applied layout (a scenario's and
    the NOMINAL restore) gets the soft pile on its turf geoms.

    Single-slab: the turf slab tops at ``height + pile`` (geom_pos z), the
    ramp boxes lifted straight up by ``pile / cos a`` (same top surface as an
    offset along the normal, the two top faces still meet on the ridge, the
    foot end stays at the slab's front face, no size write), solref / solimp
    on all of them (the rigid values in a rigid raise).

    Layered: slabs and ramps untouched; the ``pile_<name>`` boxes are placed
    with their tops at ``height + pile`` over the turf slabs (parked
    elsewhere) and over the ramp boxes (same lift; they take the ramp box's
    size, being parked at another one), with the soft solref / solimp; their
    ramp geoms join ``sim._ramps`` so ``set_payload`` keeps their quaternions
    live.
    """
    original = sim._write_course
    model = sim.model
    half_slab = COURSE_SLAB_M / 2
    pile_of: dict[int, int] = {}
    pile_ramps: dict[str, int] = {}
    if pile.layered:
        for g in (*sim._slabs, *(sim._ramp_geoms[n] for n in RAMP_GEOMS)):
            pile_of[int(g)] = model.geom(PILE_PREFIX + model.geom(int(g)).name).id
        pile_ramps = {n: pile_of[sim._ramp_geoms[n]] for n in RAMP_GEOMS}
        sim._ramps = np.concatenate([sim._ramps, np.array(list(pile_ramps.values()), dtype=int)])
        model.geom_sameframe[sim._ramps] = 0
    sim.pile_geoms = np.array(sorted(pile_of.values()), dtype=int)  # for the metrics

    # Every geom the pile can touch, with its compiled (rigid) contact values:
    # ``_write_course`` does not write solref / solimp, so the slabs of a
    # previously applied layout must be restored here or they stay soft under
    # another surface (the mat-first rows' cardboard, attempt 1 of the fix).
    softenable = np.array(sorted({*(int(g) for g in sim._slabs),
                                  *(int(sim._ramp_geoms[n]) for n in RAMP_GEOMS),
                                  *pile_of.values()}), dtype=int)
    rigid_solref = model.geom_solref[softenable].copy()
    rigid_solimp = model.geom_solimp[softenable].copy()

    def soften(geoms) -> None:
        model.geom_solref[softenable] = rigid_solref
        model.geom_solimp[softenable] = rigid_solimp
        for g in geoms:
            model.geom_solref[g] = pile.solref
            model.geom_solimp[g] = pile.solimp

    def raise_ramp(src: int, dst: int, angle: float) -> None:
        model.geom_pos[dst] = model.geom_pos[src] + np.array([0.0, 0.0, pile.pile / math.cos(angle)])
        if dst != src:  # a layered pile box, parked at another size and attitude
            model.geom_quat[dst] = model.geom_quat[src]
            model.geom_size[dst] = model.geom_size[src]
            model.geom_rbound[dst] = float(np.linalg.norm(model.geom_size[dst]))
            model.geom_aabb[dst] = (0.0, 0.0, 0.0, *model.geom_size[dst])

    def write(layout, bump_contact=None):
        original(layout, bump_contact)
        slabs, ramps = turf_geoms(sim)
        angle = math.radians(layout.ramp[0]) if ramps else 0.0
        if not pile.layered:
            model.geom_pos[slabs, 2] += pile.pile
            for g in ramps:
                raise_ramp(g, g, angle)
            soften((*slabs, *ramps))
            return
        turf_set = set(int(g) for g in slabs)
        height = layout.surfaces[turf_index(sim)].height
        for g, p in pile_of.items():
            if g in turf_set:
                model.geom_pos[p] = (model.geom_pos[g, 0], model.geom_pos[g, 1],
                                     height + pile.pile - half_slab)
            elif model.geom(g).name in RAMP_GEOMS:
                if ramps:
                    raise_ramp(g, p, angle)
                else:
                    model.geom_pos[p, 2] = RAMP_PARK_Z
            else:
                model.geom_pos[p, 2] = RAMP_PARK_Z
        soften(pile_of.values())

    sim._write_course = write
    sim.pile_expected_soft = lambda: (  # for ``check_softness``
        set(int(g) for g in sim.pile_geoms) if pile.layered
        else set(int(g) for part in turf_geoms(sim) for g in part))
    write(sim._course_layout)  # the nominal layout is already applied


def check_softness(sim: HexapodSim, pile: Pile) -> None:
    """Exactly the applied layout's turf geoms (or the pile boxes) are soft;
    every other slab and ramp box has MuJoCo's rigid values."""
    model = sim.model
    expected = sim.pile_expected_soft() if hasattr(sim, "pile_expected_soft") else set()
    pool = set(int(g) for g in sim._slabs) | {int(sim._ramp_geoms[n]) for n in RAMP_GEOMS} | expected
    for g in pool:
        soft = g in expected
        ref = pile.solref if soft else RIGID_SOLREF
        imp = pile.solimp if soft else RIGID_SOLIMP
        assert tuple(model.geom_solref[g]) == tuple(ref), (model.geom(g).name, model.geom_solref[g], ref)
        assert np.allclose(model.geom_solimp[g], imp), (model.geom(g).name, model.geom_solimp[g], imp)


class Metrics:
    """Per-control-step measurements (``on_step``), after the stand-up second.

    A foot-step is *swing* when the foot moves along the heading faster than
    ``SWING_SPEED`` (a slipping stance foot moves backwards), *stance* when it
    is not swinging and carries at least ``STANCE_N`` of floor force; *turf*
    contacts are those with the turf slabs, the ramp boxes (when in the
    turf) and the pile boxes of the layered what-if.
    """

    def __init__(self, sim: HexapodSim) -> None:
        self.sim = sim
        self.feet = np.array(sim._feet)
        slabs, ramps = turf_geoms(sim)
        pile = getattr(sim, "pile_geoms", np.zeros(0, dtype=int))
        self.turf = set(int(g) for g in (*slabs, *ramps, *pile))
        self.pile = set(int(g) for g in pile)
        self.is_surface = sim._is_floor.copy()
        self.is_surface[pile] = True
        layout = sim._course_layout
        index = turf_index(sim)
        L = layout.section_length
        self.turf_y = (layout.slot_of(index) * L, layout.slot_of(index) * L + L)
        self.ramp_y = None
        if layout.ramp is not None:
            angle, run, at = layout.ramp
            self.ramp_y = (at, at + 2 * run + layout.ramp_top)
        self.dt = sim.control_dt
        self.stand_up = round(1.0 / sim.control_dt)
        self.step = 0
        self.prev = None
        self.start = None
        self.forward = None
        self.crossed = {}
        self.max_along = 0.0
        self.loaded_pen = []  # per loaded foot-step (10-14 N on turf): max penetration of its turf contacts
        self.loaded_pile_share = []  # ... the pile boxes' share of that load (layered)
        self.stance_pen = []
        self.stance_force = []
        self.slip = 0.0
        self.slip_ramp = 0.0
        self.swing_steps = 0  # swinging foot-steps while the core is in the turf section
        self.swing_in_turf = 0  # ... touching a turf geom
        self.swing_normal = 0.0
        self.swing_tang = 0.0
        self.swing_lift = []  # swing foot bottom (lowest corner proxy: geom centre z - half) above the backing
        self.turf_steps = 0  # control steps with the core inside the turf slot
        self.body_turf_steps = 0  # ... with the core or any foot inside it (a stalled gait's front feet)
        self.foot_turf_steps = 0  # foot-steps with that foot inside the turf slot (by its own position)
        self.turf_low = 0
        self.turf_feet_down = 0  # feet standing on a turf geom, summed over body_turf_steps
        self.ramp_steps = 0
        self.ramp_low = 0
        self.wrench = np.zeros(6)
        self.foot_half = float(sim.model.geom_size[self.feet[0], 2])
        # The belly (core + spine) brushing the pile: steps in the turf section
        # with a body-turf contact, and the normal force it carries
        self.is_belly = np.zeros(sim.model.ngeom, dtype=bool)
        self.is_belly[sim._belly] = True
        self.belly_steps = 0
        self.belly_normal = 0.0
        self.leg_turf_normal = 0.0  # non-foot leg geoms touching turf (knees, shins) in the turf section

    def __call__(self, sim: HexapodSim) -> None:
        data, model = sim.data, sim.model
        core = data.xpos[sim.core_body].copy()
        if self.start is None:
            self.start = core[:2].copy()
            fwd, _ = sim._heading()
            self.forward = fwd[:2] / np.linalg.norm(fwd[:2])
            self.prev = data.geom_xpos[self.feet, :2].copy()
            self.step += 1
            return
        along = float((core[:2] - self.start) @ self.forward)
        self.max_along = max(self.max_along, along)
        t = self.step * self.dt + self.dt
        for metre in (1, 2, 3):
            if metre not in self.crossed and along >= metre:
                self.crossed[metre] = t
        pos = data.geom_xpos[self.feet, :2].copy()
        move = pos - self.prev
        self.prev = pos
        self.step += 1
        if self.step <= self.stand_up:
            return
        n = data.ncon
        nf = len(self.feet)
        normal_all = np.zeros(nf)
        normal_turf = np.zeros(nf)
        normal_pile = np.zeros(nf)
        tang_turf = np.zeros(nf)
        pen_turf = np.zeros(nf)
        touch_turf = np.zeros(nf, dtype=bool)
        belly_normal = 0.0
        leg_normal = 0.0
        if n:
            contact = data.contact
            g1, g2 = contact.geom1[:n], contact.geom2[:n]
            turf1 = np.array([int(g) in self.turf for g in g1])
            turf2 = np.array([int(g) in self.turf for g in g2])
            other = np.where(turf1, g2, g1)
            for k in np.flatnonzero((turf1 | turf2) & (sim._foot_index[other] < 0)):
                if contact.exclude[k]:
                    continue
                mujoco.mj_contactForce(model, data, int(k), self.wrench)
                if self.is_belly[other[k]]:
                    belly_normal += self.wrench[0]
                else:
                    leg_normal += self.wrench[0]
            foot_of = np.where(self.is_surface[g1], sim._foot_index[g2], -1)
            foot_of = np.where(self.is_surface[g2], sim._foot_index[g1], foot_of)
            floor_of = np.where(self.is_surface[g1], g1, g2)
            for k in np.flatnonzero(foot_of >= 0):
                if contact.exclude[k]:
                    continue
                mujoco.mj_contactForce(model, data, int(k), self.wrench)
                i = foot_of[k]
                normal_all[i] += self.wrench[0]
                fl = int(floor_of[k])
                if fl in self.turf:
                    touch_turf[i] = True
                    normal_turf[i] += self.wrench[0]
                    tang_turf[i] += math.hypot(self.wrench[1], self.wrench[2])
                    pen_turf[i] = max(pen_turf[i], -float(contact.dist[k]))
                    if fl in self.pile:
                        normal_pile[i] += self.wrench[0]
        on_turf = self.turf_y[0] <= along < self.turf_y[1]  # the core
        # Per foot, by the foot's own position along the course (finding 2:
        # a stalled gait has its front feet in the pile and on the ramp
        # while the core is still 0.1-0.2 m before the slot).
        foot_along = (pos - self.start) @ self.forward
        foot_on_turf = (self.turf_y[0] <= foot_along) & (foot_along < self.turf_y[1])
        foot_on_ramp = np.zeros(nf, dtype=bool)
        if self.ramp_y is not None:
            foot_on_ramp = (self.ramp_y[0] <= foot_along) & (foot_along < self.ramp_y[1])
        body_on_turf = on_turf or bool(foot_on_turf.any())
        forward_speed = (move @ self.forward) / self.dt
        dist = np.linalg.norm(move, axis=1)
        feet_z = data.geom_xpos[self.feet, 2] - self.foot_half
        backing = sim.floor_height(data.geom_xpos[self.feet, :2])
        for i in range(nf):
            swinging = forward_speed[i] > SWING_SPEED
            if not swinging and normal_all[i] >= STANCE_N:
                self.slip += dist[i]
                if foot_on_ramp[i]:
                    self.slip_ramp += dist[i]
            if foot_on_turf[i]:
                self.foot_turf_steps += 1
            if touch_turf[i] and LOADED_N[0] <= normal_turf[i] <= LOADED_N[1]:
                self.loaded_pen.append(pen_turf[i])
                self.loaded_pile_share.append(normal_pile[i] / normal_turf[i])
            if touch_turf[i] and normal_turf[i] >= STANCE_N and not swinging:
                self.stance_pen.append(pen_turf[i])
                self.stance_force.append(normal_turf[i])
            if swinging and foot_on_turf[i]:
                self.swing_steps += 1
                self.swing_lift.append(feet_z[i] - backing[i])
                if touch_turf[i]:
                    self.swing_in_turf += 1
                    self.swing_normal += normal_turf[i]
                    self.swing_tang += tang_turf[i]
        if body_on_turf:
            self.body_turf_steps += 1
            self.belly_steps += belly_normal > 0
            self.belly_normal += belly_normal
            self.leg_turf_normal += leg_normal
            self.turf_feet_down += int(np.sum(normal_turf >= STANCE_N))
        if on_turf:
            self.turf_steps += 1
            self.turf_low += sim.body_clearance() < sim.config.min_body_clearance
        if foot_on_ramp.any():  # the body rule while any foot is on the ramp
            self.ramp_steps += 1
            self.ramp_low += sim.body_clearance() < sim.config.min_body_clearance

    def summary(self) -> dict:
        def pct(values, q, scale=1e3):
            return None if not values else float(np.percentile(values, q)) * scale

        return {
            "t_1m": self.crossed.get(1), "t_2m": self.crossed.get(2), "t_3m": self.crossed.get(3),
            "max_along_m": self.max_along,
            "loaded_contacts": len(self.loaded_pen),
            "sink_loaded_p50_mm": pct(self.loaded_pen, 50),
            "sink_loaded_p5_mm": pct(self.loaded_pen, 5),
            "sink_loaded_p95_mm": pct(self.loaded_pen, 95),
            "pile_share_p50": pct(self.loaded_pile_share, 50, 1.0),
            "sink_stance_p50_mm": pct(self.stance_pen, 50),
            "sink_stance_max_mm": pct(self.stance_pen, 100),
            "stance_force_p50_N": pct(self.stance_force, 50, 1.0),
            "slip_m": self.slip, "slip_ramp_m": self.slip_ramp,
            "swing_steps": self.swing_steps, "swing_in_turf": self.swing_in_turf,
            "swing_in_turf_fraction": ((self.swing_in_turf / self.swing_steps)
                                       if self.swing_steps else None),
            "swing_normal_N": ((self.swing_normal / self.swing_in_turf)
                               if self.swing_in_turf else None),
            "swing_tang_N": (self.swing_tang / self.swing_in_turf) if self.swing_in_turf else None,
            "swing_lift_p50_mm": pct(self.swing_lift, 50),
            "turf_steps": self.turf_steps,
            "body_turf_steps": self.body_turf_steps,
            "foot_turf_steps": self.foot_turf_steps,
            "belly_touch_fraction": ((self.belly_steps / self.body_turf_steps)
                                     if self.body_turf_steps else None),
            "belly_normal_N": (self.belly_normal / self.body_turf_steps) if self.body_turf_steps else None,
            "leg_turf_normal_N": ((self.leg_turf_normal / self.body_turf_steps)
                                  if self.body_turf_steps else None),
            "turf_low_fraction": (self.turf_low / self.turf_steps) if self.turf_steps else None,
            "turf_feet_down_mean": ((self.turf_feet_down / self.body_turf_steps)
                                    if self.body_turf_steps else None),
            "ramp_steps": self.ramp_steps,
            "ramp_low_fraction": (self.ramp_low / self.ramp_steps) if self.ramp_steps else None,
        }


def evaluate(job: tuple) -> dict:
    champion, pile, scenario_kwargs, duration = job
    os.chdir(PROJECT)
    spec, genome = load_champion(PROJECT / CHAMPIONS[champion])
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    t0 = time.perf_counter()
    simulation_module.build_world = (
        build_world_with_pile_boxes if pile.layered else _ORIGINAL_BUILD_WORLD
    )
    terrain = TERRAINS["lab"]
    if pile.turf_height is not None:
        terrain = replace(terrain, sections=tuple(
            replace(s, height=pile.turf_height) if s.name == TURF else s for s in terrain.sections))
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    simulation_module.build_world = _ORIGINAL_BUILD_WORLD
    feet_prio = sim.model.geom_priority[sim._feet]
    slabs, ramps = turf_geoms(sim)
    assert np.all(sim.model.geom_priority[slabs] == 1) and np.all(feet_prio == 0), (
        feet_prio, sim.model.geom_priority[slabs])
    if pile.elliptic:
        sim.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    sim.model.opt.impratio = pile.impratio
    if not pile.is_rigid:
        install_pile(sim, pile)
    if pile.spawn_lift:
        sim._qpos0_z += pile.spawn_lift
        sim.model.qpos0[2] += pile.spawn_lift
    scenario = Scenario(**scenario_kwargs) if scenario_kwargs else NOMINAL
    if scenario != NOMINAL:
        sim._apply_course(scenario)  # so Metrics sees the rollout's geometry; rollout re-applies it
    check_softness(sim, pile)
    metrics = Metrics(sim)
    slabs, ramps = turf_geoms(sim)  # of the applied layout
    mujoco.mj_forward(sim.model, sim.data)
    tops = {}
    geomid = np.zeros(1, dtype=np.int32)
    layout = sim._course_layout
    L = layout.section_length
    # turf_top: the turf slot's surface 5 cm in (the slab top with the ramp
    # parked; with the ramp up and ramp_offset 0 it is the ramp's lower
    # face: the slab itself is never exposed on ``lab``, the ramp covers the
    # whole section). The other sections and the slab before the ramp foot
    # are read as well, so "unchanged" is measured, not inferred.
    # x = 0.72 m: outside the spawned robot (it sweeps |x| <= 0.63 m) and
    # inside the 1.5 m wide mat patch; a ray at x = 0.3 hit a leg brick.
    probes = {"turf_top": (RAY_X, metrics.turf_y[0] + 0.05)}
    names = [s.name for s in sim.terrain.sections]
    for name in ("cardboard", "bumpmat"):
        probes[name] = (RAY_X, layout.slot_of(names.index(name)) * L + 0.5)
    if ramps:
        angle, run, at = layout.ramp
        probes["before_foot"] = (RAY_X, at - 0.05)
        probes["before_foot_3mm"] = (RAY_X, at - 0.003)  # would see an overhang past the slab's face
        probes["ramp_foot"] = (RAY_X, at + 0.002)
        probes["crest"] = (RAY_X, at + run)
    for key, (x, y) in probes.items():
        d = mujoco.mj_ray(sim.model, sim.data, np.array([x, y, 1.0]),
                          np.array([0.0, 0.0, -1.0]), None, 1, -1, geomid)
        tops[key] = (round(1.0 - d, 4), sim.model.geom(int(geomid[0])).name)
    if scenario != NOMINAL:
        sim._apply_course(NOMINAL)
    controller = make_controller(spec.controller, params, sim.control_dt)
    result = sim.rollout(controller, duration, metrics, scenario, measure_legs=True, measure_lane=True)
    wall = time.perf_counter() - t0
    row = {"champion": champion, "pile": pile.name, "pile_m": pile.pile, "layered": pile.layered,
           "soft": pile.is_soft, "turf_height": pile.turf_height,
           "friction": (scenario_kwargs or {}).get("course_friction", NOMINAL_FRICTIONS)[1],
           "solref": pile.solref, "solimp": pile.solimp,
           "cone": "elliptic" if pile.elliptic else "pyramidal", "impratio": pile.impratio,
           "order": scenario_kwargs.get("course_order", (0, 1, 2)) if scenario_kwargs else (0, 1, 2),
           "ramp_deg": scenario_kwargs.get("ramp_angle_deg", 10.0) if scenario_kwargs else 10.0,
           "tops": tops, "ngeom": int(sim.model.ngeom), "wall_s": round(wall, 1), **asdict(result),
           "fitness": result.fitness, "failed": result.failed, **metrics.summary()}
    return row


def run_jobs(jobs: list, workers: int) -> list[dict]:
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=1))
    print(f"{len(rows)} rollouts in {time.perf_counter() - t0:.0f} s wall, {workers} workers",
          flush=True)
    return rows


def fmt_time(value) -> str:
    return "DNF" if value is None else f"{value:.2f}"


def _mm(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def _f(v, digits=2) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


GRID_HEADER = (
    "| setting | solref | solimp | layered | turf top (m) | fwd 15 s (m) | sink 10-14 N p50 / p5 / p95 (mm) | n | "
    "pile share p50 | stance sink p50 / max (mm) | stance force p50 (N) | swing in turf | swing load (N) | "
    "swing drag (N) | swing lift p50 (mm) | slip (m) | body<2cm turf (%) | legs close (%) | failed |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def grid_row(r: dict) -> str:
    return (
        f"| {r['pile']} | {tuple(round(v, 3) for v in r['solref'])} | "
        f"{tuple(round(v, 4) for v in r['solimp'])} | {r['layered']} | {r['tops']['turf_top'][0]:.3f} | "
        f"{r['forward']:.2f} | "
        f"{_mm(r['sink_loaded_p50_mm'])} / {_mm(r['sink_loaded_p5_mm'])} / {_mm(r['sink_loaded_p95_mm'])} | "
        f"{r['loaded_contacts']} | {_f(r['pile_share_p50'])} | "
        f"{_mm(r['sink_stance_p50_mm'])} / {_mm(r['sink_stance_max_mm'])} | "
        f"{_f(r['stance_force_p50_N'], 1)} | {_f(r['swing_in_turf_fraction'])} | {_f(r['swing_normal_N'])} | "
        f"{_f(r['swing_tang_N'])} | {_mm(r['swing_lift_p50_mm'])} | {r['slip_m']:.2f} | "
        f"{_f(None if r['turf_low_fraction'] is None else 100 * r['turf_low_fraction'], 0)} | "
        f"{100 * r['legs_too_close']:.1f} | {'FAILED' if r['failed'] else 'ok'} |")


def calibrate_grid(workers: int, settings: list[dict], tag: str) -> list[dict]:
    grid = [Pile(**kw) for kw in settings]
    scenario = {"course_order": (1, 0, 2), "ramp_angle_deg": 0.0}
    jobs = [("fast-l-robust", RIGID, scenario, 15.0)]
    jobs += [("fast-l-robust", p, scenario, 15.0) for p in grid]
    rows = run_jobs(jobs, workers)
    (HERE / f"{tag}.json").write_text(json.dumps(rows, indent=1, default=str))
    text = "\n".join([GRID_HEADER, *(grid_row(r) for r in rows)]) + "\n"
    (HERE / f"{tag}.md").write_text(text)
    print(text)
    return rows


COMPARE_HEADER = (
    "| champion | order | pile | cone / impratio | 3 m (s) | t 1 m / 2 m / 3 m (s) | furthest (m) | min clear (cm) | "
    "body low (%) | body low, foot on ramp (%) | min leg gap (cm) | legs close (%) | lane (m) | "
    "slip total / foot on ramp (m) | sink 10-14 N p50 (mm) | pile share | swing in turf (foot) | swing load / drag (N) | "
    "swing lift p50 (mm) | feet on turf (mean) | belly touch frac / mean N | legs on turf mean N | "
    "steps body over turf / core in turf | turf+5cm / before foot / foot-3mm / ramp foot / crest / cardboard / mat (m) | failed | wall s |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def compare_row(r: dict) -> str:
    legs = "-" if r["min_leg_gap"] is None else f"{r['min_leg_gap'] * 100:.2f}"
    tops = r["tops"]
    tops_text = f"{tops['turf_top'][0]:.4f}"
    if "crest" in tops:
        tops_text += (f" / {tops['before_foot'][0]:.4f} / {tops['before_foot_3mm'][0]:.4f} / "
                      f"{tops['ramp_foot'][0]:.4f} / {tops['crest'][0]:.4f}")
    else:
        tops_text += " / - / - / - / -"
    tops_text += (f" / {tops['cardboard'][0]:.4f} / {tops['bumpmat'][0]:.4f} "
                  f"({tops['bumpmat'][1]})")
    return (
        f"| {r['champion']} | {r['order_name']} | {r['pile']} | {r['cone']} / {r['impratio']:g} | "
        f"{fmt_time(r['time_to_3m'])} | "
        f"{fmt_time(r['t_1m'])} / {fmt_time(r['t_2m'])} / {fmt_time(r['t_3m'])} | {r['max_along_m']:.2f} | "
        f"{r['min_clearance'] * 100:.2f} | {100 * r['body_too_low']:.1f} | "
        f"{_f(None if r['ramp_low_fraction'] is None else 100 * r['ramp_low_fraction'], 0)} | "
        f"{legs} | {100 * r['legs_too_close']:.1f} | {r['lane']:.2f} | "
        f"{r['slip_m']:.2f} / {r['slip_ramp_m']:.2f} | {_mm(r['sink_loaded_p50_mm'])} | "
        f"{_f(r['pile_share_p50'])} | {_f(r['swing_in_turf_fraction'])} | "
        f"{_f(r['swing_normal_N'])} / {_f(r['swing_tang_N'])} | {_mm(r['swing_lift_p50_mm'])} | "
        f"{_f(r['turf_feet_down_mean'], 1)} | {_f(r['belly_touch_fraction'])} / {_f(r['belly_normal_N'])} | "
        f"{_f(r['leg_turf_normal_N'])} | {r['body_turf_steps']} / {r['turf_steps']} | {tops_text} | "
        f"{'FAILED' if r['failed'] else 'ok'} | {r['wall_s']} |")


def compare(workers: int, piles: list[Pile], duration: float = 30.0,
            champions: tuple = tuple(CHAMPIONS), tag: str = "compare",
            orders: dict | None = None) -> list[dict]:
    orders = orders or {"nominal": None, "mat-first": {"course_order": (2, 0, 1)}}
    jobs = []
    names = []
    for champion in champions:
        for order_name, kwargs in orders.items():
            for pile in (RIGID, *piles):
                jobs.append((champion, pile, kwargs, duration))
                names.append(order_name)
    rows = run_jobs(jobs, workers)
    for row, order_name in zip(rows, names):
        row["order_name"] = order_name
    (HERE / f"{tag}.json").write_text(json.dumps(rows, indent=1, default=str))
    text = "\n".join([COMPARE_HEADER, *(compare_row(r) for r in rows)]) + "\n"
    (HERE / f"{tag}.md").write_text(text)
    print(text)
    return rows


def sweep(workers: int, piles: list[Pile], champions: tuple = tuple(CHAMPIONS), tag: str = "sweep",
          orders: dict | None = None, frictions: tuple = FRICTIONS, duration: float = 30.0,
          scales: tuple | None = None) -> list[dict]:
    """Every (champion, order, treatment) cell over ``frictions`` of the turf
    (the same values for every treatment): ``order_name`` + ``friction`` in
    the row. Raw JSON only; sweep_analysis.py makes the tables.

    A turf-only perturbation changes nothing before a foot first touches the
    turf, so all 7 rollouts of a cell reach the ramp foot in the same state (t
    at 1 m identical in the mat-first rows). ``scales`` (every surface's
    friction x scale) varies the arrival as well: the honest noise test of a
    stall at the foot."""
    orders = orders or ORDERS
    jobs, names = [], []
    for champion in champions:
        for order_name, kwargs in orders.items():
            for pile in piles:
                for f in (scales or frictions):
                    cell = dict(kwargs or {})
                    cell["course_friction"] = (tuple(f * v for v in NOMINAL_FRICTIONS) if scales
                                               else (NOMINAL_FRICTIONS[0], f, NOMINAL_FRICTIONS[2]))
                    jobs.append((champion, pile, cell, duration))
                    names.append(order_name)
    rows = run_jobs(jobs, workers)
    for row, order_name in zip(rows, names):
        row["order_name"] = order_name
    (HERE / f"{tag}.json").write_text(json.dumps(rows, default=str))
    print(f"{tag}: {len(rows)} rollouts, {len(piles)} treatments", flush=True)
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if mode == "grid":
        calibrate_grid(workers, json.loads(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "grid")
    elif mode == "compare":
        piles = [Pile(**s) for s in json.loads(sys.argv[3])]
        champs = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else tuple(CHAMPIONS)
        tag = sys.argv[5] if len(sys.argv) > 5 else "compare"
        orders = json.loads(sys.argv[6]) if len(sys.argv) > 6 else None
        if orders:
            orders = {k: (None if v is None else {kk: (tuple(vv) if isinstance(vv, list) else vv)
                                                  for kk, vv in v.items()}) for k, v in orders.items()}
        compare(workers, piles, champions=champs, tag=tag, orders=orders)
    elif mode == "sweep":
        piles = [Pile(**s) for s in json.loads(sys.argv[3])]
        champs = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else tuple(CHAMPIONS)
        tag = sys.argv[5] if len(sys.argv) > 5 else "sweep"
        flags = sys.argv[6:]
        sweep(workers, piles, champions=champs, tag=tag, orders=NORAMP_ORDERS if "noramp" in flags else None,
              scales=ARRIVAL_SCALES if "arrival" in flags else None)
    else:
        raise SystemExit(f"unknown mode {mode}")
