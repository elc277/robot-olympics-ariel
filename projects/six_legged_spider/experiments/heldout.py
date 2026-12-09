"""Held-out robustness test: champions under conditions no run trained on.

    uv run python experiments/heldout.py                  # every champion
    uv run python experiments/heldout.py fast-l fast-l-robust   # a selection
    uv run python experiments/heldout.py course           # the course block only
    uv run python experiments/heldout.py course race24-cpg      # ... for a selection
    uv run python experiments/heldout.py lab              # the real-course block only
    uv run python experiments/heldout.py lab course-fl    # ... for a selection
    uv run python experiments/heldout.py race             # the race-course block only
    uv run python experiments/heldout.py race lab-fl      # ... for a selection

12 random conditions (friction x0.75-1.25, servo strength x0.85-1.15, 0-40 ms
extra delay, 0-0.25 kg extra payload, random start phase, bump layouts 10-29,
none of which training used) on linoleum, carpet and rugged carpet, 30 s each,
plus the nominal conditions. Deterministic: the conditions come from a fixed
seed (2026), independent of every training seed.

The course block (``COURSE_RUNS``, after the rows above; ``course`` on the
command line runs it alone): the nominal course model (``TERRAINS["course"]``:
linoleum, carpet, flat, 1 m each, repeated) plus 12 random courses (section
order, per-surface friction and torsional bands, a ramp in 6 of them; no other
perturbation) from their own generator (seed 2027), 30 s each, with the lane
the robot needed. The zero-shot test of PLAN.md item 0: none of these
champions trained on a course.

The lab block (``LAB_RUNS``, a separate dict: the three course champions
plus the two generic-course hardening runs; ``lab`` on the command line
selects it, alone or next to ``course``): the real course
(``TERRAINS["lab"]``: cardboard, fake grass with the 10 deg ramp, the bumpy
rubber mat, 1 m each) plus 12 random lab courses from the lab block
(``evolve.LAB_COURSE_BLOCK``: section order, the per-surface friction bands,
an 8-12 deg ramp tied to the turf in every one, the mat shifted, flipped and
squeezed) from their own generator (seed 2028), 30 s each, with the lane
(surface_design.md 5.3). Without a selector the two blocks above run as
before: the seed-2026 rows and their job count do not change. ``LAB_RUNS``
also holds the four runs on ``lab`` itself; the lab and race blocks skip a
run that is absent, with a word on stderr.

The race block (``RACE_RUNS``, the same champions; ``race`` on the command
line selects it, next to the others if asked): the real course as the user
described it on 30 Oct (``TERRAINS["race"]``: the robot starts on the mat,
cardboard and grass follow) plus 12 random race courses from the race block
(``evolve.RACE_COURSE_BLOCK``: the mat first, the other two in both orders 6
and 6, the lab's bands, the turf's firm top 6-14 mm) from their own
generator (seed 2029), 30 s each, with the lane (surface_design.md S14).

A one-off analysis script, not part of the hexapod package; it only reads the
runs and writes nothing.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.evolve import (  # noqa: E402
    LAB_COURSE_BLOCK,
    RACE_COURSE_BLOCK,
    CourseRandomization,
    Randomization,
    on_own_sections,
)
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import RACE_DISTANCE, HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import TERRAINS, Terrain, course_layout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# label: (run directory, SimConfig changes)
RUNS = {
    "marathon": ("runs/marathon", {}),
    "marathon + steering only": ("runs/marathon", {"steering_gain": 2.0}),
    "marathon-robust": ("runs/marathon-robust", {}),
    "multi-short": ("runs/multi-short", {}),
    "randfric-short": ("runs/randfric-short", {}),
    "flat-short": ("runs/flat-short", {}),
    "flat-long_thigh": ("runs/flat-long_thigh", {}),
    "flat-short_wide_spine": ("runs/flat-short_wide_spine", {}),
    "flat-knee45": ("runs/flat-knee45", {}),
    "fast-k45t1s1": ("runs/fast-k45t1s1", {}),
    "fast-k45t1s1 + steering": ("runs/fast-k45t1s1", {"steering_gain": 2.0}),
    "fast-k45t1s1-robust": ("runs/fast-k45t1s1-robust", {}),
    "fast-steer": ("runs/fast-steer", {}),  # steering is part of these runs
    "fast-l": ("runs/fast-l", {}),
    "fast-xl": ("runs/fast-xl", {}),
    "fast-steer-robust": ("runs/fast-steer-robust", {}),
    "fast-l-robust": ("runs/fast-l-robust", {}),
    # The 24-brick race-body references (CMA-ES records on four floors, no
    # randomisation; race24-legs-forever is the neural-legs network).
    "race24-cpg": ("runs/race24-cpg", {}),
    "race24-legs-forever": ("runs/race24-legs-forever", {}),
}
TERRAIN_NAMES = ("linoleum", "carpet", "rugged_carpet")
DURATION = 30.0
# The course block: the champions it tests (in RUNS), its terrain name and
# the command-line word that selects it alone.
COURSE_RUNS = ("fast-l-robust", "race24-cpg", "race24-legs-forever")
COURSE_TERRAIN = "course"
COURSE_SELECTOR = "course"
# The lab block: its champions (a separate dict, so the blocks above, which
# iterate RUNS, do not grow: the course champions and the two hardening runs
# of the generic course), its terrain name and its command-line word.
LAB_RUNS = {
    **{label: RUNS[label] for label in COURSE_RUNS},
    "course-fl": ("runs/course-fl", {}),
    "course-legs": ("runs/course-legs", {}),
    # The runs on lab itself (S7, 30 Oct; main skips a run that is absent).
    "lab-legs": ("runs/lab-legs", {}),
    "lab-fl": ("runs/lab-fl", {}),
    "lab-cpg": ("runs/lab-cpg", {}),
    "lab-contact": ("runs/lab-contact", {}),
}
LAB_TERRAIN = "lab"
LAB_SELECTOR = "lab"
# The race block (surface_design.md S14): the same champions on the real course
# with the robot starting on the mat.
RACE_RUNS = LAB_RUNS
RACE_TERRAIN = "race"
RACE_SELECTOR = "race"
SELECTORS = (COURSE_SELECTOR, LAB_SELECTOR, RACE_SELECTOR)


def held_out_scenarios() -> list[Scenario]:
    rng = np.random.default_rng(2026)  # independent of every training seed
    return [
        Scenario(
            friction_scale=float(rng.uniform(0.75, 1.25)),
            servo_scale=float(rng.uniform(0.85, 1.15)),
            extra_delay=float(rng.uniform(0, 0.04)),
            extra_payload=float(rng.uniform(0, 0.25)),
            phase=float(rng.uniform(0, 1)),
            bump_seed=int(rng.integers(10, 30)),  # unseen bump layouts
        )
        for _ in range(12)
    ]


def course_scenarios() -> list[Scenario]:
    """12 random courses (section order, per-surface friction and torsional
    bands, a ramp in exactly 6) under otherwise nominal conditions: the
    default course block (``evolve.random_course``) drawn 12 at a time from
    its own generator (seed 2027), so the seed-2026 rows above are untouched."""
    randomization = Randomization(
        samples=12, friction=0, servo_strength=0, delay=0, payload=0, start_phase=False,
        bump_seeds=1, course=CourseRandomization(),
    )
    drawn = randomization.draw(np.random.default_rng(2027), 12)
    return [replace(scenario, bump_seed=None) for scenario in drawn]


def lab_scenarios() -> list[Scenario]:
    """12 random lab courses (section order, the per-surface friction and
    torsional bands, an 8-12 deg ramp tied to the turf in every one, the mat
    shifted, flipped and squeezed) under otherwise nominal conditions: the
    lab block (``evolve.LAB_COURSE_BLOCK``) drawn 12 at a time from its own
    generator (seed 2028), so the seed-2026 and seed-2027 rows are untouched."""
    randomization = Randomization(
        samples=12, friction=0, servo_strength=0, delay=0, payload=0, start_phase=False,
        bump_seeds=1, course=LAB_COURSE_BLOCK,
    )
    drawn = randomization.draw(np.random.default_rng(2028), 12)
    return [replace(scenario, bump_seed=None) for scenario in drawn]


def race_scenarios() -> list[Scenario]:
    """12 random race courses (the mat first, the other two sections in both
    orders, the lab's bands, an 8-12 deg ramp tied to the turf in every one,
    the mat shifted, flipped and squeezed, the turf's firm top 6-14 mm) under
    otherwise nominal conditions: the race block
    (``evolve.RACE_COURSE_BLOCK``) drawn 12 at a time from its own generator
    (seed 2029), so every other block's rows are untouched."""
    randomization = Randomization(
        samples=12, friction=0, servo_strength=0, delay=0, payload=0, start_phase=False,
        bump_seeds=1, course=RACE_COURSE_BLOCK,
    )
    drawn = randomization.draw(np.random.default_rng(2029), 12)
    return [replace(scenario, bump_seed=None) for scenario in drawn]


def run_present(run: str) -> bool:
    """Whether a run directory holds a champion (read-only)."""
    return (ROOT / run / "best.json").is_file()


def ramp_within_race(scenario: Scenario, terrain: Terrain | None = None) -> bool:
    """Whether the scenario puts a ramp inside the first RACE_DISTANCE metres:
    on ``terrain`` (a course) by the effective foot of ``course_layout`` (a
    ramp tied to a section follows that section's slot, surface_design.md
    3.2; the terrain's nominal ramp when the scenario sets none), without
    one by the scenario's own ``ramp_at`` as before."""
    if terrain is not None:
        ramp = course_layout(terrain, scenario).ramp
        return ramp is not None and ramp[2] < RACE_DISTANCE
    return bool(scenario.ramp_angle_deg) and scenario.ramp_at is not None and (
        scenario.ramp_at < RACE_DISTANCE
    )


def evaluate(job: tuple) -> tuple:
    label, run, sim_changes, terrain_name, scenario = job
    spec, genome = load_champion(Path(run))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    # The blocks are drawn on the presets' order; a run's reordered course gets
    # the same physical courses (the identity for every stored run so far).
    scenario = on_own_sections(scenario, terrain)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, replace(spec.sim, **sim_changes))
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, DURATION, scenario=scenario, measure_legs=True, measure_lane=True)
    # A run with a rules window (SimConfig.rules_until_m) is reported for what
    # its score judges; every other run's numbers are the whole rollout's.
    lowest = np.inf if r.judged_min_clearance is None else r.judged_min_clearance
    return (label, terrain_name, r.judged_body_too_low, lowest, abs(r.lateral),
            r.time_to_3m, r.failed, r.judged_min_leg_gap, r.lane)


def jobs_for(
    labels: set[str], *, course_only: bool = False, lab_only: bool = False,
    race_only: bool = False,
) -> list[tuple]:
    """The rollouts of the selected champions (every one when ``labels`` is
    empty): the old block (nominal + 12 held-out conditions on each of
    TERRAIN_NAMES) first, then the course block (nominal course + 12 random
    courses) for the selected COURSE_RUNS; ``course_only`` skips the old
    block. The lab block (nominal lab course + 12 random lab courses) for the
    selected LAB_RUNS comes last and only with ``lab_only`` (the ``lab``
    selector), which skips the old block too; ``course_only`` and
    ``lab_only`` together give the two course blocks. ``race_only`` (the
    ``race`` selector) likewise, after them: the nominal race course + 12
    random race courses for the selected RACE_RUNS."""
    runs = {k: v for k, v in RUNS.items() if not labels or k in labels}
    old = [] if course_only or lab_only or race_only else [
        (label, run, changes, terrain, scenario)
        for label, (run, changes) in runs.items()
        for terrain in TERRAIN_NAMES
        for scenario in [Scenario(), *held_out_scenarios()]
    ]
    course = [] if (lab_only or race_only) and not course_only else [
        (label, *runs[label], COURSE_TERRAIN, scenario)
        for label in COURSE_RUNS if label in runs
        for scenario in [Scenario(), *course_scenarios()]
    ]
    lab = [] if not lab_only else [
        (label, run, changes, LAB_TERRAIN, scenario)
        for label, (run, changes) in LAB_RUNS.items() if not labels or label in labels
        for scenario in [Scenario(), *lab_scenarios()]
    ]
    race = [] if not race_only else [
        (label, run, changes, RACE_TERRAIN, scenario)
        for label, (run, changes) in RACE_RUNS.items() if not labels or label in labels
        for scenario in [Scenario(), *race_scenarios()]
    ]
    return old + course + lab + race


def _race(held: list[tuple]) -> str:
    """The race columns of a table row: 3 m median, DNF."""
    times = [r[5] for r in held if r[5] is not None]
    return f"{(f'{np.median(times):.1f} s' if times else '-'):>10s} {len(held) - len(times):>4d}"


def _rules(held: list[tuple]) -> str:
    """The rule columns of a table row: too low, lowest cm, |lateral|, legs cm."""
    legs = [r[7] for r in held if r[7] is not None]
    return (f"{sum(r[2] > 0 for r in held):>3d} of {len(held):<2d} "
            f"{min(r[3] for r in held) * 100:>9.1f} {np.mean([r[4] for r in held]):>7.2f} m "
            f"{(f'{min(legs) * 100:.1f}' if legs else '-'):>8s}")


def _time(row: tuple | None) -> str:
    return "-" if row is None else ("DNF" if row[5] is None else f"{row[5]:.1f} s")


def _rules_window(label: str) -> float | None:
    """The run's ``SimConfig.rules_until_m``, for the note above its table."""
    run, changes = {**RUNS, **LAB_RUNS}[label]
    spec, _ = load_champion(Path(run))
    return replace(spec.sim, **changes).rules_until_m


def _print_window_note(labels: list[str]) -> None:
    """Which of these runs the rule columns judge on the rules window."""
    windows = {label: _rules_window(label) for label in labels}
    windows = {label: until for label, until in windows.items() if until is not None}
    if windows:
        print("too low, lowest cm and legs cm cover the rules window (not the whole rollout) for: "
              + ", ".join(f"{label} (up to {m:g} m)" for label, m in windows.items()))


def _print_old_block(rows: list[tuple], labels: list[str]) -> None:
    print(f"{len(rows)} rollouts of {DURATION:g} s: per champion, nominal + 12 held-out "
          f"conditions on {', '.join(TERRAIN_NAMES)}")
    print("too low = body under 2 cm at least once after the first second")
    _print_window_note(labels)
    print(f"{'champion':26s} {'floor':14s} {'3 m nominal':>11s} {'3 m median':>10s} {'DNF':>4s} "
          f"{'too low':>8s} {'lowest cm':>9s} {'|lateral|':>9s} {'legs cm':>8s}")
    for label in labels:
        for terrain in TERRAIN_NAMES:
            sel = [r for r in rows if r[0] == label and r[1] == terrain]
            nominal, held = sel[0], sel[1:]
            print(f"{label:26s} {terrain:14s} {_time(nominal):>11s} {_race(held)} {_rules(held)}")
        held_all = [r for i, r in enumerate(rows) if r[0] == label and i % 13 != 0]
        print(f"{label:26s} {'TOTAL':14s} {'':>11s} {'':>10s} {'':>4s} {_rules(held_all)}")


def _print_course_block(rows: list[tuple], labels: list[str]) -> None:
    courses = course_scenarios()
    _print_course_table(
        rows, labels, courses, TERRAINS[COURSE_TERRAIN],
        f"on the course model: per champion, the nominal course + 12 random courses "
        f"(seed 2027: section order, per-surface friction, a ramp in "
        f"{sum(map(ramp_within_race, courses))}; nothing else perturbed)",
    )


def _print_lab_block(rows: list[tuple], labels: list[str]) -> None:
    courses = lab_scenarios()
    lab = TERRAINS[LAB_TERRAIN]
    _print_course_table(
        rows, labels, courses, lab,
        f"on the real course model ({LAB_TERRAIN}): per champion, the nominal lab course + 12 "
        f"random lab courses (seed 2028: section order, per-surface friction, the 8-12 deg "
        f"ramp in the turf in {sum(ramp_within_race(s, lab) for s in courses)}, the mat "
        f"shifted and squeezed; nothing else perturbed)",
    )


def _print_race_block(rows: list[tuple], labels: list[str]) -> None:
    courses = race_scenarios()
    race = TERRAINS[RACE_TERRAIN]
    _print_course_table(
        rows, labels, courses, race,
        f"on the race course ({RACE_TERRAIN}): per champion, the nominal race course + 12 "
        f"random race courses (seed 2029: the mat first, then cardboard and turf in both "
        f"orders, per-surface friction, the 8-12 deg ramp in the turf in "
        f"{sum(ramp_within_race(s, race) for s in courses)}, the mat shifted and squeezed, "
        f"the turf's top 6-14 mm; nothing else perturbed)",
    )


def _print_course_table(
    rows: list[tuple], labels: list[str], courses: list[Scenario], terrain: Terrain, intro: str,
) -> None:
    """One block of the course tables: per champion the nominal course, then
    the 12 random ``courses`` of ``terrain`` as a whole and split by whether
    the ramp (resolved on ``terrain``: a tied one follows its section) lies
    inside the race; an empty subset is skipped."""
    print(f"\n{len(rows)} rollouts of {DURATION:g} s {intro}")
    print("ramps = random courses with a ramp inside the first 3 m; "
          "lane m = widest lane needed over the rollout (the real lane is 1.5 m)")
    _print_window_note(labels)
    print(f"{'champion':26s} {'courses':14s} {'3 m nominal':>11s} {'3 m median':>10s} {'DNF':>4s} "
          f"{'too low':>8s} {'lowest cm':>9s} {'|lateral|':>9s} {'legs cm':>8s} {'lane m':>7s} "
          f"{'ramps':>5s}")
    ramped = [ramp_within_race(s, terrain) for s in courses]
    for label in labels:
        sel = [r for r in rows if r[0] == label]
        nominal, held = sel[0], sel[1:]
        subsets = (
            ("all 12", list(zip(held, ramped))),
            ("no ramp", [(r, on) for r, on in zip(held, ramped) if not on]),
            ("ramp", [(r, on) for r, on in zip(held, ramped) if on]),
        )
        for name, pairs in subsets:
            if not pairs:
                continue
            subset = [r for r, _ in pairs]
            lanes = [r[8] for r in subset if r[8] is not None]
            print(f"{label:26s} {name:14s} {(_time(nominal) if name == 'all 12' else ''):>11s} "
                  f"{_race(subset)} {_rules(subset)} {(f'{max(lanes):.2f}' if lanes else '-'):>7s} "
                  f"{sum(on for _, on in pairs):>5d}")
        print(f"{label:26s} {'nominal lane':14s} {'':>11s} {'':>10s} {'':>4s} {'':>8s} "
              f"{'':>9s} {'':>9s} {'':>8s} {(f'{nominal[8]:.2f}' if nominal[8] else '-'):>7s}")


def main() -> int:
    os.chdir(Path(__file__).resolve().parents[1])
    # optional: labels of the champions to test, "course", "lab" and/or "race"
    words = set(sys.argv[1:])
    course_only = COURSE_SELECTOR in words
    lab_only = LAB_SELECTOR in words
    race_only = RACE_SELECTOR in words
    only = words - set(SELECTORS)
    known = set(RUNS) | (set(LAB_RUNS) if lab_only or race_only else set())
    unknown = only - known
    if unknown:
        print(f"unknown champions {sorted(unknown)}; known: {sorted(known)} "
              f"(and {COURSE_SELECTOR!r} / {LAB_SELECTOR!r} / {RACE_SELECTOR!r} for the course / "
              f"lab / race block alone; the lab and race blocks know {sorted(LAB_RUNS)})",
              file=sys.stderr)
        return 2
    jobs = jobs_for(only, course_only=course_only, lab_only=lab_only, race_only=race_only)
    # The lab and race blocks skip a run that is absent (the old blocks read
    # theirs as they always did).
    absent = sorted({job[0] for job in jobs
                     if job[3] in (LAB_TERRAIN, RACE_TERRAIN) and not run_present(job[1])})
    if absent:
        print(f"skipping absent run(s): {', '.join(absent)}", file=sys.stderr)
        jobs = [job for job in jobs
                if job[0] not in absent or job[3] not in (LAB_TERRAIN, RACE_TERRAIN)]
    if not jobs:
        blocks = [f"COURSE_RUNS {COURSE_RUNS}"] if course_only or not (lab_only or race_only) else []
        if lab_only or race_only:
            blocks.append(f"LAB_RUNS {tuple(LAB_RUNS)} (present ones)")
        print(f"none of {sorted(only)} is in {' or '.join(blocks)}", file=sys.stderr)
        return 2
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=2))

    # The old block comes first in rows, so its indices (the i % 13 stride:
    # one nominal row per floor) are those of the old script.
    old_rows = [r for r in rows if r[1] in TERRAIN_NAMES]
    course_rows = [r for r in rows if r[1] == COURSE_TERRAIN]
    lab_rows = [r for r in rows if r[1] == LAB_TERRAIN]
    race_rows = [r for r in rows if r[1] == RACE_TERRAIN]
    if old_rows:
        _print_old_block(old_rows, [k for k in RUNS if not only or k in only])
    if course_rows:
        _print_course_block(course_rows, [k for k in COURSE_RUNS if not only or k in only])
    if lab_rows:
        _print_lab_block(lab_rows, [k for k in LAB_RUNS if k in {r[0] for r in lab_rows}])
    if race_rows:
        _print_race_block(race_rows, [k for k in RACE_RUNS if k in {r[0] for r in race_rows}])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
