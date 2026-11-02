"""Where each DNF of `experiments/heldout.py lab` is at 15 / 20 / 25 / 30 s, against
its ramp (course 0 = nominal, 1-12 = the random courses of seed 2028), and, per
second, the one DNF whose core ends past the ramp. Rollouts of the same champions
through the same path as heldout, each from t = 0 for its own length. Read-only on
runs/. Run from the project root:
    .venv/bin/python experiments/results/s12_softness/dnf_positions.py
Evidence for METHODOLOGY 9.15 ("every DNF but one is a stall on the ramp")."""
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import heldout as h  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402
from hexapod.terrain import TERRAINS, course_layout  # noqa: E402

LAB = TERRAINS["lab"]
COURSES = [Scenario(), *h.lab_scenarios()]


def roll(job: tuple) -> tuple:
    label, course, seconds = job
    run, changes = h.LAB_RUNS[label]
    spec, genome = load_champion(ROOT / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "lab"), replace(spec.sim, **changes))
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, seconds, scenario=COURSES[course], measure_legs=True, measure_lane=True)
    return job, r.forward, r.lane, r.time_to_3m, r.failed


def main() -> int:
    with ProcessPoolExecutor(max_workers=3) as pool:
        full = list(pool.map(roll, [(label, c, 30) for label in h.LAB_RUNS for c in range(len(COURSES))]))
        dnf = [row for row in full if row[3] is None]
        earlier = {row[0]: row[1] for row in pool.map(
            roll, [(job[0], job[1], s) for job, *_ in dnf for s in (15, 20, 25)])}
        print(f"{len(dnf)} DNF of {len(full)} rollouts; forward (m) of the core at 15 / 20 / 25 / 30 s")
        past = []
        for (label, course, _), forward, lane, _, failed in dnf:
            angle, run, foot = course_layout(LAB, COURSES[course]).ramp
            end = foot + 2 * run
            where = ("PAST THE RAMP" if forward > end else "on the ramp" if forward >= foot
                     else f"{foot - forward:.2f} m before the foot")
            if forward > end:
                past.append((label, course, end))
            times = " / ".join(f"{earlier[(label, course, s)]:.2f}" for s in (15, 20, 25))
            print(f"{label} c{course} ramp {angle:.1f} deg foot {foot:.2f} crest {foot + run:.2f} end {end:.2f}"
                  f" | {times} / {forward:.2f} | lane {lane:.2f} failed {failed} | {where}")
        for label, course, end in past:
            seconds = range(15, 31)
            rows = list(pool.map(roll, [(label, course, s) for s in seconds]))
            print(f"\n{label} c{course}, per second (ramp ends {end:.2f} m):")
            print("  " + "  ".join(f"{row[0][2]}s {row[1]:.2f}" for row in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
