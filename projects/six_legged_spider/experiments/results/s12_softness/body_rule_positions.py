"""Read-only (S8 review, 30 Oct): where each champion goes under the 2 cm body
rule on the lab block of experiments/heldout.py (nominal = c0, random courses
c1-c12 = rows 0-11 of heldout_lab_rows.log; 30 s, same scenarios).

    .venv/bin/python experiments/results/s12_softness/body_rule_positions.py [label]

Wraps sim.body_clearance on the instance (reads state, changes no physics; the
minimum printed must equal RolloutResult.min_clearance). For every step after
the stand-up second: the gap the rule reads, the region of the body's lowest
point (ramp, mat = inside a bump window, other), and "flat" = the same step
measured to the flat floor without the plane through the bump tops. "before" =
up to the 3 m crossing."""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments")); os.chdir(ROOT)
import heldout as h
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
from hexapod.terrain import TERRAINS, course_floor_height, course_layout

LAB = TERRAINS["lab"]
RULE = 0.02
SCENARIOS = [Scenario(), *h.lab_scenarios()]
LABEL = sys.argv[1] if len(sys.argv) > 1 else "course-legs"
run, changes = h.LAB_RUNS[LABEL]
spec, genome = load_champion(Path(run))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
print(f"{LABEL}: steps under 2 cm after the stand-up second, by the region of the body's lowest point")
kinds = []
for i, scenario in enumerate(SCENARIOS):
    sim = HexapodSim(spec.morphology, terrain_for(spec, "lab"), replace(spec.sim, **changes))
    rows = []

    def clearance(original=sim.body_clearance, sim=sim, rows=rows):
        value = original()
        layout = sim._course_layout
        xpos, xmat = sim.data.geom_xpos, sim.data.geom_xmat
        points = np.concatenate([xpos[g] + local @ xmat[g].reshape(3, 3).T for g, local in sim._body_points])
        reading = points[:, 2] - course_floor_height(layout, points[:, :2])
        flat = points[:, 2] - course_floor_height(replace(layout, bump_windows=()), points[:, :2])
        k = int(np.argmin(reading))
        x, y = points[k, 0], points[k, 1]
        region = "other"
        if layout.ramp is not None:
            _, run_m, at = layout.ramp
            if at <= y <= at + 2 * run_m + layout.ramp_top:
                region = "ramp"
        if (region == "other" and layout.bump_windows and abs(x - layout.bump_x[0]) <= layout.bump_x[1]
                and any(start <= y < end for start, end in layout.bump_windows)):
            region = "mat"
        rows.append((value, float(flat.min()), float(sim.data.xpos[sim.core_body][1]), region, sim.data.time))
        return value

    sim.body_clearance = clearance
    result = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0,
                         scenario=scenario, measure_legs=True, measure_lane=True)
    gap = np.array([row[0] for row in rows])
    flat = np.array([row[1] for row in rows])
    core = np.array([row[2] for row in rows])
    region = np.array([row[3] for row in rows])
    time = np.array([row[4] for row in rows])
    assert abs(gap.min() - result.min_clearance) < 1e-12
    low = gap < RULE
    t3 = result.time_to_3m
    before = time <= (t3 if t3 is not None else np.inf)
    count = {k: int((region[low] == k).sum()) for k in ("ramp", "mat", "other")}
    at = int(np.argmin(gap))
    layout = course_layout(LAB, scenario)
    ramp = f"ramp {layout.ramp[0]:.1f} deg foot {layout.ramp[2]:.2f} m" if layout.ramp else "no ramp"
    print(f"c{i:<2d} 3 m {'%.1f' % t3 if t3 else 'DNF':>5} | lowest {gap.min() * 100:+.2f} cm at {time[at]:.1f} s, core y {core[at]:.2f}, {region[at]:5}"
          f" | flat {flat.min() * 100:+.2f} | low {int(low.sum())}/{low.size} {count} flat-low {int((flat < RULE).sum())}"
          f" | before 3 m: low {int((low & before).sum())}/{int(before.sum())} | {ramp}", flush=True)
    if i and low.any():
        kinds.append((i, "ramp" if count["ramp"] else "mat only" if count["mat"] and not count["other"] else "other"))
total = len(kinds)
for kind in ("mat only", "ramp", "other"):
    picked = [f"c{i}" for i, k in kinds if k == kind]
    print(f"{len(picked)} of the {total}: {kind} ({' '.join(picked)})")
