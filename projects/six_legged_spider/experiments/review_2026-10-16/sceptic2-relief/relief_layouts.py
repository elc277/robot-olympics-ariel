"""Sceptic check: does the 5 cm relief result hold across bump layouts? Read-only, 30 s, nominal."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

JOBS = []
for name in ("fast-l-robust", "race24-legs-forever", "race24-contact-seeded-forever"):
    for relief in (0.04, 0.05):
        for seed in (10, 11):
            JOBS.append((name, relief, seed))
for seed in (10, 11):
    JOBS.append(("fast-l-robust", 0.07, seed))

def run(job):
    name, relief, seed = job
    spec, genome = load_champion(ROOT / "runs" / name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = replace(terrain_for(spec, "rugged_carpet"), relief=relief, seed=seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, 30.0, measure_legs=True)
    return (name, relief, seed, r)

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, JOBS))
    print(f"{'run':30s} {'relief':>6s} {'seed':>4s} {'3 m':>6s} {'fwd30':>6s} {'minLeg':>6s} {'%<1cm':>5s} {'minClr':>6s} {'%<2cm':>5s} fail")
    for name, relief, seed, r in rows:
        print(f"{name:30s} {relief:6.2f} {seed:4d} {('-' if r.time_to_3m is None else f'{r.time_to_3m:.1f}'):>6s} "
              f"{r.forward:6.2f} {(r.min_leg_gap or 0)*100:6.2f} {100*r.legs_too_close:5.1f} "
              f"{r.min_clearance*100:6.2f} {100*r.body_too_low:5.1f} {'FAILED' if r.failed else ''}")
