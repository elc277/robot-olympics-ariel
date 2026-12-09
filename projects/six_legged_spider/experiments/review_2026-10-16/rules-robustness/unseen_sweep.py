"""Unseen floors: rugged relief / feature size and flat friction never used in
training or in experiments/heldout.py. Nominal conditions, 30 s. Read-only."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

RUNS = ["fast-l-robust", "race24-legs-forever", "race24-contact-seeded-forever"]
CASES = (
    [("rugged_carpet", {"relief": r}) for r in (0.02, 0.03, 0.05, 0.07)]
    + [("rugged_carpet", {"relief": 0.03, "feature_size": f}) for f in (0.2, 0.8)]
    + [("flat", {"friction": f}) for f in (0.2, 0.3, 1.5)]
)


def run(job):
    name, terrain_name, changes = job
    spec, genome = load_champion(ROOT / "runs" / name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = replace(terrain_for(spec, terrain_name), **changes)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, 30.0, measure_legs=True)
    return (name, terrain_name, changes, r)


def main():
    jobs = [(n, t, c) for n in RUNS for t, c in CASES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, jobs))
    print(f"{'run':30s} {'floor':13s} {'change':34s} {'3 m':>6s} {'fwd30':>6s} {'lat30':>6s} "
          f"{'yaw30':>6s} {'minLeg':>6s} {'%<1cm':>5s} {'minClr':>6s} {'%<2cm':>5s} fail")
    for name, terrain_name, changes, r in rows:
        print(f"{name:30s} {terrain_name:13s} {str(changes):34s} "
              f"{('-' if r.time_to_3m is None else f'{r.time_to_3m:.1f}'):>6s} "
              f"{r.forward:6.2f} {r.lateral:+6.2f} {r.yaw * 57.3:+6.1f} "
              f"{(r.min_leg_gap or 0) * 100:6.2f} {100 * r.legs_too_close:5.1f} "
              f"{r.min_clearance * 100:6.2f} {100 * r.body_too_low:5.1f} "
              f"{'FAILED' if r.failed else ''}")


if __name__ == "__main__":
    main()
