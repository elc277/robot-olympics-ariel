"""Re-run experiments/heldout.py for one champion with 2 workers (read-only check).

Usage: python heldout_one.py <label> [workers]
Prints the same per-floor rows as heldout.py plus the spread of the 3 m times
and the min-clearance / leg-gap values across the 12 held-out scenarios.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = "/Users/user/Desktop/Research Robotics"
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402

from experiments import heldout as h  # noqa: E402
from hexapod.simulation import Scenario  # noqa: E402


def main() -> int:
    label = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    run, changes = h.RUNS[label]
    jobs = [
        (label, run, changes, terrain, scenario)
        for terrain in h.TERRAIN_NAMES
        for scenario in [Scenario(), *h.held_out_scenarios()]
    ]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(h.evaluate, jobs, chunksize=2))
    dt = time.time() - t0
    print(f"{len(jobs)} rollouts of {h.DURATION:g} s in {dt:.0f} s with {workers} workers "
          f"({dt / len(jobs) * workers:.1f} s per rollout per worker)")
    for terrain in h.TERRAIN_NAMES:
        sel = [r for r in rows if r[1] == terrain]
        nominal, held = sel[0], sel[1:]
        times = [r[5] for r in held if r[5] is not None]
        too_low = sum(r[2] > 0 for r in held)
        print(f"{label:16s} {terrain:14s} nominal {nominal[5]:.1f} s  median {np.median(times):.1f} s "
              f"mean {np.mean(times):.2f} sd {np.std(times):.2f} min {min(times):.1f} max {max(times):.1f}  "
              f"DNF {len(held) - len(times)}  too low {too_low} of {len(held)}  "
              f"lowest {min(r[3] for r in held) * 100:.1f} cm  legs {min(r[7] for r in held) * 100:.1f} cm")
    held_all = [r for i, r in enumerate(rows) if i % 13 != 0]
    print(f"TOTAL too low {sum(r[2] > 0 for r in held_all)} of {len(held_all)}, "
          f"lowest {min(r[3] for r in held_all) * 100:.1f} cm, legs {min(r[7] for r in held_all) * 100:.1f} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
