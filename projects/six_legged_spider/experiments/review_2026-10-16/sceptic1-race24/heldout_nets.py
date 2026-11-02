"""experiments/heldout.py protocol (seed 2026, 12 scenarios x 3 floors, 30 s) on the race24 nets, 2 workers."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import heldout  # noqa: E402
from hexapod.simulation import Scenario  # noqa: E402

RUNS = {
    "race24-legs-forever": ("runs/race24-legs-forever", {}),
    "race24-contact-seeded-forever": ("runs/race24-contact-seeded-forever", {}),
    "race24-cpg": ("runs/race24-cpg", {}),
}
if len(sys.argv) > 1:
    RUNS = {k: v for k, v in RUNS.items() if k in sys.argv[1:]}


def main() -> None:
    os.chdir(ROOT)
    jobs = [
        (label, run, changes, terrain, scenario)
        for label, (run, changes) in RUNS.items()
        for terrain in heldout.TERRAIN_NAMES
        for scenario in [Scenario(), *heldout.held_out_scenarios()]
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(heldout.evaluate, jobs, chunksize=2))
    print(f"{'champion':30s} {'floor':14s} {'3m nominal':>10s} {'3m median':>9s} {'3m max':>7s} {'DNF':>4s} "
          f"{'too low':>8s} {'lowest cm':>9s} {'|lateral|':>9s} {'legs cm':>8s} {'legs<0':>6s} {'legs<1cm':>8s}")
    for label in RUNS:
        for terrain in [*heldout.TERRAIN_NAMES, "TOTAL"]:
            sel = [r for i, r in enumerate(rows) if r[0] == label and (terrain == "TOTAL" and i % 13 != 0 or r[1] == terrain)]
            if terrain != "TOTAL":
                nominal, held = sel[0], sel[1:]
            else:
                nominal, held = None, sel
            times = [r[5] for r in held if r[5] is not None]
            gaps = [r[7] for r in held if r[7] is not None]
            print(f"{label:30s} {terrain:14s} "
                  f"{(f'{nominal[5]:.1f} s' if nominal and nominal[5] else '-'):>10s} "
                  f"{(f'{np.median(times):.1f} s' if times else '-'):>9s} "
                  f"{(f'{max(times):.1f} s' if times else '-'):>7s} "
                  f"{len(held) - len(times):>4d} {sum(r[2] > 0 for r in held):>3d} of {len(held):<2d} "
                  f"{min(r[3] for r in held) * 100:>9.1f} {np.mean([r[4] for r in held]):>7.2f} m "
                  f"{min(gaps) * 100:>8.1f} {sum(g <= 0 for g in gaps):>6d} {sum(g < 0.01 for g in gaps):>8d}")


if __name__ == "__main__":
    main()
