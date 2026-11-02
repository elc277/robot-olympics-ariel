import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "experiments")); os.chdir(PROJECT)
import numpy as np
from hexapod.simulation import Scenario
import heldout

if __name__ == "__main__":
    changes = {"max_joint_speed": None} if sys.argv[1] == "noslew" else {}
    jobs = [("fast-l-robust", "runs/fast-l-robust", changes, t, s)
            for t in heldout.TERRAIN_NAMES for s in [Scenario(), *heldout.held_out_scenarios()]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(heldout.evaluate, jobs, chunksize=2))
    print(sys.argv[1], len(jobs), "rollouts of", heldout.DURATION, "s")
    held_all = []
    for t in heldout.TERRAIN_NAMES:
        sel = [r for r in rows if r[1] == t]; nominal, held = sel[0], sel[1:]; held_all += held
        times = [r[5] for r in held if r[5] is not None]
        print(f"{t:14s} nominal {nominal[5]} s  median {np.median(times):.2f} s  DNF {len(held)-len(times)}  "
              f"too_low {sum(r[2] > 0 for r in held)} of {len(held)}  lowest {min(r[3] for r in held)*100:.2f} cm  "
              f"|lat| {np.mean([r[4] for r in held]):.2f} m  legs min {min(r[7] for r in held if r[7] is not None)*100:.2f} cm  "
              f"failed {sum(r[6] for r in held)}  times {sorted(round(x,1) for x in times)}")
    print(f"TOTAL too_low {sum(r[2] > 0 for r in held_all)} of {len(held_all)}, lowest {min(r[3] for r in held_all)*100:.2f} cm, "
          f"legs min {min(r[7] for r in held_all if r[7] is not None)*100:.2f} cm, DNF {sum(r[5] is None for r in held_all)}")
