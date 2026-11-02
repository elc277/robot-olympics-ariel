import os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT)); sys.path.insert(0, str(PROJECT / "experiments")); os.chdir(PROJECT)
import numpy as np
from hexapod.simulation import Scenario
import heldout

if __name__ == "__main__":
    scen = [Scenario(), *heldout.held_out_scenarios()]
    for variant, changes in [("baseline", {}), ("noslew", {"max_joint_speed": None})]:
        jobs = [("fast-l-robust", "runs/fast-l-robust", changes, t, s) for t in heldout.TERRAIN_NAMES for s in scen]
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(heldout.evaluate, jobs, chunksize=2))
        print(f"== {variant}: rows with legs < 1.2 cm or body too low (scenario fields: friction_scale, servo_scale, extra_delay, extra_payload, phase)")
        held = []
        for (label, run, ch, t, s), r in zip(jobs, rows):
            i = scen.index(s)
            if i > 0: held.append(r)
            if (r[7] is not None and r[7] < 0.012) or r[2] > 0:
                print(f"  {t:14s} scen#{i:2d} fs={s.friction_scale:.2f} ss={s.servo_scale:.2f} dl={s.extra_delay:.3f} pl={s.extra_payload:.2f} ph={s.phase:.2f}  "
                      f"legs {r[7]*100:.2f} cm  too_low {r[2]:.4f}  lowest {r[3]*100:.2f} cm  3m {r[5]} s")
        print(f"  TOTAL held-out: too_low {sum(r[2] > 0 for r in held)} of {len(held)}, lowest {min(r[3] for r in held)*100:.2f} cm, legs min {min(r[7] for r in held)*100:.2f} cm, "
              f"median 3 m lin/car/rug {[round(float(np.median([r[5] for r in rows[k*13+1:(k+1)*13] if r[5] is not None])),2) for k in range(3)]}")
