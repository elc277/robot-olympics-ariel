"""Does control delay matter once steering feedback is on? fast-l-robust
(steering gain 2, ARIEL servo) raced 30 s on flat + rugged_carpet with
control_delay 0 / 40 / 80 / 120 ms. Read-only."""
import sys
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.calibration import Calibration
from hexapod.report import champion_results
for delay in (0.0, 0.04, 0.08, 0.12):
    cal = Calibration(sim={"control_delay": delay}, terrain_friction={}, source=f"delay {delay}")
    res = champion_results(ROOT / "runs/fast-l-robust", ["flat", "rugged_carpet"], 30.0, cal)
    cells = []
    for f, r in res.items():
        t = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.1f}s"
        cells.append(f"{f}: 3m {t} fwd30 {r.forward:5.1f} lat {r.lateral:+.2f} yaw {r.yaw:+.2f} legs {r.min_leg_gap*100:4.1f} body {r.min_clearance*100:4.1f}")
    print(f"delay {delay*1000:4.0f} ms | " + " | ".join(cells), flush=True)
