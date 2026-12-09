import sys, time
from pathlib import Path
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.calibration import Calibration, load_calibration
from hexapod.report import champion_results
ROOT = Path("/Users/user/Desktop/Research Robotics")
leaky = load_calibration(ROOT / "experiments/datasheet_servo.json")
fixed = Calibration(sim={**leaky.sim, "servo_armature": 0.0, "servo_frictionloss": 0.0},
                    terrain_friction={}, source="datasheet + explicit zero gearbox")
floors = ["linoleum", "carpet", "rugged_carpet"]
for run in sys.argv[1:]:
    for label, cal in [("leaky-datasheet", leaky), ("fixed-datasheet", fixed)]:
        t0 = time.time()
        res = champion_results(ROOT / "runs" / run, floors, 30.0, cal)
        gaps = [r.min_leg_gap for r in res.values() if r.min_leg_gap is not None and not r.failed]
        clr = [r.min_clearance for r in res.values() if not r.failed]
        print(f"{run} {label:16s} 3m: " + " / ".join(f"{res[f].time_to_3m:.2f}" if res[f].time_to_3m else "DNF" for f in floors)
              + f"  legs {min(gaps)*100:.1f} cm" if gaps else "  legs n/a",
              f"body {min(clr)*100:.1f} cm" if clr else "body n/a",
              "failed:", [f for f in floors if res[f].failed], f"({time.time()-t0:.0f}s)", flush=True)
