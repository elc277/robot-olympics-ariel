"""Race geared-evolved grid runs under the datasheet model with and without the
missing gearbox keys, to see whether the broken summary cells move."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.calibration import Calibration, load_calibration
from hexapod.report import champion_results
from hexapod.replay import RACE_SECONDS

ROOT = Path("/Users/user/Desktop/Research Robotics")
FLOORS = ["linoleum", "carpet", "rugged_carpet"]
ds_file = load_calibration(ROOT / "experiments/datasheet_servo.json")
ds_fixed = Calibration(sim={**ds_file.sim, "servo_armature": 0.0, "servo_frictionloss": 0.0},
                       terrain_friction={}, source="datasheet+zero gearbox")
geared = load_calibration(ROOT / "experiments/geared_servo.json")
out = {}
for run in sys.argv[1:]:
    path = ROOT / "runs" / run
    out[run] = {}
    for label, cal in [("datasheet_as_is", ds_file), ("datasheet_fixed", ds_fixed), ("geared", geared)]:
        t0 = time.time()
        res = champion_results(path, FLOORS, RACE_SECONDS, cal)
        row = {f: (None if r.time_to_3m is None else round(r.time_to_3m, 2)) for f, r in res.items()}
        row["min_leg_gap_cm"] = round(min(r.min_leg_gap for r in res.values() if r.min_leg_gap is not None) * 100, 2)
        row["min_clear_cm"] = round(min(r.min_clearance for r in res.values()) * 100, 2)
        row["failed"] = [f for f, r in res.items() if r.failed]
        row["secs"] = round(time.time() - t0, 1)
        out[run][label] = row
        print(run, label, row, flush=True)
Path(__file__).with_name("rerace.json").write_text(json.dumps(out, indent=1))
