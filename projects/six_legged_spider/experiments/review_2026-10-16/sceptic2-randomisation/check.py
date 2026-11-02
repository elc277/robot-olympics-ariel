"""Read-only checks for the speed/torque/gyro randomisation proposal."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
from hexapod.calibration import Calibration
from hexapod.report import champion_results
from hexapod.evolve import Randomization

# 1. RNG order: does Randomization().draw(default_rng([seed, 2]), 3) reproduce fast-l-robust's validation set?
best = json.load(open(ROOT / "runs/fast-l-robust/best.json"))
cfg = json.load(open(ROOT / "runs/fast-l-robust/config.json"))
rnd = Randomization(**cfg["evolution"]["randomization"])
drawn = rnd.draw(np.random.default_rng([cfg["evolution"]["seed"], 2]), rnd.samples)
same = all(d.to_dict() == v for d, v in zip(drawn, best["validation_scenarios"][1:]))
print("validation set reproduced bit-exactly from seed:", same)

V = 5.817764173314432
STIFF_BASE = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
              "servo_armature": 0.005, "servo_frictionloss": 0.1, "max_joint_speed": V}
JOBS = [
    ("stiff nominal", "runs/speed-geared-knee45-thigh2-spine2", STIFF_BASE),
    ("stiff speed 4.5", "runs/speed-geared-knee45-thigh2-spine2", {**STIFF_BASE, "max_joint_speed": 4.5}),
    ("stiff servo_scale 0.85 (kp,kv,torque)", "runs/speed-geared-knee45-thigh2-spine2",
     {**STIFF_BASE, "servo_kp": 13.0*0.85, "servo_kv": 0.23*0.85, "servo_torque_limit": 1.32*0.85}),
    ("stiff torque only 0.85", "runs/speed-geared-knee45-thigh2-spine2", {**STIFF_BASE, "servo_torque_limit": 1.32*0.85}),
    ("fast-l-robust nominal", "runs/fast-l-robust", {}),
    ("fast-l-robust speed x0.85", "runs/fast-l-robust", {"max_joint_speed": 0.85*V}),
    ("fast-l-robust speed x1.15", "runs/fast-l-robust", {"max_joint_speed": 1.15*V}),
    ("fast-l (parent, unhardened) nominal", "runs/fast-l", {}),
]
FLOORS = ["flat", "linoleum"]
def run(job):
    name, rd, change = job
    cal = Calibration(sim=change, terrain_friction={}, source=name) if change else None
    res = champion_results(ROOT / rd, FLOORS, 15.0, cal)
    rows = []
    for f in FLOORS:
        r = res[f]
        rows.append({"case": name, "floor": f, "t3m": r.time_to_3m, "forward": r.forward,
                     "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance,
                     "lateral": r.lateral, "low": r.body_too_low, "legs": r.legs_too_close,
                     "fitness": r.fitness, "failed": r.failed})
    return rows
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for rows in p.imap(run, JOBS):
            for r in rows:
                t = "DNF" if r["t3m"] is None else f"{r['t3m']:.2f}s"
                flag = ("FAIL " if r["failed"] else "") + ("LEGS " if r["legs"] else "") + ("LOW" if r["low"] else "")
                print(f"{r['case']:38s} {r['floor']:9s} 3m {t:>7s} fwd15 {r['forward']:6.2f} legs {100*(r['min_leg_gap'] or 0):4.1f}cm body {100*r['min_clearance']:4.1f}cm fit {r['fitness']:6.2f} {flag}", flush=True)
            out += rows
    (OUT / "check.json").write_text(json.dumps(out, indent=1))
