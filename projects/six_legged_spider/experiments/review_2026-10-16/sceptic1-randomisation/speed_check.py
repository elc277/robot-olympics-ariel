"""Read-only: does max_joint_speed matter for (A) the ARIEL-servo race controller
and (B) where does the stiff gait's speed cliff start? 15 s rollouts."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
from hexapod.calibration import Calibration
from hexapod.report import champion_results

V = 5.817764173314432
ARIEL = ROOT / "runs/fast-l-robust"
STIFF = ROOT / "runs/speed-geared-knee45-thigh2-spine2"
BASE = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
        "servo_armature": 0.005, "servo_frictionloss": 0.1, "max_joint_speed": V}
def sag(s):  # supply-voltage sag: stall torque, no-load speed and kp scale together, kv (back-EMF) does not
    return {"servo_torque_limit": 1.32*s, "max_joint_speed": V*s, "servo_kp": 13.0*s}
JOBS = [
  ("A ariel nominal", ARIEL, {"max_joint_speed": V}),
  ("A ariel speed x0.75", ARIEL, {"max_joint_speed": 0.75*V}),
  ("A ariel speed x1.25", ARIEL, {"max_joint_speed": 1.25*V}),
  ("A ariel unlimited", ARIEL, {"max_joint_speed": None}),
  ("B stiff nominal", STIFF, {}),
  ("B stiff speed x0.95", STIFF, {"max_joint_speed": 0.95*V}),
  ("B stiff speed x0.90", STIFF, {"max_joint_speed": 0.90*V}),
  ("B stiff speed x0.85", STIFF, {"max_joint_speed": 0.85*V}),
  ("B stiff speed x0.80", STIFF, {"max_joint_speed": 0.80*V}),
  ("B stiff sag x0.90", STIFF, sag(0.9)),
  ("B stiff sag x0.85", STIFF, sag(0.85)),
  ("B stiff sag x0.80", STIFF, sag(0.8)),
]
FLOORS = ["flat", "linoleum"]
def run(job):
    name, rd, change = job
    base = {} if rd == ARIEL else BASE
    cal = Calibration(sim={**base, **change}, terrain_friction={}, source=name)
    t0 = time.time()
    res = champion_results(rd, FLOORS, 15.0, cal)
    rows = []
    for f in FLOORS:
        r = res[f]
        rows.append({"case": name, "floor": f, "t3m": r.time_to_3m, "forward": r.forward,
                     "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance,
                     "lateral": r.lateral, "failed": r.failed, "low": r.body_too_low,
                     "legs": r.legs_too_close, "fitness": r.fitness, "wall": time.time()-t0})
    return rows
if __name__ == "__main__":
    out = []
    with Pool(2) as p:
        for rows in p.imap(run, JOBS):
            for r in rows:
                t = "DNF" if r["t3m"] is None else f"{r['t3m']:.2f}s"
                flag = ("FAIL " if r["failed"] else "") + ("LEGS " if r["legs"] else "") + ("LOW" if r["low"] else "")
                print(f"{r['case']:22s} {r['floor']:9s} 3m {t:>7s} fwd15 {r['forward']:6.2f} legs {100*(r['min_leg_gap'] or 0):4.1f}cm body {100*r['min_clearance']:4.1f}cm lat {r['lateral']:+5.2f} fit {r['fitness']:6.2f} {flag} ({r['wall']:.0f}s)", flush=True)
            out += rows
    (OUT / "speed_check.json").write_text(json.dumps(out, indent=1))
