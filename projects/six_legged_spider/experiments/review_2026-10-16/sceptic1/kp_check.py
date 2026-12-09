import sys
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.calibration import Calibration
from hexapod.report import champion_results
RUN = ROOT / "runs/speed-geared-knee45-thigh2-spine2"
BASE = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32, "servo_armature": 0.005,
        "servo_frictionloss": 0.1, "max_joint_speed": 5.817764173314432, "control_delay": 0.0, "payload_mass": 0.0}
for name, ch in {"kp 4": {"servo_kp": 4.0}, "kp 2": {"servo_kp": 2.0}, "stall 1.2": {"servo_torque_limit": 1.2}, "speed 5.2": {"max_joint_speed": 5.2}}.items():
    res = champion_results(RUN, ["flat", "linoleum"], 30.0, Calibration(sim={**BASE, **ch}, terrain_friction={}, source=name))
    print(name, " | ".join(f"{f}: t3m={r.time_to_3m} legs={None if r.min_leg_gap is None else round(r.min_leg_gap*100,1)}cm body={round(r.min_clearance*100,1)}cm low={r.body_too_low} legsclose={r.legs_too_close} fail={r.failed}" for f, r in res.items()), flush=True)
