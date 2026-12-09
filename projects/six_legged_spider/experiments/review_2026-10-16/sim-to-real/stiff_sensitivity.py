"""How precisely must the servo be measured? Take the 24-brick race body's
gait evolved under the geared stiff servo (runs/speed-geared-knee45-thigh2-spine2)
and race it (30 s, flat + linoleum) with one servo/plant parameter changed at
a time. Read-only."""
import json
import sys
from pathlib import Path

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

from hexapod.calibration import Calibration  # noqa: E402
from hexapod.report import champion_results  # noqa: E402

RUN = ROOT / "runs/speed-geared-knee45-thigh2-spine2"
BASE = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
        "servo_armature": 0.005, "servo_frictionloss": 0.1, "max_joint_speed": 5.817764173314432,
        "control_delay": 0.0, "payload_mass": 0.0}
CASES = {
    "baseline (as evolved)": {},
    "stall 1.0 N m": {"servo_torque_limit": 1.0},
    "stall 0.8 N m": {"servo_torque_limit": 0.8},
    "stall 0.66 N m": {"servo_torque_limit": 0.66},
    "no-load speed 4.5 rad/s": {"max_joint_speed": 4.5},
    "no-load speed 3.5 rad/s": {"max_joint_speed": 3.5},
    "stall 1.0 + speed 4.5": {"servo_torque_limit": 1.0, "max_joint_speed": 4.5},
    "delay 20 ms": {"control_delay": 0.02},
    "delay 40 ms": {"control_delay": 0.04},
    "delay 60 ms": {"control_delay": 0.06},
    "kp 8 (kv 0.23)": {"servo_kp": 8.0},
    "kp 20 (kv 0.23)": {"servo_kp": 20.0},
    "kv 0.5": {"servo_kv": 0.5},
    "armature 0.01": {"servo_armature": 0.01},
    "frictionloss 0.2 N m": {"servo_frictionloss": 0.2},
    "payload 0.3 kg": {"payload_mass": 0.3},
    "payload 0.6 kg": {"payload_mass": 0.6},
}
FLOORS = ["flat", "linoleum"]


def main() -> None:
    rows = []
    print(f"{'case':28s} " + " ".join(f"{f:>34s}" for f in FLOORS))
    for name, change in CASES.items():
        cal = Calibration(sim={**BASE, **change}, terrain_friction={}, source=name)
        res = champion_results(RUN, FLOORS, 30.0, cal)
        cells = []
        for f in FLOORS:
            r = res[f]
            t = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.1f}s"
            legs = "-" if r.min_leg_gap is None else f"{r.min_leg_gap*100:.1f}"
            flag = ("FAIL " if r.failed else "") + ("LEGS " if r.legs_too_close else "") + ("LOW" if r.body_too_low else "")
            cells.append(f"{t:>6s} legs{legs:>5s} body{r.min_clearance*100:5.1f} lat{abs(r.lateral):4.2f} {flag:9s}")
            rows.append({"case": name, "floor": f, "t3m": r.time_to_3m, "min_leg_gap": r.min_leg_gap,
                         "min_clearance": r.min_clearance, "lateral": r.lateral, "failed": r.failed,
                         "forward_30s": r.forward})
        print(f"{name:28s} " + " ".join(cells), flush=True)
    (OUT / "stiff_sensitivity.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
