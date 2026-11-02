"""Transfer matrix for the current champions: evolved under ARIEL's servo,
raced (30 s, flat + linoleum) under ARIEL / datasheet / geared with ALL five
servo keys set explicitly (so no key leaks through from the run's own config).
Also the robot's mass and static servo torque at the champion's standing pose.
Read-only."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent

from hexapod.calibration import Calibration  # noqa: E402
from hexapod.controller import encoding_for  # noqa: E402
from hexapod.morphology import NUM_JOINTS, joint_names  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.report import champion_results  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

FULL = {
    "ariel": {"servo_kp": 1.0, "servo_kv": 1.0, "servo_torque_limit": None,
              "servo_armature": 0.0, "servo_frictionloss": 0.0},
    "datasheet": {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
                  "servo_armature": 0.0, "servo_frictionloss": 0.0},
    "geared": {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
               "servo_armature": 0.005, "servo_frictionloss": 0.1},
    # a plausible "weak battery" variant: half the stall torque, 70% speed
    "weak": {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 0.66,
             "servo_armature": 0.005, "servo_frictionloss": 0.1, "max_joint_speed": 4.0},
}
RUNS = ["fast-l-robust", "race24-cpg", "race24-legs-forever", "race24-contact-seeded-forever"]
FLOORS = ["flat", "linoleum"]


def mass_report(run: str) -> None:
    spec, genome = load_champion(ROOT / "runs" / run)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), spec.sim)
    m = sim.model
    total = float(m.body_mass[1:].sum())  # body 0 = world
    names = [m.body(i).name for i in range(m.nbody)]
    hinge_mass = sum(float(m.body_mass[i]) for i, n in enumerate(names) if "hip" in n or "knee" in n)
    brick_mass = sum(float(m.body_mass[i]) for i, n in enumerate(names) if "brick" in n)
    print(f"{run}: total model mass {total:.2f} kg (core {m.body_mass[sim.core_body]:.2f}, "
          f"hinges {hinge_mass:.2f}, bricks {brick_mass:.2f}); nbody {m.nbody}")
    # static torque at the champion's offset pose after settling 3 s
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    offset = params.offset.reshape(NUM_JOINTS)
    mujoco.mj_resetData(m, sim.data)
    for _ in range(round(3 / sim.control_dt)):
        sim._advance([(offset, sim.substeps)])
    f = sim.data.actuator_force[sim._actuators]
    adr = [m.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
    q = sim.servo_signs * sim.data.qpos[adr]
    print("  standing pose: commanded / reached (rad), holding torque (N m):")
    for j, n in enumerate(joint_names()):
        print(f"    {n:8s} {offset[j]:+.2f} / {q[j]:+.2f}   {f[j]:+.2f}")
    print(f"  core height {sim.data.xpos[sim.core_body][2]:.3f} m, clearance {sim.body_clearance()*100:.1f} cm")


def main() -> None:
    for run in RUNS[:1]:
        mass_report(run)
    rows = []
    print(f"\n{'run':32s} {'raced under':11s} " + " ".join(f"{f:>26s}" for f in FLOORS))
    for run in RUNS:
        for name, sim_keys in FULL.items():
            cal = Calibration(sim=sim_keys, terrain_friction={}, source=name)
            res = champion_results(ROOT / "runs" / run, FLOORS, 30.0, cal)
            cells = []
            for f in FLOORS:
                r = res[f]
                t = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.1f}s"
                legs = "-" if r.min_leg_gap is None else f"{r.min_leg_gap*100:.1f}"
                flag = ("FAIL" if r.failed else "") + (" LEGS" if r.legs_too_close else "") + (" LOW" if r.body_too_low else "")
                cells.append(f"{t:>6s} legs{legs:>5s} body{r.min_clearance*100:5.1f} {flag:9s}")
                rows.append({"run": run, "servo": name, "floor": f, "t3m": r.time_to_3m,
                             "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance,
                             "lateral": r.lateral, "yaw": r.yaw, "failed": r.failed,
                             "fitness_30s": r.fitness})
            print(f"{run:32s} {name:11s} " + " ".join(cells), flush=True)
    (OUT / "transfer_matrix.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
