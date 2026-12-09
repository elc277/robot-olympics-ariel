import sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for
from hexapod.morphology import NUM_JOINTS, joint_names
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import ROBOT_PREFIX, HexapodSim
for run in ["fast-l-robust", "speed-geared-knee45-thigh2-spine2"]:
    spec, genome = load_champion(ROOT / "runs" / run)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), spec.sim)
    m = sim.model
    names = [m.body(i).name for i in range(m.nbody)]
    total = float(m.body_mass[1:].sum())
    hinge = sum(float(m.body_mass[i]) for i, n in enumerate(names) if "hip" in n or "knee" in n)
    brick = sum(float(m.body_mass[i]) for i, n in enumerate(names) if "brick" in n)
    print(f"{run}: total {total:.3f} kg core {m.body_mass[sim.core_body]:.2f} hinges {hinge:.2f} bricks {brick:.2f} nbody {m.nbody}; servo kp={spec.sim.servo_kp} limit={spec.sim.servo_torque_limit}")
    hb = sorted({(n, round(float(m.body_mass[i]),3)) for i, n in enumerate(names) if "hip" in n or "knee" in n})[:4]
    print("   sample hinge bodies:", hb)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    offset = params.offset.reshape(NUM_JOINTS)
    mujoco.mj_resetData(m, sim.data)
    for _ in range(round(3 / sim.control_dt)):
        sim._advance([(offset, sim.substeps)])
    f = sim.data.actuator_force[sim._actuators]
    jn = joint_names()
    knees = [abs(f[j]) for j, n in enumerate(jn) if "knee" in n]
    hips = [abs(f[j]) for j, n in enumerate(jn) if "hip" in n]
    print(f"   holding torque |N m|: knees {min(knees):.2f}-{max(knees):.2f}, hips {min(hips):.2f}-{max(hips):.2f}; clearance {sim.body_clearance()*100:.1f} cm")
