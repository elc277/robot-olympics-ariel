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
    masses = {n: float(m.body_mass[i]) for i, n in enumerate(names)}
    total = float(m.body_mass[1:].sum())
    print(run, "total", round(total, 3), "nbody", m.nbody)
    from collections import Counter
    c = Counter(round(v, 4) for v in masses.values())
    print("  mass histogram:", dict(c))
    print("  sample names:", names[:12])
    print("  servo cfg:", spec.sim.servo_kp, spec.sim.servo_kv, spec.sim.servo_torque_limit, spec.sim.servo_armature, spec.sim.servo_frictionloss, spec.sim.max_joint_speed)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    offset = params.offset.reshape(NUM_JOINTS)
    mujoco.mj_resetData(m, sim.data)
    for _ in range(round(3 / sim.control_dt)):
        sim._advance([(offset, sim.substeps)])
    f = sim.data.actuator_force[sim._actuators]
    adr = [m.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
    q = sim.servo_signs * sim.data.qpos[adr]
    for j, n in enumerate(joint_names()):
        print(f"    {n:8s} cmd {offset[j]:+.2f} reached {q[j]:+.2f} torque {f[j]:+.2f}")
    print("  core z", round(float(sim.data.xpos[sim.core_body][2]),3), "clearance cm", round(sim.body_clearance()*100,1))
