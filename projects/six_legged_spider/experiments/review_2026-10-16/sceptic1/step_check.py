"""Independent re-check of the soft-servo claim: 1 rad step on L1_hip, robot in the air
(gravity off), under ARIEL's servo and the datasheet servo. Read-only."""
import sys
from dataclasses import replace
import mujoco, numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, ROBOT_PREFIX
from hexapod.morphology import NUM_JOINTS, joint_names
spec, genome = load_champion(__import__("pathlib").Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
for label, over in (("ariel", {}), ("datasheet", {"servo_kp":13.0,"servo_kv":0.23,"servo_torque_limit":1.32})):
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), replace(spec.sim, steering_gain=0.0, **over))
    sim.model.opt.gravity[:] = 0
    mujoco.mj_resetData(sim.model, sim.data)
    adr = sim.model.joint(f"{ROBOT_PREFIX}L1_hip_servo").qposadr[0]
    cmd = np.zeros(NUM_JOINTS)
    for _ in range(round(2/sim.control_dt)): sim._advance([(cmd, sim.substeps)])
    q0 = sim.data.qpos[adr]
    cmd[0] = 1.0
    out = {}
    for k in range(round(3/sim.control_dt)):
        sim._advance([(cmd, sim.substeps)])
        t = (k+1)*sim.control_dt
        for mark in (0.1, 0.3, 0.5, 1.0, 2.0, 3.0):
            if abs(t-mark) < 1e-9: out[mark] = sim.servo_signs[0]*(sim.data.qpos[adr]-q0)
    print(label, "control_dt", sim.control_dt, "substeps", sim.substeps, "fraction of 1 rad step reached:", {k: round(float(v),3) for k,v in out.items()})
