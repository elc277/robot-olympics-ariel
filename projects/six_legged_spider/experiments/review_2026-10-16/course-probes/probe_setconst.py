import sys, numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
exec(open("probe_mut.py").read().split("m, d = fresh()")[0])  # reuse XML/helpers
m, d = fresh(); r = gid(m, "ramp"); m.geom_pos[r] = [0, 2.5, -0.05]; m.geom_size[r, 1] = 0.6; refresh_aabb_rbound(m, r)
rb, ab = m.geom_rbound[r].copy(), m.geom_aabb[r].copy()
mujoco.mj_setConst(m, d)
print("after mj_setConst: rbound kept", m.geom_rbound[r] == rb, "aabb kept", np.array_equal(m.geom_aabb[r], ab), "ball on enlarged part:", drop(m, d, 3.0)[2])
from hexapod.simulation import HexapodSim
sim = HexapodSim()
mm = sim.model; core = sim.core_body
j = mm.body_jntadr[core]; print("core body jntadr", j, "jnt type", mm.jnt_type[j], "(free =", int(mujoco.mjtJoint.mjJNT_FREE), ") qposadr", mm.jnt_qposadr[j], "qpos0 z", mm.qpos0[mm.jnt_qposadr[j] + 2])
mm.qpos0[mm.jnt_qposadr[j] + 2] += 0.004; mujoco.mj_resetData(mm, sim.data); print("after qpos0 +4mm and reset, core z", sim.data.qpos[mm.jnt_qposadr[j] + 2])
print("textures/materials in the flat world:", mm.ntex, mm.nmat, "floor geom type", mm.geom_type[sim._floor], "floor body", mm.geom_bodyid[sim._floor], mm.body(mm.geom_bodyid[sim._floor]).name)
