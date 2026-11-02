import sys, numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
exec(open("probe_mut.py").read().split("m, d = fresh()")[0])
m, d = fresh(); r = gid(m, "ramp"); m.geom_pos[r] = [0, 2.5, -0.05]; m.geom_size[r, 1] = 0.6; refresh_aabb_rbound(m, r)
rb, ab = m.geom_rbound[r].copy(), m.geom_aabb[r].copy()
mujoco.mj_setConst(m, d)
print("after mj_setConst: rbound kept", m.geom_rbound[r] == rb, "aabb kept", np.array_equal(m.geom_aabb[r], ab), "ball on enlarged part:", drop(m, d, 3.0)[2])
from hexapod.simulation import HexapodSim
sim = HexapodSim(); mm = sim.model
free = [j for j in range(mm.njnt) if mm.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_FREE)]
j = free[0]; print("free joints", free, "name", mm.joint(j).name, "body", mm.body(mm.jnt_bodyid[j]).name, "core body", mm.body(sim.core_body).name, "qposadr", mm.jnt_qposadr[j], "qpos0 z", mm.qpos0[mm.jnt_qposadr[j]+2])
mm.qpos0[mm.jnt_qposadr[j] + 2] += 0.004; mujoco.mj_resetData(mm, sim.data); mujoco.mj_forward(mm, sim.data)
print("after qpos0 +4mm and reset: joint z", sim.data.qpos[mm.jnt_qposadr[j] + 2], "core xpos z", sim.data.xpos[sim.core_body][2])
print("textures/materials:", mm.ntex, mm.nmat, "floor geom type", mm.geom_type[sim._floor], "floor body", mm.body(mm.geom_bodyid[sim._floor]).name, "nbody", mm.nbody)
