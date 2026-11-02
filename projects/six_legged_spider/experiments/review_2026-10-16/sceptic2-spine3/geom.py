import sys, os
os.chdir("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, os.getcwd())
import numpy as np, mujoco
from dataclasses import replace
from hexapod.simulation import HexapodSim, SimConfig
from hexapod.morphology import HexapodConfig
from hexapod.terrain import TERRAINS
for spine in (2, 3):
    cfg = HexapodConfig(upper_leg_bricks=2, lower_leg_bricks=1, knee_rotation_deg=45, spine_spacer_bricks=spine)
    sim = HexapodSim(cfg, TERRAINS["flat"], SimConfig())
    m, d = sim.model, sim.data
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    robot = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and m.geom(g).name.startswith("robot1_")]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    R = d.geom_xmat[robot].reshape(-1, 3, 3)
    corners = d.geom_xpos[robot][:, None, :] + np.einsum("gij,gcj->gci", R, signs[None] * m.geom_size[robot][:, None, :])
    lo, hi = corners.reshape(-1, 3).min(0), corners.reshape(-1, 3).max(0)
    mass = float(sum(m.body_mass))
    fwd, left = sim._heading()
    ext = corners.reshape(-1, 3)[:, :2]
    print(f"spine={spine}: bricks={2*(spine+1)+6*3} geoms={len(robot)} mass={mass:.2f} kg  extent x={hi[0]-lo[0]:.3f} y={hi[1]-lo[1]:.3f} z={hi[2]-lo[2]:.3f}  along-heading={np.ptp(ext @ fwd):.3f} across={np.ptp(ext @ left):.3f}")
