import sys; sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from pathlib import Path
import numpy as np, mujoco
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim
spec, genome = load_champion(Path("runs/fast-l-robust"))
for name in ("flat", "rugged_carpet"):
    sim = HexapodSim(spec.morphology, terrain_for(spec, name), spec.sim)
    m = sim.model
    print(name, "ngeom", m.ngeom)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or m.geom_rbound[g] > 0.3 or m.geom_type[g] not in (6,):
            print("  ", g, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), "body", m.geom_bodyid[g], "type", int(m.geom_type[g]), "size", np.round(m.geom_size[g],3), "rbound", round(float(m.geom_rbound[g]),3))
