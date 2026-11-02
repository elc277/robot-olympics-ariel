"""Compile the project's rugged floors and ARIEL's OlympicArena; measure the
real peak-to-peak relief and the bump spacing in the compiled MuJoCo models."""
import os, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import mujoco
from hexapod.terrain import TERRAINS, build_world, RUGGED_SIZE_M, HEIGHTMAP_CELLS
from ariel.simulation.environments.olympic_arena import OlympicArena

def stats(label, model, extent_x, extent_y, interior=None):
    nrow, ncol = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
    data = model.hfield_data[:nrow * ncol].reshape(nrow, ncol)
    size = model.hfield_size[0]
    h = data * size[2]
    if interior is not None:
        r0 = int(nrow * interior); c0 = int(ncol * interior)
        hi = h[r0:nrow - r0, c0:ncol - c0]
    else:
        hi = h
    # bump spacing: mean distance between local maxima along rows (centre band)
    cell_x = extent_x / ncol
    mid = hi[hi.shape[0] // 2]
    peaks = [i for i in range(1, len(mid) - 1) if mid[i] > mid[i-1] and mid[i] >= mid[i+1]]
    spacing = np.mean(np.diff(peaks)) * cell_x if len(peaks) > 2 else float('nan')
    # max slope (central differences)
    gx = np.gradient(hi, cell_x, axis=1); gy = np.gradient(hi, extent_y / nrow, axis=0)
    slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
    print(f"{label:40s} hfield size={np.round(size,4)} data[min,max]=[{data.min():.3f},{data.max():.3f}] "
          f"height[min,max]=[{h.min()*100:.2f},{h.max()*100:.2f}] cm  interior p2p={(hi.max()-hi.min())*100:.2f} cm "
          f"std={hi.std()*100:.2f} cm  peak spacing~{spacing*100:.0f} cm  slope p99={np.percentile(slope,99):.1f} deg max={slope.max():.1f} deg")

for name in ("rugged_carpet",):
    for relief in (0.03, 0.05, 0.07):
        t = replace(TERRAINS[name], relief=relief)
        m = build_world(t).spec.compile()
        stats(f"project {name} relief={relief}", m, RUGGED_SIZE_M, RUGGED_SIZE_M)
    for fs in (0.2, 0.8):
        t = replace(TERRAINS[name], feature_size=fs)
        m = build_world(t).spec.compile()
        stats(f"project {name} feature={fs}", m, RUGGED_SIZE_M, RUGGED_SIZE_M)

arena = OlympicArena(load_precompiled=False)
m = arena.spec.compile()
stats("ARIEL OlympicArena rugged (whole)", m, 2.0, 2.0)
stats("ARIEL OlympicArena rugged (inner 70%)", m, 2.0, 2.0, interior=0.15)
# geometry of the arena sections
for i in range(m.ngeom):
    nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
    print(f"  geom {i} {nm!r:20s} type={m.geom_type[i]} pos={np.round(m.geom_pos[i],3)} size={np.round(m.geom_size[i],3)}")
