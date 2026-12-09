"""Steady-state memory of the rugged heightfield at 40x40, 40x80 (rectangular) and 80x80 m.
Read-only: builds worlds in memory, modifies nothing on disk."""
import gc, os, sys, time, resource
import numpy as np
import mujoco

def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except ImportError:
        return float('nan')

t0 = time.time()
from hexapod import terrain as T
from hexapod.morphology import build_hexapod, HexapodConfig
from ariel.simulation.environments import CompoundWorld
print(f"imports: rss {rss_mb():.0f} MB maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.0f} MB")

def build(width_m, length_m, cell=0.05, relief=0.03):
    ncol, nrow = int(width_m / cell), int(length_m / cell)
    noise = T.PerlinNoise(seed=0)
    hm = noise.as_grid(ncol, nrow, scale=0.4 / cell, normalize="linear")  # (height=nrow, width=ncol)
    world = CompoundWorld(name="x", floor_size=(width_m, length_m, 2 * relief),
                          floor_heightmap=hm, checker_floor=False, load_precompiled=False)
    return world

for (w, l) in [(40, 40), (40, 80), (80, 80)]:
    gc.collect(); before = rss_mb(); t = time.time()
    world = build(w, l)
    world.spawn(build_hexapod(HexapodConfig()).spec, position=(0.0, -(l / 2 - 1.75), 0.06))
    model = world.spec.compile()
    data = mujoco.MjData(model)
    for _ in range(50):
        mujoco.mj_step(model, data)
    core = model.body("robot1_core")
    hs = model.hfield_size[0]
    after = rss_mb()
    print(f"{w}x{l} m: nrow={int(model.hfield_nrow[0])} ncol={int(model.hfield_ncol[0])} "
          f"hfield_size(rx,ry,z,base)={np.round(hs,3)} hfield_data {model.hfield_data.nbytes/1e6:.1f} MB; "
          f"rss before {before:.0f} after {after:.0f} (+{after-before:.0f} MB), built in {time.time()-t:.1f} s; "
          f"core z after 50 steps {data.xpos[core.id][2]:.3f} y {data.xpos[core.id][1]:.2f}")
    del world, model, data; gc.collect()
    print(f"   after del+gc: rss {rss_mb():.0f} MB; maxrss so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.0f} MB")
