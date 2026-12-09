"""Cost of a box course vs the plane: 15 s rollouts of the fast-l-robust champion."""
import sys, time, math, numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import mujoco
import hexapod.simulation as simulation
import hexapod.terrain as terrain
from hexapod.replay import load_champion
from hexapod.controller import encoding_for, make_controller
from pathlib import Path
spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
orig_build = terrain.build_world

def make_builder(n_boxes, section_len=1.0, as_boxes=True):
    def build(t):
        world = orig_build(t)
        if n_boxes == 0:
            return world
        spec_ = world.spec
        floor = spec_.geom("floor")
        if as_boxes:
            floor.type = mujoco.mjtGeom.mjGEOM_BOX
            floor.size = [20.0, 10.0, 0.05]
            floor.pos = [0.0, -10.0, -0.05]
        for k in range(n_boxes):
            body = spec_.worldbody.add_body(name=f"floor_{k}")
            g = body.add_geom(name=f"floor_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[20.0, section_len/2, 0.05], pos=[0.0, (k+0.5)*section_len, -0.05])
            g.friction = [t.friction, t.torsional, t.rolling]; g.condim = t.condim; g.priority = 1
        for name in ("ramp_up", "ramp_down"):
            body = spec_.worldbody.add_body(name=name)
            g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[20.0, 0.25, 0.05], pos=[0.0, 0.0, -5.0])
            g.friction = [t.friction, t.torsional, t.rolling]; g.condim = t.condim; g.priority = 1
        return world
    return build

def bench(label, n, section_len=1.0):
    simulation.build_world = make_builder(n, section_len)
    t0 = time.perf_counter(); sim = simulation.HexapodSim(spec.morphology, terrain.TERRAINS["flat"], spec.sim); build = time.perf_counter() - t0
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    best = math.inf; res = None
    for _ in range(3):
        t0 = time.perf_counter(); res = sim.rollout(ctrl, 15.0); best = min(best, time.perf_counter() - t0)
    print(f"{label:34s} ngeom {sim.model.ngeom:3d} build {build*1000:5.1f} ms  rollout {best*1000:6.1f} ms  forward {res.forward:.4f} fitness {res.fitness:.4f} clear {res.min_clearance:.4f}")
    return best

base = bench("plane (today)", 0)
for n, L in ((20, 1.0), (40, 1.0), (20, 2.0), (65, 1.0)):
    t = bench(f"back pad + {n} boxes x {L} m + 2 ramp", n, L)
    print(f"   -> {t/base:.3f} x plane")
