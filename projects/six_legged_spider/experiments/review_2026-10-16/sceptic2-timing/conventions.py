"""Read-only: time to 3 m for runs/fast-l-robust on flat under several timing conventions."""
import dataclasses, math, sys
from pathlib import Path
import numpy as np
import mujoco

from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS, ROBOT_PREFIX

run = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/fast-l-robust")
terrain_name = sys.argv[2] if len(sys.argv) > 2 else "flat"
steer_off = "--no-steer" in sys.argv
timestep = None
for a in sys.argv:
    if a.startswith("--timestep="):
        timestep = float(a.split("=")[1])

spec, genome = load_champion(run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
sim_cfg = spec.sim
if steer_off:
    sim_cfg = dataclasses.replace(sim_cfg, steering_gain=0.0)
sim = HexapodSim(spec.morphology, terrain_for(spec, terrain_name), sim_cfg)
if timestep is not None:
    sim.model.opt.timestep = timestep
    sim.substeps = max(1, round(1.0 / (sim.config.control_hz * timestep)))
    sim.control_dt = sim.substeps * timestep
controller = make_controller(spec.controller, params, sim.control_dt)

robot_geoms = [g for g in range(sim.model.ngeom) if sim.model.geom(g).name.startswith(ROBOT_PREFIX)]
corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)

rows = []  # t, core_fwd, front_fwd, rear_fwd (all along initial heading, absolute)
fwd0 = None
def on_step(s: HexapodSim):
    global fwd0
    if fwd0 is None:
        fwd0, _ = s._heading()
    core = float(s.data.xpos[s.core_body][:2] @ fwd0)
    lo, hi = np.inf, -np.inf
    for g in robot_geoms:
        R = s.data.geom_xmat[g].reshape(3, 3)
        pts = s.data.geom_xpos[g] + (corners * s.model.geom_size[g]) @ R.T
        proj = pts[:, :2] @ fwd0
        lo = min(lo, proj.min()); hi = max(hi, proj.max())
    rows.append((s.data.time, core, hi, lo))

# the initial heading is read before stepping in _rollout; replicate it here
mujoco.mj_forward(sim.model, sim.data)
fwd0, _ = sim._heading()
core0 = float(sim.data.xpos[sim.core_body][:2] @ fwd0)
lo0, hi0 = np.inf, -np.inf
for g in robot_geoms:
    R = sim.data.geom_xmat[g].reshape(3, 3)
    pts = sim.data.geom_xpos[g] + (corners * sim.model.geom_size[g]) @ R.T
    proj = pts[:, :2] @ fwd0
    lo0 = min(lo0, proj.min()); hi0 = max(hi0, proj.max())
fwd0 = None
res = sim.rollout(controller, 30.0, on_step=on_step, measure_legs=True)
t = np.array([r[0] for r in rows]); core = np.array([r[1] for r in rows])
front = np.array([r[2] for r in rows]); rear = np.array([r[3] for r in rows])

def first_time(mask):
    idx = np.argmax(mask) if mask.any() else None
    return None if idx is None else float(t[idx])

def fmt(x): return "DNF" if x is None else f"{x:.2f} s"

print(f"run={run} terrain={terrain_name} steer_off={steer_off} timestep={sim.model.opt.timestep} control_dt={sim.control_dt}")
print(f"RolloutResult.time_to_3m = {fmt(res.time_to_3m)}  forward(30s)={res.forward:.2f} m  yaw={math.degrees(res.yaw):.1f} deg  legs={res.min_leg_gap} clearance={res.min_clearance:.3f} failed={res.failed}")
print(f"robot extent along heading at t=0: front +{hi0-core0:.3f} m, rear {lo0-core0:.3f} m from core centre (length {hi0-lo0:.3f} m)")
t_core = first_time(core - core0 >= 3.0)
t_front = first_time(front - core0 >= 3.0)
t_rear_core = first_time(rear - core0 >= 3.0)          # rear-most point 3 m past the core's start
t_rear_nose = first_time(rear - hi0 >= 3.0)            # whole robot past a line 3 m ahead of its nose (start line at the nose)
t_rear_tail = first_time(rear - lo0 >= 3.0)            # tail crosses a line 3 m ahead of the tail
t_front_nose = first_time(front - hi0 >= 3.0)          # nose crosses a line 3 m ahead of the nose
# standing start: clock and distance from the position at STAND_UP_SECONDS
i1 = int(np.argmax(t >= STAND_UP_SECONDS - 1e-9))
t_stand = first_time(core - core[i1] >= 3.0)
t_stand = None if t_stand is None else t_stand - t[i1]
print("convention                                   time to 3 m   ceil to 1 s")
for name, val in [
    ("core centre, from core start (current)", t_core),
    ("nose, 3 m from nose start", t_front_nose),
    ("nose, 3 m from core start", t_front),
    ("tail, 3 m from tail start (robot length shifts both)", t_rear_tail),
    ("tail, 3 m from core start", t_rear_core),
    ("tail past line 3 m ahead of nose (whole robot, strict)", t_rear_nose),
    ("core centre, standing start (clock+distance from t=1 s)", t_stand),
]:
    c = "DNF" if val is None else f"{math.ceil(val - 1e-9):d} s"
    print(f"{name:<56s} {fmt(val):>8s}   {c:>5s}")
# speed over the last metre for reference
if t_core is not None:
    v = 1.0 / (t_core - first_time(core - core0 >= 2.0))
    print(f"mean speed over 2->3 m: {v:.3f} m/s; robot length / speed = {(hi0-lo0)/v:.2f} s")
