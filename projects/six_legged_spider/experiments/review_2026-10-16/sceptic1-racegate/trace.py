import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

def extents(sim, fwd, left):
    m, d = sim.model, sim.data
    robot = np.flatnonzero((m.geom_bodyid > 0) & (np.arange(m.ngeom) != 0))
    pos = d.geom_xpos[robot]
    R = d.geom_xmat[robot].reshape(-1, 3, 3)
    size = m.geom_size[robot]
    is_box = m.geom_type[robot] == 6  # mjGEOM_BOX
    half_f = np.where(is_box, np.abs(np.einsum('j,njk->nk', fwd, R)) @ np.ones(3) * 0 + (np.abs(np.einsum('j,njk->nk', fwd, R)) * size).sum(1), m.geom_rbound[robot])
    half_l = np.where(is_box, (np.abs(np.einsum('j,njk->nk', left, R)) * size).sum(1), m.geom_rbound[robot])
    f = pos @ fwd
    l = pos @ left
    return (f + half_f).max(), (f - half_f).min(), np.abs(np.concatenate([l + half_l, l - half_l])).max()

def run(run, terrain_name, duration):
    spec, genome = load_champion(Path(run))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    rows = []
    fwd3 = np.append(sim._heading()[0], 0.0); left3 = np.append(sim._heading()[1], 0.0)
    fwd = fwd3; left = left3
    core0 = sim.data.xpos[sim.core_body][:2].copy()
    front0, rear0, _ = extents(sim, fwd, left)
    def on_step(s):
        f, r, lat = extents(s, fwd, left)
        core = (s.data.xpos[s.core_body][:2] - core0) @ fwd[:2]
        rows.append((s.data.time, core, f - front0, r - front0, lat, s.leg_gap(), s.body_clearance()))
    t0 = time.perf_counter()
    res = sim.rollout(ctrl, duration, on_step=on_step, measure_legs=True)
    wall = time.perf_counter() - t0
    a = np.array(rows)
    t, core, front, rear, lat, gap, clr = a.T
    def first(mask):
        i = np.flatnonzero(mask); return None if len(i) == 0 else round(float(t[i[0]]), 2)
    rule = spec.sim.min_leg_gap or 0.01
    out = dict(run=run, terrain=terrain_name, duration=duration, wall=round(wall, 2),
        fitness=round(res.fitness, 4), forward=round(res.forward, 3), time_to_3m=res.time_to_3m,
        t3_core=first(core >= 3.0), t3_front=first(front >= 3.0), t3_rear_whole=first(rear >= 3.0),
        rest_length=round(float(front0 - rear0), 3),
        first_leg_rule=first(gap < rule), first_body_rule=first((clr < spec.sim.min_body_clearance) & (t > 1.0)),
        min_gap_before_3m=round(float(gap[core < 3.0].min()) * 100, 2), min_gap_to15=round(float(gap[t <= 15].min()) * 100, 2),
        min_gap_all=round(float(gap.min()) * 100, 2), min_clr_all=round(float(clr[t > 1].min()) * 100, 2),
        max_lat_extent_before_3m=round(float(lat[core < 3.0].max()), 3), max_lat_extent_all=round(float(lat.max()), 3),
        legs_too_close=round(res.legs_too_close, 4), body_too_low=round(res.body_too_low, 4))
    print(json.dumps(out)); return out

jobs = [("runs/fast-l-robust", "flat", 30.0), ("runs/race24-legs-forever", "flat", 30.0), ("runs/race24-legs-forever", "linoleum", 30.0), ("runs/race24-contact-seeded-forever", "linoleum", 30.0)]
for j in jobs: run(*j)
