"""Sceptic check: (A) is foot 'slip' stance skating or swing-foot dragging?  (B) does the
low-friction gain survive stiff contacts (solref 0.005)?  (C) sign under the geared servo."""
import sys, json
from pathlib import Path
from dataclasses import replace
import numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
R = Path("/Users/user/Desktop/Research Robotics/runs")

def run(name, floor, scale=1.0, mu=None, solref=None, duration=30.0, detail=False):
    spec, genome = load_champion(R / name)
    sim = HexapodSim(spec.morphology, spec.terrain(floor), replace(spec.sim, foot_friction_scale=scale))
    if mu is not None: sim.set_friction(mu)
    if solref is not None:
        sim.model.geom_solref[:, 0] = solref
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    m, d = sim.model, sim.data; feet = set(sim._feet); floor_id = sim._floor
    vel = np.zeros(6); force = np.zeros(6)
    cls = {"stance": [0, 0, 0], "light": [0, 0, 0]}  # samples, slipping, saturated
    nonfoot = [0]
    def on_step(sim):
        if d.time < STAND_UP_SECONDS: return
        for i in range(d.ncon):
            c = d.contact[i]
            if floor_id not in (c.geom1, c.geom2): continue
            g = c.geom2 if c.geom1 == floor_id else c.geom1
            if g not in feet:
                nonfoot[0] += 1; continue
            mujoco.mj_contactForce(m, d, i, force); fn = force[0]
            mu_eff = m.geom_friction[g, 0] if m.geom_priority[g] > m.geom_priority[floor_id] else m.geom_friction[floor_id, 0]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, g, vel, 0)
            v = vel[3:] + np.cross(vel[:3], c.pos - d.geom_xpos[g]); s = float(np.linalg.norm(v[:2]))
            k = "stance" if fn >= 2.0 else "light"
            cls[k][0] += 1; cls[k][1] += s > 0.03
            cls[k][2] += fn > 0.5 and float(np.linalg.norm(force[1:3])) >= 0.95 * mu_eff * fn
    r = sim.rollout(ctrl, duration, on_step=on_step if detail else None, measure_legs=True)
    out = dict(run=name, floor=floor, scale=scale, mu=mu, solref=solref, t3m=r.time_to_3m, fwd=round(r.forward, 2),
               legs_cm=round((r.min_leg_gap or 0) * 100, 2), clear_cm=round(r.min_clearance * 100, 2), low=round(r.body_too_low, 2), failed=r.failed)
    if detail:
        for k, (n, sl, sat) in cls.items():
            out[k] = dict(samples=n, slip_frac=round(sl / max(n, 1), 3), cone_frac=round(sat / max(n, 1), 3))
        out["nonfoot_floor_contacts"] = nonfoot[0]
    print(json.dumps(out)); sys.stdout.flush()

# A: stance vs light contacts, nominal contact softness
for mu in (None, 0.5, 0.2):
    run("fast-l-robust", "flat", mu=mu, detail=True)
# B: stiff contacts
for mu in (None, 0.5):
    run("fast-l-robust", "flat", mu=mu, solref=0.005, detail=True)
# C: geared stiff servo gait, foot scale sign
for scale in (0.5, 1.0, 2.0):
    for floor in ("linoleum", "carpet"):
        run("speed-geared-knee45-thigh2-spine2", floor, scale=scale, duration=15.0)
