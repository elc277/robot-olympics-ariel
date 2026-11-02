"""Does the x0.5-foot gain survive when MuJoCo's sub-cone creep is removed?"""
import sys, json, math
from pathlib import Path
from dataclasses import replace
import numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion

R = "/Users/user/Desktop/Research Robotics/runs/"

def measure(run, floor, scale, variant, duration=30.0):
    spec, genome = load_champion(Path(R + run))
    sim = HexapodSim(spec.morphology, spec.terrain(floor), replace(spec.sim, foot_friction_scale=scale))
    m, d = sim.model, sim.data
    if variant == "noslip":
        m.opt.noslip_iterations = 20
    elif variant == "stiff":
        m.geom_solref[:, 0] = 0.005           # default 0.02 s: 4x stiffer contacts
    elif variant == "hard":
        m.geom_solimp[:, 0] = 0.99; m.geom_solimp[:, 1] = 0.999  # near-rigid impedance
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    feet = list(sim._feet); floor_id = sim._floor
    mu = float(m.geom_friction[feet[0], 0]) if scale != 1.0 else float(m.geom_friction[floor_id, 0])
    vel = np.zeros(6); force = np.zeros(6)
    rec = dict(contacts=0, slip=0, sat=0, ss=[])
    def on_step(sim):
        if d.time < STAND_UP_SECONDS: return
        for i in range(d.ncon):
            c = d.contact[i]
            if floor_id not in (c.geom1, c.geom2): continue
            foot = c.geom2 if c.geom1 == floor_id else c.geom1
            if foot not in feet: continue
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, foot, vel, 0)
            r = c.pos - d.geom_xpos[foot]
            v = vel[3:] + np.cross(vel[:3], r)
            s = float(np.linalg.norm(v[:2]))
            rec["contacts"] += 1; rec["ss"].append(s)
            if s > 0.03: rec["slip"] += 1
            mujoco.mj_contactForce(m, d, i, force)
            fn, ft = force[0], float(np.linalg.norm(force[1:3]))
            if fn > 0.5 and ft >= 0.95 * mu * fn: rec["sat"] += 1
    r = sim.rollout(ctrl, duration, on_step=on_step, measure_legs=True)
    n = max(rec["contacts"], 1); ss = np.array(rec["ss"]) if rec["ss"] else np.zeros(1)
    return dict(run=run, floor=floor, scale=scale, variant=variant, mu_foot=mu, t3m=r.time_to_3m,
                fwd30=round(r.forward, 2), slip_frac=round(rec["slip"] / n, 3), slip_mean_cms=round(100 * ss.mean(), 1),
                cone_frac=round(rec["sat"] / n, 3), legs_cm=round((r.min_leg_gap or 0) * 100, 2),
                clear_cm=round(r.min_clearance * 100, 2), low=round(r.body_too_low, 2), close=round(r.legs_too_close, 2),
                failed=r.failed)

if __name__ == "__main__":
    spec, _ = load_champion(Path(R + "fast-l-robust"))
    sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
    m = sim.model
    print("solver", m.opt.solver, "cone", m.opt.cone, "noslip_it", m.opt.noslip_iterations, "impratio", m.opt.impratio,
          "timestep", m.opt.timestep, "floor solref", m.geom_solref[sim._floor].tolist(), "solimp", m.geom_solimp[sim._floor].tolist(),
          "foot solref", m.geom_solref[sim._feet[0]].tolist(), "margin", m.geom_margin[sim._floor], m.geom_margin[sim._feet[0]],
          "foot geom type", m.geom_type[sim._feet[0]], "size", m.geom_size[sim._feet[0]].tolist())
    sys.stdout.flush()
    for variant in ("default", "noslip", "stiff"):
        for floor in ("flat", "linoleum"):
            for scale in (1.0, 0.5):
                print(json.dumps(measure("fast-l-robust", floor, scale, variant))); sys.stdout.flush()
