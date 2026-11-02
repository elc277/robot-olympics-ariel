"""fast-l-robust gait, steering ON (its own spec), on the 2+2 and 2+3 bodies: 30 s race, lane sweep, legs, clearance."""
import sys, os, math
os.chdir("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, os.getcwd())
import numpy as np, mujoco
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hexapod.simulation import HexapodSim, RACE_DISTANCE
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for

def job(args):
    run, spine, floor, steer = args
    spec, genome = load_champion(Path("runs") / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    cfg = spec.sim if steer is None else replace(spec.sim, steering_gain=steer)
    sim = HexapodSim(replace(spec.morphology, spine_spacer_bricks=spine), terrain_for(spec, floor), cfg)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    m, d = sim.model, sim.data
    boxes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and m.geom(g).name.startswith("robot1_")]
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    st = {}
    rec = {"t": [], "fwd": [], "ext": []}
    def cb(s):
        if not st:
            f, l = s._heading(); st.update(fwd=f.copy(), left=l.copy(), start=d.xpos[s.core_body][:2].copy())
        R = d.geom_xmat[boxes].reshape(-1, 3, 3)
        world = d.geom_xpos[boxes][:, None, :] + np.einsum("gij,gcj->gci", R, signs[None] * m.geom_size[boxes][:, None, :])
        lat = (world[:, :, :2] - st["start"]) @ st["left"]
        rec["t"].append(d.time); rec["fwd"].append(float((d.xpos[s.core_body][:2] - st["start"]) @ st["fwd"]))
        rec["ext"].append((float(lat.max()), float(-lat.min())))
    r = sim.rollout(ctrl, 30.0, on_step=cb, measure_legs=True)
    fwd = np.array(rec["fwd"]); ext = np.array(rec["ext"])
    i3 = int(np.argmax(fwd >= RACE_DISTANCE)) if np.any(fwd >= RACE_DISTANCE) else len(fwd) - 1
    strip3 = ext[:i3 + 1, 0].max() + ext[:i3 + 1, 1].max()
    strip30 = ext[:, 0].max() + ext[:, 1].max()
    return (f"{run:14s} spine={spine} steer={cfg.steering_gain:g} {floor:14s} t3m={r.time_to_3m} legs={100*(r.min_leg_gap or 0):5.2f}cm "
            f"clear={100*r.min_clearance:4.2f}cm low={r.body_too_low:.2f} close={r.legs_too_close:.2f} yaw30={math.degrees(r.yaw):5.1f} "
            f"strip@3m={strip3:.3f}m strip@30s={strip30:.3f}m failed={r.failed}")

if __name__ == "__main__":
    jobs = [("fast-l-robust", sp, fl, None) for sp in (2, 3) for fl in ("flat", "linoleum", "carpet", "rugged_carpet")]
    jobs += [("speed-ariel-knee45-thigh2-spine3", 3, fl, 2.0) for fl in ("flat", "linoleum", "carpet", "rugged_carpet")]
    with ProcessPoolExecutor(2) as pool:
        for line in pool.map(job, jobs):
            print(line, flush=True)
