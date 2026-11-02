"""Read-only: time to 3 m for fast-l-robust on flat under several timing conventions."""
import dataclasses, math, sys, time
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, make_controller
from hexapod.simulation import HexapodSim, RACE_DISTANCE, ROBOT_PREFIX


class Logger:
    """on_step hook: core centre and robot extent along the t=0 heading."""
    def __init__(self, sim):
        self.sim = sim
        m, d = sim.model, sim.data
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)   # same reset as _rollout
        self.forward, _ = sim._heading()
        self.start = d.xpos[sim.core_body][:2].copy()
        self.geoms = [g for g in range(m.ngeom) if m.geom(g).name.startswith(ROBOT_PREFIX)
                      and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        self.rows = []
        self.k = 0
        self.rows.append((0.0,) + self.extent())   # t = 0 row

    def extent(self):
        d, m, f = self.sim.data, self.sim.model, self.forward
        core = float((d.xpos[self.sim.core_body][:2] - self.start) @ f)
        rear, front = np.inf, -np.inf
        for g in self.geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            c = float((d.geom_xpos[g][:2] - self.start) @ f)
            half = float(np.abs(R.T @ np.array([f[0], f[1], 0.0])) @ m.geom_size[g])
            rear, front = min(rear, c - half), max(front, c + half)
        return core, rear, front

    def __call__(self, sim):
        self.k += 1
        self.rows.append((self.k * sim.control_dt,) + self.extent())


def crossing(rows, col):
    for t, *v in rows:
        if v[col] >= RACE_DISTANCE:
            return t
    return None


def run(run_dir, label, steering=None, timestep=None, duration=30.0):
    spec, genome = load_champion(Path(run_dir))
    sim_config = spec.sim if steering is None else dataclasses.replace(spec.sim, steering_gain=steering)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), sim_config)
    if timestep is not None:
        sim.model.opt.timestep = timestep
        sim.substeps = round(1.0 / (sim_config.control_hz * timestep))
        sim.control_dt = sim.substeps * timestep
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    log = Logger(sim)
    t0 = time.time()
    res = sim.rollout(ctrl, duration, on_step=log, measure_legs=True)
    rows = log.rows
    core, rear, front = crossing(rows, 0), crossing(rows, 1), crossing(rows, 2)
    ariel = next((int(round(t)) for t, c, *_ in rows if abs(t - round(t)) < 1e-6 and c >= RACE_DISTANCE), None)
    length0 = rows[0][3] - rows[0][2]
    print(f"{label:36s} dt={sim.model.opt.timestep*1000:.2f}ms time_to_3m={res.time_to_3m} "
          f"core={core} rear-most={rear} front-most={front} 1Hz-tracker={ariel} "
          f"len(t=0)={length0:.3f}m fwd30s={res.forward:.3f} yaw={math.degrees(res.yaw):+.1f}deg "
          f"lat={res.lateral:+.3f} legs={None if res.min_leg_gap is None else round(res.min_leg_gap,4)} "
          f"clear={res.min_clearance:.3f} failed={res.failed} [{time.time()-t0:.1f}s wall]")
    if core is not None:
        i = next(i for i, r in enumerate(rows) if r[1] >= RACE_DISTANCE)
        j = min(len(rows) - 1, i + 50)
        print(f"    speed at the line {(rows[j][1]-rows[i][1])/(rows[j][0]-rows[i][0]):.3f} m/s; "
              f"core-to-rear offset at the line {rows[i][1]-rows[i][2]:.3f} m; "
              f"front-to-core {rows[i][3]-rows[i][1]:.3f} m")


R = "/Users/user/Desktop/Research Robotics/runs/"
run(R + "fast-l-robust", "fast-l-robust nominal (steer 2)")
run(R + "fast-l-robust", "fast-l-robust steer 0", steering=0.0)
run(R + "fast-l", "fast-l nominal (steer 2)")
run(R + "fast-l-robust", "fast-l-robust dt 1 ms", timestep=0.001)
run(R + "fast-l-robust", "fast-l-robust dt 0.25 ms", timestep=0.00025)
