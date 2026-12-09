"""Read-only check: gyro bias injected into the steering's heading integration.

Patches HexapodSim._heading on one instance so the vector it returns is rotated
by bias * data.time. Inside _rollout that only changes the per-step `now`
heading (hence the integrated `yaw` the steering reads); the course frame
(forward/left at t = 0, data.time = 0) and the true position are untouched.
"""
import math, sys, json, types
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, RACE_DISTANCE
from hexapod.controller import encoding_for, make_controller

run = Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust")
floors = sys.argv[1:] or ["flat"]
biases_deg = [0.0, 0.1, -0.1, 0.3, 0.5, -0.5, 1.0, 2.0]
DURATION = 30.0

spec, genome = load_champion(run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)

def biased_heading(self, bias_rad_s):
    orig = HexapodSim._heading
    def _heading(s):
        forward, left = orig(s)
        a = bias_rad_s * s.data.time
        c, sn = math.cos(a), math.sin(a)
        f = np.array([c * forward[0] - sn * forward[1], sn * forward[0] + c * forward[1]])
        return f, np.array([-f[1], f[0]])
    return types.MethodType(_heading, self)

rows = []
for floor in floors:
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    core = sim.core_body
    for b in biases_deg:
        b_rad = math.radians(b)
        sim._heading = biased_heading(sim, b_rad)
        # the t = 0 frame, exactly as _rollout computes it
        mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
        start = sim.data.xpos[core][:2].copy()
        fwd0 = sim.data.xmat[core].reshape(3, 3)[:2, 1].copy(); fwd0 /= np.linalg.norm(fwd0)
        left0 = np.array([-fwd0[1], fwd0[0]])
        rec = {"lat_at_3m": None, "t_3m": None, "max_abs_lat_before_3m": 0.0, "true_yaw_at_3m": None}
        def on_step(s):
            p = s.data.xpos[core][:2] - start
            f, l = float(p @ fwd0), float(p @ left0)
            if rec["lat_at_3m"] is None:
                rec["max_abs_lat_before_3m"] = max(rec["max_abs_lat_before_3m"], abs(l))
                if f >= RACE_DISTANCE:
                    rec["lat_at_3m"], rec["t_3m"] = l, s.data.time
                    fw = s.data.xmat[core].reshape(3, 3)[:2, 1]
                    rec["true_yaw_at_3m"] = math.degrees(math.atan2(fw[1], fw[0]) - math.atan2(fwd0[1], fwd0[0]))
        res = sim.rollout(make_controller(spec.controller, params, sim.control_dt), DURATION, on_step=on_step, measure_legs=True)
        fw = sim.data.xmat[core].reshape(3, 3)[:2, 1]
        true_yaw_end = math.degrees((math.atan2(fw[1], fw[0]) - math.atan2(fwd0[1], fwd0[0]) + math.pi) % (2 * math.pi) - math.pi)
        est = 1.5 * b_rad * (rec["t_3m"] or float("nan"))
        row = dict(floor=floor, bias_deg_s=b, t_3m=rec["t_3m"], lat_at_3m=rec["lat_at_3m"],
                   max_abs_lat_before_3m=rec["max_abs_lat_before_3m"], true_yaw_at_3m_deg=rec["true_yaw_at_3m"],
                   lat_30s=res.lateral, measured_yaw_30s_deg=math.degrees(res.yaw), true_yaw_30s_deg=true_yaw_end,
                   est_1p5_b_T=est, fitness=res.fitness, failed=res.failed, min_leg_gap=res.min_leg_gap)
        rows.append(row)
        print(json.dumps(row), flush=True)
