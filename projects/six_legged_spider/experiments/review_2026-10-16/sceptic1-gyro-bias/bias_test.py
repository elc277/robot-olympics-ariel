"""Gyro-bias what-if on the steered CPG champion. Read-only: patches the
measured heading on a HexapodSim *instance*; writes nothing in the project."""
import math, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
os.chdir(Path(__file__).parent)  # ARIEL's __data__ lands here, not in the project

import numpy as np
import mujoco
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, RACE_DISTANCE

DURATION = 30.0


def run(job):
    run_dir, floor, bias_deg, steering = job
    spec, genome = load_champion(PROJECT / run_dir)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, floor)
    sim_cfg = spec.sim if steering is None else replace(spec.sim, steering_gain=steering)
    sim = HexapodSim(spec.morphology, terrain, sim_cfg)
    controller = make_controller(spec.controller, params, sim.control_dt)

    # t = 0 frame, exactly as _rollout computes it (same reset)
    mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
    forward0, left0 = sim._heading()
    start0 = sim.data.xpos[sim.core_body][:2].copy()

    bias = math.radians(bias_deg)
    true_heading = sim._heading
    def biased_heading():
        f, l = true_heading()
        a = bias * sim.data.time  # measured yaw = true yaw + bias * t
        c, s = math.cos(a), math.sin(a)
        f2 = np.array([c * f[0] - s * f[1], s * f[0] + c * f[1]])
        return f2, np.array([-f2[1], f2[0]])
    sim._heading = biased_heading

    rec = {"lat_at_3m": None, "t3": None, "true_yaw_at_3m": None, "max_abs_lat": 0.0}
    def on_step(s):
        moved = s.data.xpos[s.core_body][:2] - start0
        fwd, lat = float(moved @ forward0), float(moved @ left0)
        rec["max_abs_lat"] = max(rec["max_abs_lat"], abs(lat)) if fwd < RACE_DISTANCE or rec["t3"] is None else rec["max_abs_lat"]
        if rec["t3"] is None and fwd >= RACE_DISTANCE:
            f, _ = true_heading()
            rec["t3"] = s.data.time; rec["lat_at_3m"] = lat
            rec["true_yaw_at_3m"] = math.degrees(math.atan2(f[1], f[0]) - math.atan2(forward0[1], forward0[0]))
    r = sim.rollout(controller, DURATION, on_step=on_step, measure_legs=True)
    return dict(run=run_dir, floor=floor, bias_deg_s=bias_deg, steering=sim_cfg.steering_gain,
                t3=rec["t3"], lat_at_3m=rec["lat_at_3m"], true_yaw_at_3m_deg=rec["true_yaw_at_3m"],
                max_abs_lat_before_3m=rec["max_abs_lat"], lat_30s=r.lateral, yaw_30s_deg=math.degrees(r.yaw),
                failed=r.failed, min_leg_gap_cm=None if r.min_leg_gap is None else r.min_leg_gap*100)


if __name__ == "__main__":
    floors = ["flat", "linoleum", "carpet", "rugged_carpet"]
    jobs = [("runs/fast-l-robust", fl, b, None) for fl in floors for b in (0.0, 0.1, 0.3, 0.5, 1.0)]
    jobs += [("runs/fast-l-robust", fl, -0.5, None) for fl in ("flat", "linoleum")]
    jobs += [("runs/fast-l-robust", fl, 0.0, 0.0) for fl in floors]  # open loop for reference
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, jobs))
    out = Path(__file__).with_name("bias_results.json")
    out.write_text(json.dumps(results, indent=1))
    print(f"{'floor':14s} {'steer':>5s} {'bias':>5s} {'t3':>6s} {'lat@3m':>8s} {'yaw@3m':>7s} {'maxlat':>7s} {'lat30':>7s} {'yaw30':>7s} {'legs':>5s} fail")
    for r in results:
        print(f"{r['floor']:14s} {r['steering']:5.1f} {r['bias_deg_s']:5.1f} "
              f"{(r['t3'] or float('nan')):6.2f} {(r['lat_at_3m'] if r['lat_at_3m'] is not None else float('nan')):+8.3f} "
              f"{(r['true_yaw_at_3m_deg'] if r['true_yaw_at_3m_deg'] is not None else float('nan')):+7.1f} "
              f"{r['max_abs_lat_before_3m']:7.3f} {r['lat_30s']:+7.3f} {r['yaw_30s_deg']:+7.1f} "
              f"{(r['min_leg_gap_cm'] or float('nan')):5.1f} {r['failed']}")
