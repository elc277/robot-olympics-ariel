"""(1) Heading bias into the per-leg network's IMU inputs (race24-legs-forever).
(2) Body-z gyro integration vs the world-frame heading the sim integrates (fast-l-robust)."""
import math, os, sys, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
os.chdir(Path(__file__).parent)

import numpy as np
import mujoco
from hexapod.controller import encoding_for, make_controller, GYRO_SCALE, HEADING_SCALE
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, RACE_DISTANCE

DURATION = 30.0


def frame(sim):
    mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
    f, l = sim._heading()
    return f, l, sim.data.xpos[sim.core_body][:2].copy()


def net_job(job):
    run_dir, floor, bias_deg = job
    spec, genome = load_champion(PROJECT / run_dir)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    forward0, left0, start0 = frame(sim)
    bias = math.radians(bias_deg)
    original = controller.observe
    def observe(s):
        original(s)
        sens = controller._sensors.copy()
        sens[4] += bias / GYRO_SCALE                                   # gyro z rate
        sens[5] = (controller._turned + bias * s.data.time) / HEADING_SCALE  # integrated heading
        controller._sensors = np.clip(sens, -1.0, 1.0)
    controller.observe = observe
    rec = {"t3": None, "lat": None, "yaw": None}
    def on_step(s):
        moved = s.data.xpos[s.core_body][:2] - start0
        if rec["t3"] is None and float(moved @ forward0) >= RACE_DISTANCE:
            f, _ = s._heading()
            rec["t3"] = s.data.time; rec["lat"] = float(moved @ left0)
            rec["yaw"] = math.degrees(math.atan2(f[1], f[0]) - math.atan2(forward0[1], forward0[0]))
    r = sim.rollout(controller, DURATION, on_step=on_step, measure_legs=True)
    return dict(kind="net", run=run_dir, floor=floor, bias_deg_s=bias_deg, t3=rec["t3"], lat_at_3m=rec["lat"],
                yaw_at_3m_deg=rec["yaw"], lat_30s=r.lateral, yaw_30s_deg=math.degrees(r.yaw),
                forward_15s_equiv=None, forward_30s=r.forward, failed=r.failed,
                min_leg_gap_cm=None if r.min_leg_gap is None else r.min_leg_gap * 100)


def zrate_job(job):
    run_dir, floor = job
    spec, genome = load_champion(PROJECT / run_dir)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    forward0, left0, start0 = frame(sim)
    acc = {"z": 0.0, "t3": None, "z3": None, "yaw3": None, "tilt_max": 0.0}
    def on_step(s):
        R = s.data.xmat[s.core_body].reshape(3, 3)
        w_body = R.T @ s.data.cvel[s.core_body][:3]
        acc["z"] += w_body[2] * s.control_dt
        g = R.T @ np.array([0, 0, -1.0]); acc["tilt_max"] = max(acc["tilt_max"], math.degrees(math.asin(min(1, np.linalg.norm(g[:2])))))
        moved = s.data.xpos[s.core_body][:2] - start0
        if acc["t3"] is None and float(moved @ forward0) >= RACE_DISTANCE:
            f, _ = s._heading()
            acc["t3"] = s.data.time; acc["z3"] = math.degrees(acc["z"])
            acc["yaw3"] = math.degrees(math.atan2(f[1], f[0]) - math.atan2(forward0[1], forward0[0]))
    r = sim.rollout(controller, DURATION, on_step=on_step)
    return dict(kind="zrate", run=run_dir, floor=floor, t3=acc["t3"], true_yaw_at_3m_deg=acc["yaw3"],
                body_z_integrated_at_3m_deg=acc["z3"], body_z_integrated_30s_deg=math.degrees(acc["z"]),
                true_yaw_30s_deg=math.degrees(r.yaw), max_tilt_deg=acc["tilt_max"])


if __name__ == "__main__":
    jobs = [("runs/race24-legs-forever", fl, b) for fl in ("flat", "linoleum") for b in (0.0, 0.3, 1.0, -1.0)]
    jobs += [("runs/race24-contact-seeded-forever", "flat", b) for b in (0.0, 1.0)]
    zjobs = [("runs/fast-l-robust", fl) for fl in ("flat", "rugged_carpet")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(net_job, jobs)) + list(pool.map(zrate_job, zjobs))
    Path(__file__).with_name("net_bias_results.json").write_text(json.dumps(results, indent=1))
    for r in results:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
