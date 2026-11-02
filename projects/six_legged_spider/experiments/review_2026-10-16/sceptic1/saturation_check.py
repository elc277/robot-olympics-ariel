"""Sceptic check: slew-limit share, |cmd| saturation, executed vs commanded
peak-to-peak and lag of each champion's hips/knees (last 10 s of a 15 s rollout)."""
import sys, time, json
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, make_controller
from hexapod.simulation import HexapodSim
from hexapod.calibration import load_calibration

GEARED = load_calibration(ROOT / "experiments/geared_servo.json")
DATASHEET = load_calibration(ROOT / "experiments/datasheet_servo.json")

def measure(run, terrain_name, calibration=None, duration=15.0):
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim_config = spec.sim if calibration is None else calibration.apply_to_sim(spec.sim)
    sim = HexapodSim(spec.morphology, terrain_for(spec, terrain_name, calibration), sim_config)
    controller = make_controller(spec.controller, params, sim.control_dt)
    qadr = np.array([sim.model.jnt_qposadr[sim.model.actuator_trnid[a, 0]] for a in sim._actuators])
    C, Q = [], []
    def on_step(s):
        C.append(s.data.ctrl[s._actuators].copy()); Q.append(s.data.qpos[qadr].copy())
    t0 = time.perf_counter()
    res = sim.rollout(controller, duration, on_step=on_step, measure_legs=True)
    wall = time.perf_counter() - t0
    C, Q = np.array(C), np.array(Q)
    dt = sim.control_dt
    max_delta = sim_config.max_joint_speed * dt
    hips, knees = slice(0, 12, 2), slice(1, 12, 2)
    after = slice(int(5 / dt), None)
    d = np.abs(np.diff(C, axis=0))[int(5 / dt):]
    out = dict(run=run, terrain=terrain_name, servo=("own" if calibration is None else calibration.source),
               wall_s=round(wall, 2), forward=round(res.forward, 2), t3m=res.time_to_3m,
               failed=res.failed, leg_gap=None if res.min_leg_gap is None else round(res.min_leg_gap, 3),
               clearance=round(res.min_clearance, 3), legs_too_close=round(res.legs_too_close, 3),
               body_too_low=round(res.body_too_low, 3), fitness=round(res.fitness, 3))
    out["hip_slew_share"] = round(float(np.mean(d[:, hips] >= max_delta - 1e-9)), 2)
    out["knee_slew_share"] = round(float(np.mean(d[:, knees] >= max_delta - 1e-9)), 2)
    out["hip_sat95_share"] = round(float(np.mean(np.abs(C[after][:, hips]) >= 0.95 * np.pi / 2)), 2)
    cmd_pp = C[after].max(0) - C[after].min(0)
    exe_pp = Q[after].max(0) - Q[after].min(0)
    out["hip_cmd_pp"] = np.round(cmd_pp[hips], 2).tolist()
    out["hip_exe_pp"] = np.round(exe_pp[hips], 2).tolist()
    out["hip_exe_ratio"] = np.round(exe_pp[hips] / cmd_pp[hips], 2).tolist()
    out["knee_exe_ratio"] = np.round(exe_pp[knees] / np.maximum(cmd_pp[knees], 1e-9), 2).tolist()
    # lag of executed hip angle behind the command, by cross-correlation (L1 hip)
    lags = []
    for j in range(0, 12, 2):
        c = C[after][:, j] - C[after][:, j].mean(); q = Q[after][:, j] - Q[after][:, j].mean()
        best, best_lag = -np.inf, 0
        for lag in range(0, int(1.0 / dt)):
            r = float(np.dot(c[: len(c) - lag], q[lag:]))
            if r > best: best, best_lag = r, lag
        lags.append(round(best_lag * dt, 2))
    out["hip_lag_s"] = lags
    return out

cases = [
    ("race24-legs-forever", "flat", None),
    ("race24-legs-forever", "linoleum", None),
    ("race24-contact-seeded-forever", "flat", None),
    ("race24-cpg", "flat", None),
    ("fast-l-robust", "flat", None),
    ("speed-ariel-knee45-thigh2-spine2", "linoleum", None),
    ("speed-geared-knee45-thigh2-spine2", "linoleum", None),   # evolved under geared (stored in spec)
    ("speed-geared-knee45-thigh2-spine2", "flat", None),
    ("race24-legs-forever", "flat", GEARED),                    # zero-shot transfer
    ("race24-cpg", "flat", GEARED),
    ("race24-legs-forever", "flat", DATASHEET),
]
for run, terrain, cal in cases:
    try:
        print(json.dumps(measure(run, terrain, cal)), flush=True)
    except Exception as e:
        print(json.dumps(dict(run=run, terrain=terrain, error=repr(e))), flush=True)
