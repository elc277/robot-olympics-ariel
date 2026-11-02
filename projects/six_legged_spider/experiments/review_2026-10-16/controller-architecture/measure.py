"""Servo tracking + 30 s race of champions (read-only review script).

For each run: 15 s on flat recording commanded vs executed hinge angle
(normalised frame), per-joint peak-to-peak ratio and lag after 5 s; then a
30 s race on flat / linoleum: time to 3 m, lateral, yaw, leg/body rule.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.morphology import joint_names  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

RUNS = sys.argv[1:] or ["race24-legs-forever", "race24-contact-seeded-forever", "race24-cpg", "fast-l-robust"]


def controller_for(spec, genome, sim):
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    return make_controller(spec.controller, params, sim.control_dt)


def tracking(spec, genome, floor="flat"):
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = controller_for(spec, genome, sim)
    qadr = np.array([sim.model.jnt_qposadr[sim.model.actuator_trnid[a, 0]] for a in sim._actuators])
    cmd, ang, times = [], [], []

    def on_step(s):
        cmd.append((s.data.ctrl[s._actuators] * s.servo_signs).copy())
        ang.append((s.data.qpos[qadr] * s.servo_signs).copy())
        times.append(s.data.time)

    r = sim.rollout(ctl, 15.0, on_step=on_step, measure_legs=True)
    cmd, ang, times = np.array(cmd), np.array(ang), np.array(times)
    sel = times > 5.0
    c, a = cmd[sel], ang[sel]
    pp_c = c.max(0) - c.min(0)
    pp_a = a.max(0) - a.min(0)
    # lag: cross-correlation of de-meaned signals, per joint
    lags = []
    for j in range(c.shape[1]):
        x = c[:, j] - c[:, j].mean()
        y = a[:, j] - a[:, j].mean()
        if x.std() < 1e-6 or y.std() < 1e-6:
            lags.append(np.nan)
            continue
        n = len(x)
        best, bestlag = -np.inf, 0
        for lag in range(0, 60):  # up to 1.2 s
            v = np.dot(x[: n - lag], y[lag:]) / (n - lag)
            if v > best:
                best, bestlag = v, lag
        lags.append(bestlag * sim.control_dt)
    # dominant frequency of hip commands and share of power above 5 Hz
    dt = sim.control_dt
    hips = c[:, 0::2]
    spec_power = np.abs(np.fft.rfft(hips - hips.mean(0), axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(hips), dt)
    dom = freqs[spec_power.sum(1)[1:].argmax() + 1]
    fast = spec_power[freqs > 5].sum() / spec_power[1:].sum()
    return {
        "fitness_flat": r.fitness, "forward": r.forward,
        "pp_cmd_hip": pp_c[0::2].round(2).tolist(), "pp_ang_hip": pp_a[0::2].round(2).tolist(),
        "pp_cmd_knee": pp_c[1::2].round(2).tolist(), "pp_ang_knee": pp_a[1::2].round(2).tolist(),
        "ratio_hip": (pp_a[0::2] / np.maximum(pp_c[0::2], 1e-6)).round(2).tolist(),
        "ratio_knee": (pp_a[1::2] / np.maximum(pp_c[1::2], 1e-6)).round(2).tolist(),
        "lag_s_hip": np.round(lags[0::2], 2).tolist(), "lag_s_knee": np.round(lags[1::2], 2).tolist(),
        "dominant_hz": float(dom), "fast_share": float(fast),
        "clock_hz": getattr(ctl, "frequency", None),
    }


def race(spec, genome, floor, seconds=30.0):
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = controller_for(spec, genome, sim)
    r = sim.rollout(ctl, seconds, measure_legs=True)
    return {
        "floor": floor, "t3m": r.time_to_3m, "forward": round(r.forward, 2),
        "lateral": round(r.lateral, 3), "yaw_deg": round(np.degrees(r.yaw), 1),
        "min_leg_gap_cm": round(100 * (r.min_leg_gap or np.nan), 1),
        "legs_too_close_%": round(100 * r.legs_too_close, 1),
        "min_clearance_cm": round(100 * r.min_clearance, 1),
        "body_too_low_%": round(100 * r.body_too_low, 1), "upright": r.upright,
    }


out = {}
for name in RUNS:
    spec, genome = load_champion(ROOT / "runs" / name)
    print(f"=== {name}  controller={spec.controller} steering={spec.sim.steering_gain}")
    t = tracking(spec, genome)
    print(json.dumps(t))
    races = [race(spec, genome, f) for f in ("flat", "linoleum")]
    for rr in races:
        print(rr)
    out[name] = {"tracking": t, "race30": races}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
