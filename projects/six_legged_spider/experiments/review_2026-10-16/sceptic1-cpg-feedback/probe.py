"""Read-only probes of fast-l-robust for the 'CPG + feedback' proposal.

A. servo softness: executed vs commanded joint amplitude and lag (flat).
B. open-loop sensitivity: hip amplitude scale / knee offset shift (4 floors).
C. reflex proxy: the CPG plus a zero-centred linear IMU->modulation layer
   (hip amplitude scale, knee offset shift, phase advance per leg, mirrored
   per side like PerLegController), random gains, scored on rugged carpet;
   the best few re-scored on all four floors.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).with_suffix(".json")

from hexapod.controller import (  # noqa: E402
    GYRO_SCALE, HEADING_SCALE, LEG_NAMES, TILT_SCALE, _IMU_MIRROR, encoding_for,
    make_controller, stance_swing_warp,
)
from hexapod.morphology import NUM_JOINTS, joint_names  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
RUN = ROOT / "runs" / "fast-l-robust"
_SIMS = {}


def sim_for(spec, floor):
    if floor not in _SIMS:
        _SIMS[floor] = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    return _SIMS[floor]


class ReflexCPG:
    """OscillatorController + linear IMU reflex. gains: (3, 6)."""

    def __init__(self, params, gains, hip_scale=0.3, knee_shift=0.3, advance=0.5):
        self.params = params
        self.frequency = params.frequency
        self.gains = np.asarray(gains, dtype=float)
        self.lim = (hip_scale, knee_shift, advance)
        right = np.array([leg.startswith("R") for leg in LEG_NAMES])
        self._mirror = np.where(right[:, None], _IMU_MIRROR, 1.0)
        self.reset()

    def reset(self):
        self._sensors = np.zeros(6)
        self._start_heading = None
        self._last_heading = 0.0
        self._turned = 0.0

    def observe(self, sim):  # copy of NeuralController.observe
        data, body = sim.data, sim.core_body
        rotation = data.xmat[body].reshape(3, 3)
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        turning = rotation.T @ data.cvel[body][:3]
        forward = rotation[:2, 1]
        heading = float(np.arctan2(forward[1], forward[0]))
        if self._start_heading is None:
            self._start_heading = self._last_heading = heading
        step = (heading - self._last_heading + np.pi) % (2 * np.pi) - np.pi
        self._turned += step
        self._last_heading = heading
        self._sensors = np.clip(np.concatenate([
            gravity[:2] / TILT_SCALE, turning / GYRO_SCALE, [self._turned / HEADING_SCALE],
        ]), -1.0, 1.0)

    def __call__(self, t):
        p = self.params
        s = self._mirror * self._sensors  # (6 legs, 6 sensors)
        m = np.tanh(s @ self.gains.T)  # (6, 3)
        hip_scale = 1 + self.lim[0] * m[:, 0]
        knee_shift = self.lim[1] * m[:, 1]
        advance = self.lim[2] * m[:, 2]
        psi = stance_swing_warp(2 * np.pi * p.frequency * t + p.leg_phase + advance, p.duty)
        hip = p.offset[:, 0] + hip_scale * p.amplitude[:, 0] * np.cos(psi)
        knee = p.offset[:, 1] + knee_shift + p.amplitude[:, 1] * np.sin(psi + p.knee_lag)
        return np.stack([hip, knee], axis=1).reshape(NUM_JOINTS)


def score(job):
    kind, floor, payload = job
    spec, genome = load_champion(RUN)
    sim = sim_for(spec, floor)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    if kind == "baseline":
        ctl = make_controller(spec.controller, params, sim.control_dt)
    elif kind == "openloop":
        hip_scale, knee_shift = payload
        from dataclasses import replace
        amp = params.amplitude.copy()
        amp[:, 0] *= hip_scale
        off = params.offset.copy()
        off[:, 1] += knee_shift
        ctl = make_controller(spec.controller, replace(params, amplitude=amp, offset=off),
                              sim.control_dt)
    else:
        ctl = ReflexCPG(params, payload)
    r = sim.rollout(ctl, 15.0, measure_legs=True)
    return r.fitness, r.to_dict()


def servo_probe():
    spec, genome = load_champion(RUN)
    sim = sim_for(spec, "flat")
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    qadr = np.array([sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()])
    rec_q, rec_c = [], []

    def on_step(s):
        rec_q.append(s.data.qpos[qadr] * s.servo_signs)
        rec_c.append(s.data.ctrl[s._actuators] * s.servo_signs)

    r = sim.rollout(ctl, 15.0, on_step=on_step, measure_legs=True)
    q, c = np.array(rec_q), np.array(rec_c)
    k0 = int(3.0 / sim.control_dt)
    q, c = q[k0:], c[k0:]
    amp_c = (c.max(0) - c.min(0)) / 2
    amp_q = (q.max(0) - q.min(0)) / 2
    lags = []
    for j in range(NUM_JOINTS):
        a = c[:, j] - c[:, j].mean()
        b = q[:, j] - q[:, j].mean()
        xc = [np.dot(a[:-L] if L else a, b[L:]) for L in range(0, 40)]
        lags.append(int(np.argmax(xc)) * sim.control_dt)
    return {
        "fitness_flat": r.fitness,
        "joints": joint_names(),
        "commanded_amp_rad": amp_c.round(3).tolist(),
        "executed_amp_rad": amp_q.round(3).tolist(),
        "ratio": (amp_q / amp_c).round(3).tolist(),
        "lag_s": lags,
        "mean_ctrl_rad": c.mean(0).round(3).tolist(),
        "mean_qpos_rad": q.mean(0).round(3).tolist(),
    }


def main():
    out = {"A_servo": servo_probe()}
    print("A:", json.dumps(out["A_servo"]))
    jobs = [("baseline", f, None) for f in FLOORS]
    grid = [(s, 0.0) for s in (0.7, 0.85, 1.15, 1.3)] + [(1.0, d) for d in (-0.3, -0.15, 0.15, 0.3)]
    jobs += [("openloop", f, g) for g in grid for f in FLOORS]
    rng = np.random.default_rng(2026)
    gains = {}
    for sigma in (0.15, 0.4):
        for i in range(40):
            gains[f"s{sigma}_{i}"] = rng.normal(0, sigma, (3, 6))
    jobs += [("reflex", "rugged_carpet", g) for g in gains.values()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(score, jobs, chunksize=4))
    base = {f: results[i][0] for i, f in enumerate(FLOORS)}
    out["B_baseline"] = base
    out["B_baseline_mean"] = float(np.mean(list(base.values())))
    k = len(FLOORS)
    out["B_openloop"] = {}
    for g in grid:
        per = {f: results[k + i][0] for i, f in enumerate(FLOORS)}
        k += len(FLOORS)
        out["B_openloop"][f"hip_scale={g[0]},knee_shift={g[1]}"] = {
            "mean": float(np.mean(list(per.values()))), **{f: round(v, 3) for f, v in per.items()}}
    reflex = {name: results[k + i][0] for i, name in enumerate(gains)}
    out["C_reflex_rugged"] = {
        "baseline": base["rugged_carpet"],
        "n": len(reflex),
        "better_than_baseline": int(sum(v > base["rugged_carpet"] for v in reflex.values())),
        "better_by_0.1": int(sum(v > base["rugged_carpet"] + 0.1 for v in reflex.values())),
        "quantiles": np.quantile(list(reflex.values()), [0, 0.25, 0.5, 0.75, 1]).round(3).tolist(),
        "by_sigma": {
            s: np.quantile([v for n, v in reflex.items() if n.startswith(f"s{s}_")],
                           [0, 0.5, 1]).round(3).tolist() for s in (0.15, 0.4)},
    }
    print("B/C:", json.dumps({k2: v for k2, v in out.items() if k2 != "A_servo"}, indent=1))
    top = sorted(reflex, key=reflex.get, reverse=True)[:4]
    jobs = [("reflex", f, gains[n]) for n in top for f in FLOORS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(score, jobs, chunksize=2))
    out["C_top_all_floors"] = {}
    for i, n in enumerate(top):
        per = {f: round(results[i * len(FLOORS) + j][0], 3) for j, f in enumerate(FLOORS)}
        out["C_top_all_floors"][n] = {"rugged_selected": round(reflex[n], 3),
                                      "mean": float(np.mean(list(per.values()))), **per,
                                      "gains": gains[n].round(3).tolist()}
    print("C top:", json.dumps(out["C_top_all_floors"], indent=1))
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
