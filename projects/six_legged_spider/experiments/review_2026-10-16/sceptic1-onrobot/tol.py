"""Sceptic check (read-only): float32 rounding, 40 ms delay, a combined
'realistic robot' case for the two race-body networks; servo tracking of
fast-l-robust on flat."""
import json, sys, time, types
from collections import deque
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, ROBOT_PREFIX
from hexapod.morphology import joint_names

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
OUT = Path(__file__).with_suffix(".json")

def wrap(ctl, imu_sigma=0.0, feet_delay=0, f32=False, rng=None):
    orig_obs = ctl.observe
    orig_net = ctl.network
    q = deque()
    def observe(self, sim):
        orig_obs(sim)
        if imu_sigma:
            self._sensors = np.clip(self._sensors + rng.normal(0, imu_sigma, self._sensors.shape), -1, 1)
        if feet_delay:
            q.append(self._feet.copy())
            self._feet = q.popleft() if len(q) > feet_delay else np.ones_like(self._feet)
    def network(self, inputs):
        p = self.neural_params
        x = inputs.astype(np.float32)
        h = np.tanh(x @ p.w_in.T.astype(np.float32) + p.b_in.astype(np.float32))
        return np.tanh(h @ p.w_out.T.astype(np.float32) + p.b_out.astype(np.float32)).astype(float)
    ctl.observe = types.MethodType(observe, ctl)
    if f32:
        ctl.network = types.MethodType(network, ctl)
    return ctl

def evaluate(spec, genome, label, sim_changes=None, **kw):
    rng = np.random.default_rng(0)
    scores, t3 = [], []
    for floor in FLOORS:
        cfg = spec.sim if not sim_changes else replace(spec.sim, **sim_changes)
        sim = HexapodSim(spec.morphology, spec.terrain(floor), cfg)
        g = genome.astype(np.float32).astype(float) if kw.pop("g32", False) and label else genome
        params = encoding_for(spec.controller, spec.symmetry).decode(g)
        ctl = make_controller(spec.controller, params, sim.control_dt)
        ctl = wrap(ctl, rng=rng, **kw)
        r = sim.rollout(ctl, 15.0, measure_legs=True)
        scores.append(round(r.fitness, 3)); t3.append(r.time_to_3m)
    return float(np.mean(scores)), scores, t3

out = {}
for name in ("race24-legs-forever", "race24-contact-seeded-forever"):
    spec, genome = load_champion(ROOT / "runs" / name)
    contact = "contact" in spec.controller
    out[name] = {}
    cases = [("baseline", {}, {}),
             ("genome_f32", {}, {"g32": True}),
             ("forward_f32", {}, {"f32": True}),
             ("delay40", {"control_delay": 0.04}, {}),
             ("delay20+f32+noise0.1" + ("+feet1" if contact else ""), {"control_delay": 0.02},
              {"f32": True, "imu_sigma": 0.1, "feet_delay": 1 if contact else 0})]
    for label, sc, kw in cases:
        t0 = time.time()
        kw2 = dict(kw)
        g32 = kw2.pop("g32", False)
        rng = np.random.default_rng(0)
        scores, t3 = [], []
        for floor in FLOORS:
            cfg = spec.sim if not sc else replace(spec.sim, **sc)
            sim = HexapodSim(spec.morphology, spec.terrain(floor), cfg)
            g = genome.astype(np.float32).astype(float) if g32 else genome
            params = encoding_for(spec.controller, spec.symmetry).decode(g)
            ctl = make_controller(spec.controller, params, sim.control_dt)
            ctl = wrap(ctl, rng=rng, **kw2)
            r = sim.rollout(ctl, 15.0, measure_legs=True)
            scores.append(round(r.fitness, 3)); t3.append(r.time_to_3m)
        m = float(np.mean(scores))
        out[name][label] = (m, scores, t3)
        print(f"{name} {label:28s} mean {m:6.3f} {scores} t3m {t3} ({time.time()-t0:.0f}s)", flush=True)
    OUT.write_text(json.dumps(out, indent=1))

# servo tracking of fast-l-robust on flat
spec, genome = load_champion(ROOT / "runs" / "fast-l-robust")
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
ctl = make_controller(spec.controller, params, sim.control_dt)
qadr = [sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
cmd, ang = [], []
def on_step(s):
    cmd.append(s.data.ctrl[s._actuators].copy()); ang.append(s.data.qpos[qadr].copy())
r = sim.rollout(ctl, 15.0, on_step=on_step, measure_legs=True)
cmd, ang = np.array(cmd)[150:], np.array(ang)[150:]
ratio = (ang.max(0) - ang.min(0)) / (cmd.max(0) - cmd.min(0))
lags = []
for j in range(12):
    c = cmd[:, j] - cmd[:, j].mean(); a = ang[:, j] - ang[:, j].mean()
    lags.append(max(range(0, 60), key=lambda L: np.dot(c[:len(c)-L], a[L:])) * 0.02)
print("fast-l-robust flat: fitness", round(r.fitness, 3), "t3m", r.time_to_3m, "freq", round(params.frequency, 3))
print("executed/commanded p-p ratio per joint", np.round(ratio, 2).tolist(), "mean", round(float(ratio.mean()), 3))
print("lag s per joint", np.round(lags, 2).tolist(), "mean", round(float(np.mean(lags)), 3))
out["fast-l-robust_servo_tracking"] = {"ratio": ratio.tolist(), "lag": lags, "fitness": r.fitness}
OUT.write_text(json.dumps(out, indent=1))
print("DONE")
