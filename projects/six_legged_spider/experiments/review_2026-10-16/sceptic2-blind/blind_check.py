"""Sceptic check of the 'neural-legs-blind' proposal (read-only).

1. How big are race24-legs-forever's IMU input weights vs the rest?
2. A blind network with the champion's weights == the champion with IMU
   inputs zeroed (zero input x any weight = 0). Race it 30 s on all four
   floors: time to 3 m, lateral at the 3 m crossing, drift/yaw at 30 s,
   leg gap, body clearance. Compare with the IMU on.
3. Slow IMU errors (bias), which a real fused tilt estimate has, vs the
   white noise the other reviewer used: tilt bias +-0.3 (about 0.9 deg),
   gyro-z bias 0.2 (0.1 rad/s), heading bias 0.4 (0.1 rad).
"""
import json, sys, types, time
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
name = "race24-legs-forever"
spec, genome = load_champion(ROOT / "runs" / name)
enc = encoding_for(spec.controller, spec.symmetry)
params = enc.decode(genome)
names = enc.input_names
w = params.w_in  # (8, 19)
print("input_names:", names)
imu = [i for i, n in enumerate(names) if n.startswith("imu")]
cmd = [i for i, n in enumerate(names) if n.endswith("_hip") or n.endswith("_knee")]
rows = [i for i, n in enumerate(names) if n.startswith("row")]
clk = [i for i, n in enumerate(names) if n.startswith("clock")]
col = np.abs(w).sum(axis=0)
print("sum|w_in| per input column:")
for i, n in enumerate(names):
    print(f"  {n:14s} {col[i]:6.2f}")
print(f"group totals: imu {col[imu].sum():.2f} cmd {col[cmd].sum():.2f} row {col[rows].sum():.2f} clock {col[clk].sum():.2f}")
print("|w_in| max per group: imu %.2f cmd %.2f clock %.2f" % (np.abs(w[:, imu]).max(), np.abs(w[:, cmd]).max(), np.abs(w[:, clk]).max()))

def wrap(ctl, mode, bias=None):
    original = ctl.observe
    def observe(self, sim):
        original(sim)
        if mode == "imu_zero":
            self._sensors = np.zeros_like(self._sensors)
        elif mode == "bias":
            self._sensors = np.clip(self._sensors + bias, -1, 1)
    ctl.observe = types.MethodType(observe, ctl)
    return ctl

def run(floor, mode, duration, bias=None):
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = make_controller(spec.controller, enc.decode(genome), sim.control_dt)
    if mode != "baseline":
        ctl = wrap(ctl, mode, bias)
    rec = {"t": [], "p": []}
    head = {}
    def on_step(s):
        if "fwd" not in head:
            R = s.data.xmat[s.core_body].reshape(3, 3)
            head["fwd"] = R[:2, 1] / np.linalg.norm(R[:2, 1])
            head["p0"] = s.data.xpos[s.core_body][:2].copy()
        rec["t"].append(s.data.time); rec["p"].append(s.data.xpos[s.core_body][:2].copy())
    r = sim.rollout(ctl, duration, on_step=on_step, measure_legs=True)
    p = np.array(rec["p"]) - head["p0"]; fwd = head["fwd"]; left = np.array([-fwd[1], fwd[0]])
    f = p @ fwd; l = p @ left; t = np.array(rec["t"])
    i3 = np.argmax(f >= 3.0) if (f >= 3.0).any() else None
    lat3 = float(l[i3]) if i3 is not None else None
    maxabs_lat_to3 = float(np.abs(l[: i3 + 1]).max()) if i3 is not None else float(np.abs(l).max())
    return dict(fitness=round(r.fitness, 3), forward=round(r.forward, 3), t3m=r.time_to_3m,
                lateral_at_3m=None if lat3 is None else round(lat3, 3),
                max_abs_lateral_to_3m=round(maxabs_lat_to3, 3),
                lateral_end=round(r.lateral, 3), yaw_deg_end=round(np.degrees(r.yaw), 1),
                min_leg_gap_cm=None if r.min_leg_gap is None else round(100 * r.min_leg_gap, 2),
                legs_too_close=round(r.legs_too_close, 4), min_clear_cm=round(100 * r.min_clearance, 2),
                body_too_low=round(r.body_too_low, 4), upright=r.upright, failed=r.failed)

out = {}
t0 = time.time()
for mode in ("baseline", "imu_zero"):
    out[mode + "@30s"] = {}
    for floor in FLOORS:
        res = run(floor, mode, 30.0)
        out[mode + "@30s"][floor] = res
        print(f"{mode:9s} 30s {floor:14s} {res}")
print("elapsed", round(time.time() - t0), "s")
# 15 s fitness with slow IMU errors (bias), 4 floors each
biases = {
    "tilt_x+0.3": np.array([0.3, 0, 0, 0, 0, 0.0]), "tilt_x-0.3": np.array([-0.3, 0, 0, 0, 0, 0.0]),
    "tilt_y+0.3": np.array([0, 0.3, 0, 0, 0, 0.0]), "tilt_y-0.3": np.array([0, -0.3, 0, 0, 0, 0.0]),
    "gyro_z+0.2": np.array([0, 0, 0, 0, 0.2, 0.0]), "heading+0.4": np.array([0, 0, 0, 0, 0, 0.4]),
}
for label, b in biases.items():
    scores = []
    for floor in FLOORS:
        res = run(floor, "bias", 15.0, bias=b)
        scores.append(res["fitness"])
    out["bias15s:" + label] = dict(mean=round(float(np.mean(scores)), 3), per_floor=scores)
    print(f"bias {label:12s} mean {np.mean(scores):6.2f} {scores}")
print("elapsed", round(time.time() - t0), "s")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
