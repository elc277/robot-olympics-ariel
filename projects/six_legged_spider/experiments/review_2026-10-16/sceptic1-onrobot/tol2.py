"""Sceptic check 2: which fitness component the robot-side perturbations hit
(speed vs rules), a raw/fused accelerometer tilt instead of the exact gravity
vector, higher white noise, and IMU disconnected on the robot."""
import json, sys, time, types
from collections import deque
from dataclasses import replace
from pathlib import Path
import numpy as np, mujoco
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller, TILT_SCALE, GYRO_SCALE, HEADING_SCALE
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
OUT = Path(__file__).with_suffix(".json")

def wrap(ctl, rng, imu_sigma=0.0, feet_delay=0, f32=False, accel=None, imu_zero=False):
    orig_obs = ctl.observe
    q = deque(); st = {"v": None, "err": np.zeros(2)}
    def observe(self, sim):
        orig_obs(sim)
        if accel is not None:  # tilt from an accelerometer at the core, tau = accel (0 = raw)
            data, body = sim.data, sim.core_body
            R = data.xmat[body].reshape(3, 3)
            vel = np.zeros(6); mujoco.mj_objectVelocity(sim.model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
            v = vel[3:].copy()
            a = np.zeros(3) if st["v"] is None else (v - st["v"]) / sim.control_dt
            st["v"] = v
            f = R.T @ (a + np.array([0, 0, 9.81]))  # specific force in the body frame
            est = -f / np.linalg.norm(f)
            exact = R.T @ np.array([0.0, 0.0, -1.0])
            err = (est - exact)[:2]
            if accel > 0:  # complementary filter with an ideal gyro: error = low-passed accel error
                k = sim.control_dt / (accel + sim.control_dt)
                st["err"] = st["err"] + k * (err - st["err"]); err = st["err"]
            self._sensors[:2] = np.clip((exact[:2] + err) / TILT_SCALE, -1, 1)
        if imu_sigma:
            self._sensors = np.clip(self._sensors + rng.normal(0, imu_sigma, self._sensors.shape), -1, 1)
        if imu_zero:
            self._sensors = np.zeros_like(self._sensors)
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

def run(spec, genome, sc, kw, g32=False):
    rng = np.random.default_rng(0); rows = []
    for floor in FLOORS:
        cfg = spec.sim if not sc else replace(spec.sim, **sc)
        sim = HexapodSim(spec.morphology, spec.terrain(floor), cfg)
        g = genome.astype(np.float32).astype(float) if g32 else genome
        ctl = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(g), sim.control_dt)
        ctl = wrap(ctl, rng, **kw)
        r = sim.rollout(ctl, 15.0, measure_legs=True)
        rows.append(dict(floor=floor, fit=round(r.fitness, 2), fwd=round(r.forward, 2), lat=round(r.lateral, 2),
                         yaw=round(r.yaw, 2), t3m=r.time_to_3m, legs_close=round(r.legs_too_close, 3),
                         low=round(r.body_too_low, 3), min_gap_cm=round(100 * r.min_leg_gap, 1),
                         min_clear_cm=round(100 * r.min_clearance, 1), failed=r.failed))
    return rows

out = {}
for name in ("race24-legs-forever", "race24-contact-seeded-forever"):
    spec, genome = load_champion(ROOT / "runs" / name)
    contact = "contact" in spec.controller
    cases = [("baseline", {}, {}), ("genome_f32", {}, {"g32": True}), ("delay20", {"control_delay": 0.02}, {}),
             ("delay40", {"control_delay": 0.04}, {}),
             ("noise0.3", {}, {"imu_sigma": 0.3}), ("noise0.5", {}, {"imu_sigma": 0.5}),
             ("accel_raw", {}, {"accel": 0.0}), ("accel_cf0.5s", {}, {"accel": 0.5}), ("accel_cf2s", {}, {"accel": 2.0}),
             ("imu_zero+delay20+f32", {"control_delay": 0.02}, {"imu_zero": True, "f32": True})]
    if contact:
        cases.append(("feet_delay1+delay20+f32", {"control_delay": 0.02}, {"feet_delay": 1, "f32": True}))
    out[name] = {}
    for label, sc, kw in cases:
        kw = dict(kw); g32 = kw.pop("g32", False)
        t0 = time.time(); rows = run(spec, genome, sc, kw, g32)
        out[name][label] = rows
        m = np.mean([r["fit"] for r in rows])
        print(f"== {name} {label}: mean fit {m:.3f}  ({time.time()-t0:.0f}s)")
        for r in rows:
            print("   ", r)
        OUT.write_text(json.dumps(out, indent=1))
print("DONE")
