"""Read-only: race24-legs-forever champion with IMU hard-wired to 0 (a blind
deployment of the existing network) in 30 s races on the four floors, plus
per-channel IMU noise at realistic levels (15 s fitness)."""
import json, sys, types
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")

def wrap(ctl, mode, rng, level=0.0):
    orig = ctl.observe
    def observe(self, sim):
        orig(sim)
        s = self._sensors
        if mode == "imu_zero":
            self._sensors = np.zeros_like(s)
        elif mode == "tilt_noise":
            s[:2] += rng.normal(0, level, 2); self._sensors = np.clip(s, -1, 1)
        elif mode == "gyro_noise":
            s[2:5] += rng.normal(0, level, 3); self._sensors = np.clip(s, -1, 1)
        elif mode == "heading_noise":
            s[5] += rng.normal(0, level); self._sensors = np.clip(s, -1, 1)
        elif mode == "tilt_bias":
            s[:2] += level; self._sensors = np.clip(s, -1, 1)
    ctl.observe = types.MethodType(observe, ctl); return ctl

def run(spec, genome, floor, mode, seconds, level=0.0, seed=0):
    rng = np.random.default_rng(seed)
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(genome), sim.control_dt)
    if mode != "baseline": ctl = wrap(ctl, mode, rng, level)
    r = sim.rollout(ctl, seconds, measure_legs=True)
    return {"floor": floor, "fitness": round(r.fitness, 3), "t3m": r.time_to_3m, "forward": round(r.forward, 2),
            "lateral": round(r.lateral, 3), "yaw_deg": round(float(np.degrees(r.yaw)), 1),
            "min_leg_gap_cm": round(100 * (r.min_leg_gap if r.min_leg_gap is not None else np.nan), 1),
            "legs_too_close_%": round(100 * r.legs_too_close, 1), "min_clear_cm": round(100 * r.min_clearance, 1),
            "body_too_low_%": round(100 * r.body_too_low, 1), "upright": bool(r.upright), "failed": bool(r.failed)}

name = sys.argv[1] if len(sys.argv) > 1 else "race24-legs-forever"
spec, genome = load_champion(ROOT / "runs" / name)
out = {}
print(f"=== {name} {spec.controller}")
for mode in ("baseline", "imu_zero"):
    out[mode + "_30s"] = [run(spec, genome, f, mode, 30.0) for f in FLOORS]
    for r in out[mode + "_30s"]: print(mode, "30s", r)
tests = [("tilt_noise", 0.1), ("tilt_noise", 0.3), ("gyro_noise", 0.02), ("gyro_noise", 0.1), ("heading_noise", 0.05), ("tilt_bias", 0.3)]
for mode, lvl in tests:
    rs = [run(spec, genome, f, mode, 15.0, lvl) for f in FLOORS]
    m = float(np.mean([r["fitness"] for r in rs]))
    out[f"{mode}@{lvl}"] = (m, [r["fitness"] for r in rs])
    print(f"{mode}@{lvl}: mean {m:.2f} {[r['fitness'] for r in rs]}")
Path(f"blind_race_{name}.json").write_text(json.dumps(out, indent=1))
