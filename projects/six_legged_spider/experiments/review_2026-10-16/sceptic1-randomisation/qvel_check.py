"""Read-only: peak joint speed actually reached by the champions, vs max_joint_speed."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.calibration import Calibration
from hexapod.report import load_champion, terrain_for
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller

class Probe:
    def __init__(self, inner): self.inner = inner; self.peak = 0.0; self.p99 = []; self.inner_obs = getattr(inner, "observe", None)
    def observe(self, sim):
        v = np.abs(sim.data.qvel[sim._servo_dofs]); self.peak = max(self.peak, float(v.max())); self.p99.append(float(v.max()))
        if self.inner_obs: self.inner_obs(sim)
    def __call__(self, t): return self.inner(t)
    def __getattr__(self, k): return getattr(self.inner, k)

for run, cal in [("runs/fast-l-robust", None), ("runs/race24-legs-forever", None),
                 ("runs/speed-geared-knee45-thigh2-spine2", Calibration(sim={"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32, "servo_armature": 0.005, "servo_frictionloss": 0.1}, terrain_friction={}, source="geared"))]:
    spec, genome = load_champion(ROOT / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim_config = spec.sim if cal is None else cal.apply_to_sim(spec.sim)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat", cal), sim_config)
    probe = Probe(make_controller(spec.controller, params, sim.control_dt))
    r = sim.rollout(probe, 15.0, measure_legs=True)
    p = np.array(probe.p99)
    print(f"{run:45s} max_joint_speed {sim_config.max_joint_speed:.2f} torque_limit {sim_config.servo_torque_limit}  peak |qvel| {probe.peak:.2f} rad/s, 99th pct of per-step peaks {np.percentile(p,99):.2f}, median {np.median(p):.2f}; 3 m {r.time_to_3m}")
