import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim
from dataclasses import replace

class Probe:
    def __init__(self, inner):
        self.inner = inner; self.qvel = []; self.wanted = []
    def observe(self, sim):
        self.qvel.append(np.abs(sim.data.qvel[sim._servo_dofs]).copy())
    def reset(self):
        self.inner.reset()
    def __getattr__(self, name):
        return getattr(self.inner, name)
    def __call__(self, t):
        w = np.asarray(self.inner(t), dtype=float); self.wanted.append(w.copy()); return w

for run in sys.argv[1:]:
    spec, genome = load_champion(Path(run))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for label, sim_cfg in (("slew", spec.sim), ("noslew", replace(spec.sim, max_joint_speed=None))):
        sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), sim_cfg)
        probe = Probe(make_controller(spec.controller, params, sim.control_dt))
        r = sim.rollout(probe, 30.0, measure_legs=True)
        qv = np.array(probe.qvel)[50:]  # after stand-up
        w = np.clip(np.array(probe.wanted), -np.pi/2, np.pi/2)
        max_delta = 5.817764173314432 * sim.control_dt
        # replay the slew limiter on the wanted sequence (steering ignored: yaw ~ 1 deg)
        tgt = np.zeros(w.shape[1]); active = 0; n = 0
        for row in w[50:]:
            new = np.clip(row, tgt - max_delta, tgt + max_delta)
            active += int(np.any(np.abs(row - tgt) > max_delta + 1e-12)); n += 1; tgt = new
        slopes = np.abs(np.diff(w[50:], axis=0)) / sim.control_dt
        print(f"{run} [{label}] 3m={r.time_to_3m} fwd={r.forward:.3f} legs={r.min_leg_gap*100:.2f}cm clear={r.min_clearance*100:.2f}cm "
              f"| joint |qvel| p99={np.percentile(qv,99):.2f} max={qv.max():.2f} rad/s "
              f"| command slope p99={np.percentile(slopes,99):.1f} max={slopes.max():.1f} rad/s "
              f"| ticks with any joint over 5.8 rad/s command slope: {active/n*100:.0f}% (per-joint: {np.mean(slopes>5.8177)*100:.0f}%)")
