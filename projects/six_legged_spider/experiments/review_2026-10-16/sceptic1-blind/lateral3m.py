"""Read-only: lateral offset and yaw at the 3 m crossing, baseline vs IMU zeroed."""
import sys, types
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
name = sys.argv[1] if len(sys.argv) > 1 else "race24-legs-forever"
spec, genome = load_champion(ROOT / "runs" / name)
for mode in ("baseline", "imu_zero"):
    for floor in FLOORS:
        sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
        ctl = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(genome), sim.control_dt)
        if mode == "imu_zero":
            orig = ctl.observe
            def observe(self, sim):
                orig(sim); self._sensors = np.zeros_like(self._sensors)
            ctl.observe = types.MethodType(observe, ctl)
        rec = []
        def on_step(s):
            rec.append((s.data.time, s.data.xpos[s.core_body].copy(), s.data.xmat[s.core_body].reshape(3, 3).copy()))
        r = sim.rollout(ctl, 15.0, on_step=on_step, measure_legs=True)
        t0, p0, R0 = rec[0]
        fwd = R0[:2, 1] / np.linalg.norm(R0[:2, 1]); left = np.array([-fwd[1], fwd[0]])
        hit = None
        for t, p, R in rec:
            d = p[:2] - p0[:2]
            if d @ fwd >= 3.0:
                hit = (t, d @ left, np.degrees(np.arctan2((R[:2, 1] @ left), (R[:2, 1] @ fwd)))); break
        print(f"{mode:9s} {floor:14s} t3m(rollout)={r.time_to_3m} at3m: t={hit[0]:.2f} lateral={hit[1]:+.3f} m yaw={hit[2]:+.1f} deg | 15s lateral={r.lateral:+.3f} fitness={r.fitness:.2f}")
