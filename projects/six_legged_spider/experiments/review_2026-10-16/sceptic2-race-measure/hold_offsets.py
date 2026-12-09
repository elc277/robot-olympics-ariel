"""Standing start, reviewer's literal definition: hold the gait's offset pose
(params.offset) for HOLD s, then start the gait; race clock from the go."""
import math, os, sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, NUM_JOINTS

class HoldOffset:
    def __init__(self, inner, centre, hold): self._inner, self._centre, self._hold = inner, centre, hold
    def __getattr__(self, n): return getattr(self._inner, n)
    def reset(self): self._inner.reset()
    def __call__(self, t): return self._centre if t < self._hold else self._inner(t - self._hold)

for run in sys.argv[1].split(","):
    for floor in sys.argv[2].split(","):
        for hold in (0.0, 2.0, 4.0):
            spec, genome = load_champion(ROOT / "runs" / run)
            params = encoding_for(spec.controller, spec.symmetry).decode(genome)
            sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
            inner = make_controller(spec.controller, params, sim.control_dt)
            centre = params.offset.reshape(NUM_JOINTS)
            ctrl = HoldOffset(inner, centre, hold) if hold else inner
            mujoco.mj_resetData(sim.model, sim.data); mujoco.mj_forward(sim.model, sim.data)
            fwd, _ = sim._heading(); p0 = sim.data.xpos[sim.core_body][:2].copy()
            rows = []
            sim.rollout(ctrl, 30.0 + hold, on_step=lambda s: rows.append((s.data.time, (s.data.xpos[s.core_body][:2]-p0)@fwd, s.leg_gap(), s.body_clearance(), s.data.xpos[s.core_body][2])), measure_legs=True)
            a = np.array(rows); t, f, gap, clr, z = a.T
            i_go = int(np.argmin(np.abs(t-hold))); f_go = f[i_go]; after = t > hold
            cross = np.flatnonzero(after & (f - f_go >= 3.0)); t3 = t[cross[0]] - hold if len(cross) else None
            held = (t > 0.5) & (t <= hold)
            i1 = int(np.argmin(np.abs(t-(hold+1))))
            print(f"{run:16s} {floor:9s} hold-offset {hold:.0f}s  3m-from-go {('DNF' if t3 is None else f'{t3:5.2f}')} s  fwd@go+1s {f[i1]-f_go:+.3f}  "
                  f"after go: minLeg {gap[after & (t > hold + 1)].min()*100:5.2f}cm minClr {clr[after & (t > hold + 1)].min()*100:5.2f}cm  "
                  + (f"held pose: z {z[held].mean():.3f} gap {gap[held].min()*100:5.2f}cm clr {clr[held].min()*100:5.2f}cm  offset deg {np.degrees(centre).round(0).tolist()}" if hold else f"z0 {z[0]:.3f}"), flush=True)
