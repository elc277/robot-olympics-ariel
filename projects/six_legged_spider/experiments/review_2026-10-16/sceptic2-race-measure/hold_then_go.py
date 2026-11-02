"""Standing start as a warm-up hold: the controller's first command is held
for HOLD seconds (clock stopped), then the gait starts and the race clock
runs from the 'go'.  Also prints commanded vs executed joint angles."""
import math, os, sys, time
from pathlib import Path
import mujoco, numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

RUNS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["fast-l-robust", "race24-legs-forever", "race24-cpg"]
FLOORS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["flat", "linoleum"]
HOLDS = [float(h) for h in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 2.0]


class Hold:
    def __init__(self, inner, hold):
        self._inner, self._hold = inner, hold
    def __getattr__(self, name):
        return getattr(self._inner, name)
    def reset(self):
        self._inner.reset()
    def __call__(self, t):
        return self._inner(max(0.0, t - self._hold))


def run_one(run, floor, hold):
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    inner = make_controller(spec.controller, params, sim.control_dt)
    ctrl = Hold(inner, hold) if hold > 0 else inner
    model, data = sim.model, sim.data
    mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
    fwd, _ = sim._heading(); p0 = data.xpos[sim.core_body][:2].copy()
    joints = model.actuator_trnid[sim._actuators, 0]
    qadr = model.jnt_qposadr[joints]
    rows = []
    def on_step(s):
        d = s.data
        rows.append((d.time, (d.xpos[s.core_body][:2] - p0) @ fwd, d.xpos[s.core_body][2],
                     s.leg_gap(), s.body_clearance(), *(s.servo_signs * d.qpos[qadr]), *(d.ctrl[s._actuators] * s.servo_signs)))
    res = sim.rollout(ctrl, 30.0 + hold if 30.0 + hold <= 38.5 else 30.0, on_step=on_step, measure_legs=True)
    a = np.array(rows)
    t, f, z, gap, clr = a[:, :5].T
    q = a[:, 5:17]; c = a[:, 17:29]
    i_go = int(np.argmin(np.abs(t - hold)))
    f_go = f[i_go]
    after = t > hold
    cross = np.flatnonzero(after & (f - f_go >= 3.0))
    t3 = float(t[cross[0]] - hold) if len(cross) else None
    i1 = int(np.argmin(np.abs(t - (hold + 1.0)))); i2 = int(np.argmin(np.abs(t - (hold + 2.0))))
    steady = t > hold + 5.0
    exec_amp = (q[steady].max(0) - q[steady].min(0)) / 2
    cmd_amp = (c[steady].max(0) - c[steady].min(0)) / 2
    ratio = np.where(cmd_amp > 1e-6, exec_amp / np.maximum(cmd_amp, 1e-6), np.nan)
    before_go = (t <= hold) & (t > 0.5)
    print(f"{run:26s} {floor:9s} hold {hold:3.1f}s  3m-from-go {('DNF' if t3 is None else f'{t3:5.2f}')} s  "
          f"fwd@go+1s {f[i1]-f_go:+.3f} +2s {f[i2]-f_go:+.3f}  "
          f"minLeg after go {gap[after].min()*100:5.2f}cm  minClr after go {clr[after].min()*100:5.2f}cm  "
          + (f"held pose: z {z[before_go].mean():.3f} gap {gap[before_go].min()*100:5.2f}cm clr {clr[before_go].min()*100:5.2f}cm  " if hold > 0 else f"core z0 {z[0]:.3f}  ")
          + f"exec/cmd amp hips {np.nanmean(ratio[0::2]):.2f} knees {np.nanmean(ratio[1::2]):.2f} "
          f"(cmd amp deg hips {np.degrees(cmd_amp[0::2]).mean():.0f} knees {np.degrees(cmd_amp[1::2]).mean():.0f}; "
          f"exec deg hips {np.degrees(exec_amp[0::2]).mean():.0f} knees {np.degrees(exec_amp[1::2]).mean():.0f})  "
          f"c0 deg {np.degrees(c[0]).round(0).tolist()}  q@go deg {np.degrees(q[i_go]).round(0).tolist()}", flush=True)


for run in RUNS:
    for floor in FLOORS:
        for hold in HOLDS:
            run_one(run, floor, hold)
