"""How fragile is the champion to the initial pose? Spawn pose with a different
drop height, or small random joint offsets, fast-l-robust and race24-legs-forever on flat."""
import os, sys
from pathlib import Path
import mujoco, numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

def go(run_name, drop_cm=None, joint_sd=0.0, seed=0):
    spec, genome = load_champion(ROOT / "runs" / run_name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), spec.sim)
    model = sim.model
    free = int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
    zadr = model.jnt_qposadr[free] + 2
    qadr = model.jnt_qposadr[model.actuator_trnid[sim._actuators, 0]]
    if drop_cm is not None:
        model.qpos0[zadr] += (drop_cm - 1.0) / 100  # ARIEL spawns the lowest point 1 cm up
    if joint_sd:
        model.qpos0[qadr] += np.random.default_rng(seed).normal(0, joint_sd, len(qadr))
    rows = []
    core = sim.core_body
    def on_step(s):
        rows.append((s.data.time, s.leg_gap(), s.body_clearance()))
    res = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, on_step=on_step, measure_legs=True)
    a = np.array(rows); t, gap, clr = a.T
    before = t <= (res.time_to_3m or 30.0)
    return res.time_to_3m, res.forward if hasattr(res, "forward") else None, gap[before].min()*100, clr[(t > 1) & before].min()*100

for run in ("fast-l-robust", "race24-legs-forever"):
    for drop in (0.0, 1.0, 2.0, 3.0, 5.0):
        t3, _, g, c = go(run, drop_cm=drop)
        print(f"{run:20s} drop {drop:3.1f} cm            3m {'-' if t3 is None else f'{t3:6.2f}'} s  min leg gap to 3m {g:5.1f} cm  min clr (1s..3m) {c:4.1f} cm", flush=True)
    for sd in (0.05, 0.1, 0.2):
        for seed in range(3):
            t3, _, g, c = go(run, joint_sd=sd, seed=seed)
            print(f"{run:20s} joint noise sd {sd:4.2f} rad s{seed} 3m {'-' if t3 is None else f'{t3:6.2f}'} s  min leg gap to 3m {g:5.1f} cm  min clr (1s..3m) {c:4.1f} cm", flush=True)
