import os, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT)); os.chdir(PROJECT)
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

run = sys.argv[1] if len(sys.argv) > 1 else "fast-l-robust"
floor = sys.argv[2] if len(sys.argv) > 2 else "flat"
spec, genome = load_champion(PROJECT / "runs" / run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
if hasattr(params, "frequency"):
    print("frequency Hz", params.frequency, "hip amp rad", np.round(params.amplitude[:, 0], 3), "knee amp rad", np.round(params.amplitude[:, 1], 3))
    print("analytic peak command slope 2*pi*f*A: hip", np.round(2*np.pi*params.frequency*params.amplitude[:, 0], 2), "knee", np.round(2*np.pi*params.frequency*params.amplitude[:, 1], 2))
limit = spec.sim.max_joint_speed
print("max_joint_speed", limit, "rad/s; per 50 Hz tick", limit * spec.sim.control_hz ** -1)
for label, cfg in [("WITH limiter", spec.sim), ("NO limiter", replace(spec.sim, max_joint_speed=None))]:
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), cfg)
    dofs = sim._servo_dofs
    qadr = sim.model.jnt_qposadr[sim.model.dof_jntid[dofs]]
    cmds, qv, qp = [], [], []
    orig = sim._advance
    def rec(segments, _o=orig, _s=sim):
        cmds.append(np.array(segments[0][0], dtype=float).copy()); _o(segments)
        qv.append(_s.data.qvel[dofs].copy()); qp.append(_s.data.qpos[qadr].copy())
    sim._advance = rec
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(ctrl, 30.0, measure_legs=True)
    cmds, qv, qp = map(np.array, (cmds, qv, qp))
    slope = np.abs(np.diff(cmds, axis=0)) / sim.control_dt
    print(f"{label}: 3 m in {r.time_to_3m} s, forward30 {r.forward:.3f}, legs {r.min_leg_gap*100:.2f} cm, clear {r.min_clearance*100:.2f} cm, lateral {r.lateral:.3f}, failed {r.failed}")
    print(f"   command slope p99 {np.percentile(slope, 99):.2f} max {slope.max():.2f} rad/s;", end=" ")
    at = slope >= limit * (1 - 1e-6)
    print(f"ticks with any joint at/over 5.8 rad/s: {at.any(axis=1).mean()*100:.1f}%  per joint %: {np.round(at.mean(axis=0)*100).astype(int)}")
    print(f"   joint speed |qvel| p99 {np.percentile(np.abs(qv), 99):.2f} max {np.abs(qv).max():.2f} rad/s")
    s = slice(250, None)
    print(f"   command p2p (t>5s) hip {np.round(cmds[s, 0::2].max(0)-cmds[s, 0::2].min(0), 2)} knee {np.round(cmds[s, 1::2].max(0)-cmds[s, 1::2].min(0), 2)}")
    print(f"   actual  p2p (t>5s) hip {np.round(qp[s, 0::2].max(0)-qp[s, 0::2].min(0), 2)} knee {np.round(qp[s, 1::2].max(0)-qp[s, 1::2].min(0), 2)}")
