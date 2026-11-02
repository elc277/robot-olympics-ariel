"""Sceptic check of the hip-amplitude cap opportunity: replay fast-l-robust with
scaled hip amplitudes / the pi/2 cap, with and without the slew limit, and
measure the executed hip swing to check the speed law."""
from __future__ import annotations
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
import os; os.chdir(Path(__file__).resolve().parent)
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim
from hexapod.morphology import joint_names

run = sys.argv[1]
floors = sys.argv[2].split(",")
which = sys.argv[3].split(",") if len(sys.argv) > 3 else None
spec, genome = load_champion(PROJECT / "runs" / run)
base = encoding_for(spec.controller, spec.symmetry).decode(genome)
is_cpg = spec.controller == "oscillator"
HALF = np.pi / 2

def mod(hip=None, cap=None, zero_off=False, freq=1.0):
    p = base
    a = p.amplitude.copy()
    if hip is not None:
        a[:, 0] *= hip
    if cap is not None:
        a[:, 0] = np.minimum(a[:, 0] * 10, cap)  # pin the hips at the cap
    o = p.offset.copy()
    if zero_off:
        o[:, 0] = 0.0
    return replace(p, amplitude=a, offset=o, frequency=p.frequency * freq)

noslew = replace(spec.sim, max_joint_speed=None)
variants = [("baseline", spec.sim, base), ("no slew", noslew, base)]
if is_cpg:
    variants += [
        ("slew + hip pi/2 off0", spec.sim, mod(cap=HALF, zero_off=True)),
        ("no slew + hip x1.1", noslew, mod(hip=1.1)),
        ("no slew + hip x1.15", noslew, mod(hip=1.15)),
        ("no slew + hip x1.2", noslew, mod(hip=1.2)),
        ("no slew + hip pi/2 keep off", noslew, mod(cap=HALF)),
        ("no slew + hip pi/2 off0", noslew, mod(cap=HALF, zero_off=True)),
        ("no slew + hip pi/2 off0 f1.15", noslew, mod(cap=HALF, zero_off=True, freq=1.15)),
        ("no slew + hip pi/2 off0 f1.3", noslew, mod(cap=HALF, zero_off=True, freq=1.3)),
        ("no slew + hip pi/2 off0 f1.5", noslew, mod(cap=HALF, zero_off=True, freq=1.5)),
        ("no slew + hip x1.2 f1.15", noslew, mod(hip=1.2, freq=1.15)),
        ("slew + hip x1.2 f1.15", spec.sim, mod(hip=1.2, freq=1.15)),
        ("slew + hip pi/2 keep off", spec.sim, mod(cap=HALF)),
        ("no slew + hip pi/2 keep off f1.2", noslew, mod(cap=HALF, freq=1.2)),
        ("no slew + hip pi/2 keep off f1.3", noslew, mod(cap=HALF, freq=1.3)),
    ]
if which:
    variants = [v for v in variants if v[0] in which]
hips = [i for i, n in enumerate(joint_names()) if n.endswith("_hip")]
sims = {}
for name, sim_cfg, params in variants:
    row = {"run": run, "variant": name}
    for floor in floors:
        key = (floor, id(sim_cfg))
        if key not in sims:
            sims[key] = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_cfg)
        sim = sims[key]
        qadr = [sim.model.joint(f"robot-{j}_servo").qposadr[0] if False else None for j in joint_names()]
        from hexapod.simulation import ROBOT_PREFIX
        qadr = [sim.model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()]
        trace = []
        def on_step(s):
            trace.append((s.data.time, s.data.qpos[qadr].copy(), s.data.xpos[s.core_body][:2].copy()))
        controller = make_controller(spec.controller, params, sim.control_dt)
        r = sim.rollout(controller, 30.0, on_step=on_step, measure_legs=True)
        q = np.array([t[1] for t in trace]); pos = np.array([t[2] for t in trace])
        n5, n15 = 250, 750
        hip_p2p = (q[n5:, hips].max(0) - q[n5:, hips].min(0))
        lo, hi = sim.command_range
        cmd_p2p = (hi - lo)[hips]
        v = float(np.linalg.norm(pos[n15] - pos[n5]) / 10.0)
        row[floor] = {
            "t3m": r.time_to_3m, "fwd30": round(r.forward, 3), "fit30": round(r.fitness, 3),
            "v_5_15": round(v, 3), "lat": round(r.lateral, 3), "yaw_deg": round(float(np.degrees(r.yaw)), 1),
            "gap_cm": round((r.min_leg_gap or 0) * 100, 2), "legs_close": round(r.legs_too_close, 4),
            "clr_cm": round(r.min_clearance * 100, 2), "too_low": round(r.body_too_low, 4), "failed": r.failed,
            "hip_exec_p2p_rad": [round(float(x), 3) for x in hip_p2p],
            "hip_cmd_p2p_rad": [round(float(x), 3) for x in cmd_p2p],
        }
    print(json.dumps(row), flush=True)
