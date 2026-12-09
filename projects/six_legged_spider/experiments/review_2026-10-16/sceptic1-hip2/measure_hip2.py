"""Executed hip angle: single hip (fast-l body) vs hip+hip2 chain (16-servo variant, outer legs) vs the
single-hip middle legs in the same 16-servo run. Read-only on runs/."""
import sys, json, math
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic")
import double_hip as DH
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.morphology import LEG_NAMES

spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
cfg = replace(spec.sim, steering_gain=0.0)
OUTER = ("L1", "R1", "L3", "R3")

def measure(label, legs, upper, spine, g2, floor="flat"):
    DH.DOUBLE["legs"] = legs
    sim = HexapodSim(replace(spec.morphology, upper_leg_bricks=upper, spine_spacer_bricks=spine), spec.terrain(floor), cfg)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    if legs:
        drv = DH.Hip2Driver(ctrl, sim, g2, 1.0); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
    m = sim.model
    q1 = {leg: m.joint(f"robot1_{leg}_hip_servo").qposadr[0] for leg in LEG_NAMES}
    q2 = {leg: m.joint(f"robot1_{leg}_hip2_servo").qposadr[0] for leg in legs}
    rec = {"t": [], "q1": [], "q2": []}
    def on_step(s):
        rec["t"].append(s.data.time)
        rec["q1"].append([s.data.qpos[q1[l]] for l in LEG_NAMES])
        rec["q2"].append([s.data.qpos[q2[l]] if l in q2 else 0.0 for l in LEG_NAMES])
    r = sim.rollout(ctrl, 15.0, on_step=on_step, measure_legs=True)
    t = np.array(rec["t"]); Q1 = np.array(rec["q1"]); Q2 = np.array(rec["q2"])
    w = t >= 5.0
    p2p1 = Q1[w].max(0) - Q1[w].min(0); p2p2 = Q2[w].max(0) - Q2[w].min(0); p2ps = (Q1 + Q2)[w].max(0) - (Q1 + Q2)[w].min(0)
    # commanded p2p: hip amplitude x2 (before slew)
    cmd = 2 * params.amplitude[:, 0]
    out = dict(label=label, floor=floor, forward15=round(r.forward, 3), fitness=round(r.fitness, 3),
               hip_cmd_p2p=[round(x, 3) for x in cmd], hip1_exec_p2p=[round(x, 3) for x in p2p1],
               hip2_exec_p2p=[round(x, 3) for x in p2p2], chain_exec_p2p=[round(x, 3) for x in p2ps],
               chain_over_cmd=[round(a / b, 3) for a, b in zip(p2ps, cmd)],
               legs_cm=round((r.min_leg_gap or 0) * 100, 2), clear_cm=round(r.min_clearance * 100, 2))
    print(json.dumps(out)); sys.stdout.flush()

measure("fast-l (12 servos, 2 thigh, 2 spine)", (), 2, 2, 0)
measure("16 servos: hip2 outer, 1 thigh, 3 spine, g2=1", OUTER, 1, 3, 1.0)
measure("16 servos: hip2 outer, 1 thigh, 3 spine, g2=1", OUTER, 1, 3, 1.0, floor="linoleum")
measure("16 servos: hip2 outer, 1 thigh, 3 spine, g2=1", OUTER, 1, 3, 1.0, floor="carpet")
