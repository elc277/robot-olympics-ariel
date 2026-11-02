"""Knee moment arm measured at the actual foot/floor contact points (5-15 s)."""
import sys, json
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.morphology import LEG_NAMES
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import ROBOT_PREFIX, HexapodSim
run, floor = sys.argv[1], sys.argv[2]
spec, genome = load_champion(PROJECT / "runs" / run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
knee_j = [sim.model.joint(f"{ROBOT_PREFIX}{leg}_knee_servo").id for leg in LEG_NAMES]
feet = list(sim._feet)
levers, nlegs = [], []
def on_step(s):
    if not (5.0 <= s.data.time <= 15.0): return
    d = s.data; n = d.ncon
    legs_down = set()
    for c in range(n):
        g1, g2 = d.contact.geom1[c], d.contact.geom2[c]
        other = g2 if g1 == s._floor else (g1 if g2 == s._floor else None)
        if other is None or other not in feet: continue
        li = feet.index(other); legs_down.add(li)
        j = knee_j[li]; axis = d.xaxis[j] / np.linalg.norm(d.xaxis[j])
        r = d.contact.pos[c] - d.xanchor[j]
        levers.append(abs(axis @ np.cross(r, np.array([0, 0, 1.0]))))
    nlegs.append(len(legs_down))
controller = make_controller(spec.controller, params, sim.control_dt)
sim.rollout(controller, 15.0, on_step=on_step)
lv = np.array(levers); nl = np.array(nlegs)
m = 3.76
print(json.dumps({"run": run, "floor": floor, "contact_lever_p50": round(float(np.median(lv)), 4),
  "contact_lever_p10_p90": [round(float(np.percentile(lv, 10)), 4), round(float(np.percentile(lv, 90)), 4)],
  "legs_in_contact_mean": round(float(nl.mean()), 2),
  "static_torque_3legs_at_p50_lever": round(m * 9.81 / 3 * float(np.median(lv)), 3)}))
