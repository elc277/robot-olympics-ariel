"""Hand-tuned baselines on the fast-l race body: the code's prior, and a tiny
hand grid a person could set from the champions' common pattern."""
from pathlib import Path
import json, sys, itertools, math
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim
from hexapod.controller import GaitEncoding, GaitParams, OscillatorController, TRIPOD_PHASE
from hexapod.replay import load_champion
from hexapod.morphology import NUM_LEGS

spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
sims = {f: HexapodSim(spec.morphology, spec.terrain(f), spec.sim) for f in ("flat", "linoleum", "carpet", "rugged_carpet")}
enc = GaitEncoding("bilateral")

def gait(freq, duty, knee_lag, hip_amp, knee_amp, hip_off, knee_off):
    return GaitParams(frequency=freq, duty=duty, leg_phase=TRIPOD_PHASE.copy(),
                      knee_lag=np.full(NUM_LEGS, knee_lag),
                      amplitude=np.tile([hip_amp, knee_amp], (NUM_LEGS, 1)).astype(float),
                      offset=np.tile([hip_off, knee_off], (NUM_LEGS, 1)).astype(float))

def score(params, floors, race=False):
    out = {}
    for f in floors:
        r = sims[f].rollout(OscillatorController(params), 30.0 if race else 15.0, measure_legs=True)
        out[f] = dict(fitness=round(r.fitness, 3), forward=round(r.forward, 3), t3m=r.time_to_3m,
                      legs_cm=round((r.min_leg_gap or 0) * 100, 1), clear_cm=round(r.min_clearance * 100, 1), failed=r.failed)
    return out

prior = enc.decode(enc.prior())
print("PRIOR (code's hand-made tripod, 0.8 Hz, hip 0.5, knee 0.7):", json.dumps(score(prior, list(sims), race=True)))
champ = enc.decode(genome)
print("CHAMPION fast-l-robust (steering on in spec):", json.dumps(score(champ, list(sims), race=True)))
# A hand grid: 7 numbers a person would set from what every champion shares.
best = None
grid = itertools.product([0.7, 0.9, 1.1], [0.5], [math.pi, 2.2], [1.0, 1.3], [1.0, 1.4], [0.0], [-0.6, -0.9])
rows = []
for g in grid:
    p = gait(*g); r = sims["flat"].rollout(OscillatorController(p), 15.0, measure_legs=True)
    rows.append((r.fitness, g, r.forward, (r.min_leg_gap or 0) * 100, r.min_clearance * 100))
rows.sort(reverse=True)
print("HAND GRID top 5 on flat (fitness, (f, duty, knee_lag, hip_amp, knee_amp, hip_off, knee_off), forward, legs cm, clear cm):")
for row in rows[:5]: print("  ", json.dumps([round(row[0],3), row[1], round(row[2],3), round(row[3],1), round(row[4],1)]))
p = gait(*rows[0][1])
print("HAND BEST on all floors (30 s race):", json.dumps(score(p, list(sims), race=True)))
