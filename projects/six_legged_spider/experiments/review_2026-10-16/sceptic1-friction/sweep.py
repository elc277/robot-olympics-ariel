"""Friction / payload sensitivity of the race controller fast-l-robust (read-only)."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import RACE_SECONDS, load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
OUT = Path(__file__).resolve().parent
spec, genome = load_champion(ROOT / "runs/fast-l-robust")
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
rows = []
def race(floor, friction=None, payload=0.0, duration=RACE_SECONDS):
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    sc = Scenario(friction_scale=1.0 if friction is None else friction / sim.terrain.friction,
                  extra_payload=payload)
    t0 = time.time()
    r = sim.rollout(ctrl, duration, scenario=sc, measure_legs=True)
    row = dict(floor=floor, friction=sim.terrain.friction if friction is None else friction,
               payload=payload, t3m=r.time_to_3m, forward=round(r.forward, 3),
               lateral=round(r.lateral, 3), min_leg_gap=None if r.min_leg_gap is None else round(r.min_leg_gap, 4),
               body_too_low=round(r.body_too_low, 3), legs_too_close=round(r.legs_too_close, 3),
               failed=r.failed, wall=round(time.time() - t0, 1))
    print(row, flush=True); rows.append(row)
for mu in (0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
    race("linoleum", mu)
for mu in (0.4, 0.6, 0.9, 1.2, 1.5):
    race("carpet", mu)
for mu in (0.6, 0.9, 1.2):
    race("rugged_carpet", mu)
for p in (0.3, 0.6, 1.0):
    race("linoleum", None, p); race("carpet", None, p)
(OUT / "sweep.json").write_text(json.dumps(rows, indent=1))
