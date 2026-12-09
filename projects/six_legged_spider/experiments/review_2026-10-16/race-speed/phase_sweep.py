"""Does the clock phase at t = 0 change the race time? (a free choice on the robot)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402

runs = sys.argv[1].split(",")
floors = sys.argv[2:] or ["flat", "linoleum", "carpet", "rugged_carpet"]
rows = []
for run in runs:
    spec, genome = load_champion(PROJECT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for floor in floors:
        sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
        for k in range(8):
            controller = make_controller(spec.controller, params, sim.control_dt)
            r = sim.rollout(controller, 30.0, scenario=Scenario(phase=k / 8), measure_legs=True)
            row = {"run": run, "floor": floor, "phase": k / 8, "t3m": r.time_to_3m,
                   "forward30": round(r.forward, 3), "lateral": round(r.lateral, 3),
                   "min_gap_cm": round((r.min_leg_gap or 0) * 100, 2), "legs_close": round(r.legs_too_close, 4),
                   "min_clear_cm": round(r.min_clearance * 100, 2), "too_low": round(r.body_too_low, 4)}
            rows.append(row)
            print(json.dumps(row), flush=True)
(OUT / f"phase_{'_'.join(runs)}.json").write_text(json.dumps(rows, indent=1))
