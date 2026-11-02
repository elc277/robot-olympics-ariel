"""Does the best nominal start phase (0.25) still beat phase 0 under held-out perturbations?

fast-l-robust, 30 s races, heldout.py's 12 scenarios (seed 2026) with the phase overridden.
Writes rows as JSON lines; reads only project files, writes only here.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent
os.chdir(OUT)  # ARIEL's __data__ lands here, not in the project

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "fast-l-robust"
FLOORS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["flat", "linoleum", "carpet", "rugged_carpet"]
PHASES = [float(p) for p in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.125, 0.25, 0.375]


def held_out_scenarios():
    rng = np.random.default_rng(2026)
    return [
        Scenario(
            friction_scale=float(rng.uniform(0.75, 1.25)),
            servo_scale=float(rng.uniform(0.85, 1.15)),
            extra_delay=float(rng.uniform(0, 0.04)),
            extra_payload=float(rng.uniform(0, 0.25)),
            phase=float(rng.uniform(0, 1)),
            bump_seed=int(rng.integers(10, 30)),
        )
        for _ in range(12)
    ]


def evaluate(job):
    floor, k, scenario, phase = job
    spec, genome = load_champion(PROJECT / "runs" / RUN)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, floor)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, 30.0, scenario=replace(scenario, phase=phase), measure_legs=True)
    return {"run": RUN, "floor": floor, "scenario": k, "phase": phase, "t3m": r.time_to_3m,
            "forward30": round(r.forward, 3), "lateral": round(r.lateral, 3),
            "min_gap_cm": round((r.min_leg_gap or 0) * 100, 2), "legs_close": round(r.legs_too_close, 4),
            "min_clear_cm": round(r.min_clearance * 100, 2), "too_low": round(r.body_too_low, 4),
            "failed": r.failed}


if __name__ == "__main__":
    jobs = [(floor, k, s, phase) for floor in FLOORS
            for k, s in enumerate(held_out_scenarios()) for phase in PHASES]
    out = OUT / f"phase_heldout_{RUN}.jsonl"
    with out.open("w") as f, ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(evaluate, jobs, chunksize=2):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)
