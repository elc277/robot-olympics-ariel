"""Phase sweep under held-out perturbations (nominal + heldout.py's 12 scenarios, phase overridden)."""
import sys, json, os
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "experiments"))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
from heldout import held_out_scenarios

FLOORS = ["flat", "linoleum", "carpet", "rugged_carpet"]

def job(args):
    run, floor, sidx, scen_d, phase = args
    spec, genome = load_champion(PROJECT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, floor)
    scen = Scenario(**scen_d)
    if scen.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scen.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    c = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(c, 30.0, scenario=replace(scen, phase=phase), measure_legs=True)
    return {"run": run, "floor": floor, "scen": sidx, "phase": phase, "t3m": r.time_to_3m,
            "fwd30": round(r.forward, 3), "lat": round(r.lateral, 3),
            "gap_cm": round((r.min_leg_gap if r.min_leg_gap is not None else 0) * 100, 2),
            "legs_close": round(r.legs_too_close, 4), "clear_cm": round(r.min_clearance * 100, 2),
            "too_low": round(r.body_too_low, 4), "failed": bool(r.failed)}

if __name__ == "__main__":
    runs = sys.argv[1].split(",")
    nscen = int(sys.argv[2])  # 0 = nominal only
    scens = [Scenario().to_dict()] + [s.to_dict() for s in held_out_scenarios()[:nscen]]
    jobs = [(run, f, i, s, k / 8) for run in runs for f in FLOORS for i, s in enumerate(scens) for k in range(8)]
    rows = []
    with ProcessPoolExecutor(2) as ex:
        for row in ex.map(job, jobs, chunksize=8):
            rows.append(row)
    out = Path(__file__).parent / f"sweep_{'_'.join(runs)}_{nscen}.json"
    out.write_text(json.dumps(rows, indent=1))
    print("wrote", out, len(rows))
