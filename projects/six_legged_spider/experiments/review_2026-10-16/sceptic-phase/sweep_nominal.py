"""Nominal phase sweep (phases k/8) for several runs; floors from argv."""
import sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

def job(args):
    run, floor, phase = args
    spec, genome = load_champion(PROJECT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    c = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(c, 30.0, scenario=Scenario(phase=phase), measure_legs=True)
    return {"run": run, "floor": floor, "phase": phase, "t3m": r.time_to_3m, "fwd30": round(r.forward, 3),
            "gap_cm": round((r.min_leg_gap if r.min_leg_gap is not None else 0) * 100, 2),
            "legs_close": round(r.legs_too_close, 4), "clear_cm": round(r.min_clearance * 100, 2),
            "too_low": round(r.body_too_low, 4), "failed": bool(r.failed)}

if __name__ == "__main__":
    runs = sys.argv[1].split(",")
    floors = sys.argv[2].split(",")
    jobs = [(r, f, k / 8) for r in runs for f in floors for k in range(4)]
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(job, jobs, chunksize=2))
    out = Path(__file__).parent / f"nominal_{sys.argv[3]}.json"
    out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r))
