"""Re-score champions on other rugged bump layouts (15 s, nominal conditions)."""
import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

RUNS = sys.argv[1].split(",")
SEEDS = [int(s) for s in sys.argv[2].split(",")]
DURATION = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0

def job(args):
    run, seed = args
    spec, genome = load_champion(Path("runs") / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, "rugged_carpet")
    if seed:
        terrain = replace(terrain, seed=terrain.seed + seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    t0 = time.perf_counter()
    r = sim.rollout(controller, DURATION, scenario=Scenario(bump_seed=seed or None), measure_legs=True)
    return (run, seed, r.fitness, r.forward, r.time_to_3m, r.failed, r.body_too_low, r.min_clearance, r.min_leg_gap, time.perf_counter() - t0)

if __name__ == "__main__":
    jobs = [(r, s) for r in RUNS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(job, jobs))
    out = Path(__file__).parent / f"layouts_{DURATION:g}s.jsonl"
    with out.open("a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for run in RUNS:
        sel = [r for r in rows if r[0] == run]
        print(f"== {run} ({DURATION:g} s)")
        for r in sel:
            t3 = f"{r[4]:.2f}" if r[4] is not None else "DNF"
            print(f"  seed {r[1]:3d} fitness {r[2]:.3f} forward {r[3]:.3f} t3m {t3} failed {r[5]} too_low {r[6]:.3f} clear {r[7]*100:.1f}cm leggap {(r[8] or 0)*100:.1f}cm ({r[9]:.0f}s)")
        other = [r[2] for r in sel if r[1] != 0]
        t3s = [r[4] for r in sel if r[1] != 0 and r[4] is not None]
        print(f"  layout0 {sel[0][2]:.3f} | others mean {np.mean(other):.3f} +- {np.std(other):.3f} (n={len(other)}) | t3m others median {np.median(t3s) if t3s else float('nan'):.2f} DNF {len(other)-len(t3s)}")
