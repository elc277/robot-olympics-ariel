"""Read-only: champion + N(0, sigma^2) neighbours on rugged layout 0: forward vs penalties."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

def one(job):
    run, genome, floor = job
    spec, _ = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(np.asarray(genome))
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 15.0, measure_legs=True)
    return (run, floor, r.fitness, r.forward, r.body_too_low, r.legs_too_close, r.min_leg_gap, r.min_clearance, r.lateral)

if __name__ == "__main__":
    rng = np.random.default_rng(11)
    jobs = []
    for run in ["race24-legs-forever", "race24-cpg"]:
        _, champ = load_champion(ROOT / "runs" / run)
        for i in range(12):
            g = np.clip(champ + rng.normal(0, 0.0005, champ.size), -1, 1)
            for floor in ("rugged_carpet", "flat"):
                jobs.append((run, g.tolist(), floor))
    with Pool(2) as p:
        rows = p.map(one, jobs, chunksize=2)
    for run in ["race24-legs-forever", "race24-cpg"]:
        for floor in ("rugged_carpet", "flat"):
            s = [r for r in rows if r[0] == run and r[1] == floor]
            fit = np.array([r[2] for r in s]); fwd = np.array([r[3] for r in s])
            pen = fwd - fit - 0.5 * np.abs([r[8] for r in s])
            nlow = sum(r[4] > 0 for r in s); nlegs = sum(r[5] > 0 for r in s)
            print(f"{run:22s} {floor:14s} sigma 0.0005 x12: fitness mean {fit.mean():.3f} sd {fit.std():.3f} | forward mean {fwd.mean():.3f} sd {fwd.std():.3f} "
                  f"| rule penalty mean {pen.mean():.3f} sd {pen.std():.3f} | low in {nlow}/12 legs in {nlegs}/12 | min gap cm {min(r[6] for r in s)*100:.2f}..{max(r[6] for r in s)*100:.2f} clearance {min(r[7] for r in s)*100:.2f}..{max(r[7] for r in s)*100:.2f}")
