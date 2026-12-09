"""Decompose the fresh-scenario (training-range) drop of each champion into
penalties vs real speed loss. Same 20 seeds as methodology/noise.py. Read-only."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT)); os.chdir(PROJECT)
from hexapod.evolve import Evaluator, Randomization
from hexapod.replay import load_champion
from hexapod.simulation import Scenario, LEG_GAP_PENALTY, LEG_GAP_WEIGHT, LOW_BODY_PENALTY, LOW_BODY_WEIGHT
CHAMPIONS = ["fast-l-robust", "race24-legs-forever", "race24-contact-seeded-forever", "race24-cpg"]
def fresh():
    rnd = Randomization()
    return [rnd.draw(np.random.default_rng([seed, 7]), 1)[0] for seed in range(100, 120)]
_EV = {}
def job(args):
    label, i, sc = args
    spec, genome = load_champion(Path("runs") / label)
    if label not in _EV: _EV[label] = Evaluator(spec)
    t0 = time.time()
    out = _EV[label].evaluate(genome, scenarios=(Scenario(**sc),))
    return label, i, out["fitness"], out["terrains"], time.time() - t0
if __name__ == "__main__":
    jobs = [(l, i, s.to_dict()) for l in CHAMPIONS for i, s in enumerate(fresh())]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(job, jobs, chunksize=2))
    print(f"{len(jobs)} evaluations x 4 floors x 15 s in {time.time()-t0:.0f} s wall on 2 workers; mean per 4-floor evaluate {np.mean([r[4] for r in rows]):.2f} s")
    for label in CHAMPIONS:
        sel = [r for r in rows if r[0] == label]
        fit = np.array([r[2] for r in sel])
        per = [v for r in sel for v in r[3].values()]
        nopen = np.array([np.mean([v["forward"] - 0.5*abs(v["lateral"]) - 0.5*abs(v["yaw"]) for v in r[3].values()]) for r in sel])  # weights checked below
        leg_pen = np.array([v["legs_too_close"] > 0 and LEG_GAP_PENALTY + LEG_GAP_WEIGHT * v["legs_too_close"] or 0.0 for v in per])
        body_pen = np.array([v["body_too_low"] > 0 and LOW_BODY_PENALTY + LOW_BODY_WEIGHT * v["body_too_low"] or 0.0 for v in per])
        fwd = np.array([v["forward"] for v in per]); lat = np.array([abs(v["lateral"]) for v in per])
        t3 = [v["time_to_3m"] for v in per if v["time_to_3m"] is not None]
        legs = np.array([v["min_leg_gap"] for v in per]) * 100
        print(f"\n=== {label}: fresh fitness mean {fit.mean():.3f} sd {fit.std(ddof=1):.3f} (n={len(fit)} scenarios, {len(per)} rollouts)")
        print(f"  forward mean {fwd.mean():.3f} m | |lateral| mean {lat.mean():.3f} max {lat.max():.3f} m | time to 3 m: median {np.median(t3):.2f} s, max {max(t3):.2f} s, DNF {len(per)-len(t3)}")
        print(f"  mean penalty per rollout: legs {leg_pen.mean():.3f} (violated in {int((leg_pen>0).sum())}/{len(per)}), body {body_pen.mean():.3f} (violated in {int((body_pen>0).sum())}/{len(per)}); total {leg_pen.mean()+body_pen.mean():.3f}")
        print(f"  min leg gap cm: median {np.median(legs):.2f}, min {legs.min():.2f}; share of rollouts with gap in [0.5,1.0) cm {np.mean((legs>=0.5)&(legs<1.0)):.2f}, < 0.5 cm {np.mean(legs<0.5):.2f}, < 0 (touch) {np.mean(legs<0):.2f}")
        print(f"  fitness without penalties (forward - lat/yaw terms) mean {(fit + leg_pen.reshape(len(sel),-1).mean(1) + body_pen.reshape(len(sel),-1).mean(1)).mean():.3f}")
