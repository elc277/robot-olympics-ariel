"""Score the 3-generation sigma-0.03 hardening smoke champion (sceptic2-harden/runs/legs-robust-s003)
on the reviewer's 20 fresh training-range scenarios under the 1 cm leg rule, next to its parent
race24-legs-forever and fast-l-robust. Read-only on the project."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.evolve import Evaluator, Randomization
from hexapod.replay import load_champion
SP = Path("/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2")
RUNS = {"fast-l-robust": ROOT/"runs/fast-l-robust", "race24-legs-forever": ROOT/"runs/race24-legs-forever",
        "s003 (3 gens, sigma .03, 2cm rule)": SP/"sceptic2-harden/runs/legs-robust-s003"}
def fresh():
    rnd = Randomization()
    return [rnd.draw(np.random.default_rng([seed, 7]), 1)[0] for seed in range(100, 120)]
def job(a):
    name, i, s = a
    spec, genome = load_champion(RUNS[name])
    spec = replace(spec, sim=replace(spec.sim, min_leg_gap=0.01))
    r = Evaluator(spec).evaluate(np.asarray(genome), (), (s,))
    t = r["terrains"]
    return (name, i, r["fitness"], np.mean([v["forward"] for v in t.values()]),
            any(v["legs_too_close"] > 0 for v in t.values()), any(v["body_too_low"] > 0 for v in t.values()),
            min(v["min_leg_gap"] for v in t.values()), min(v["min_clearance"] for v in t.values()))
if __name__ == "__main__":
    jobs = [(n, i, s) for n in RUNS for i, s in enumerate(fresh())]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(job, jobs, chunksize=2))
    for n in RUNS:
        sel = [r for r in rows if r[0] == n]; f = np.array([r[2] for r in sel])
        print(f"{n:36s} fresh n=20 (1 cm rule): fitness {f.mean():.3f} +- {f.std(ddof=1):.3f} min {f.min():.3f}; "
              f"mean forward {np.mean([r[3] for r in sel]):.3f} m; legs<1cm in {sum(r[4] for r in sel)}/20, body<2cm in {sum(r[5] for r in sel)}/20; "
              f"worst gap {min(r[6] for r in sel)*100:.2f} cm, lowest body {min(r[7] for r in sel)*100:.2f} cm")
