"""Fitness of the race-body champions under the proposed hardening rules,
before any evolution: nominal vs the branch's own fixed validation scenarios
(seed 42, 3 draws + nominal), with the 1 cm and the 2 cm leg rule.
Read-only on the project; 2 worker processes."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.evolve import Evaluator, EvolutionConfig, Randomization, validation_scenarios  # noqa
from hexapod.replay import load_champion  # noqa

JOBS = [
    ("race24-legs-forever", 42), ("race24-legs-forever-b2", 42),
    ("race24-contact-seeded-forever", 42), ("fast-l", 1),
]

def run(job):
    name, seed, rule, scen_kind = job
    spec, genome = load_champion(ROOT / "runs" / name)
    spec = replace(spec, sim=replace(spec.sim, min_leg_gap=rule))
    cfg = EvolutionConfig(seed=seed, randomization=Randomization())
    scen = validation_scenarios(cfg) if scen_kind == "validation" else ()
    ev = Evaluator(spec)
    r = ev.evaluate(np.asarray(genome), (), scen)
    per = {k: (round(v["fitness"], 3), round(v["forward"], 3), None if v["min_leg_gap"] is None else round(v["min_leg_gap"] * 100, 2),
               round(v["min_clearance"] * 100, 2), round(v["legs_too_close"], 4), round(v["body_too_low"], 4)) for k, v in r["terrains"].items()}
    return name, rule, scen_kind, round(r["fitness"], 3), per

if __name__ == "__main__":
    jobs = [(n, s, rule, kind) for n, s in JOBS for rule in (0.01, 0.02) for kind in ("nominal", "validation")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run, jobs))
    out = Path(__file__).resolve().parent / "start_point.json"
    out.write_text(json.dumps(rows, indent=1))
    for name, rule, kind, fit, per in rows:
        worst_gap = min(v[2] for v in per.values() if v[2] is not None)
        n_pen = sum(v[4] > 0 for v in per.values())
        n_low = sum(v[5] > 0 for v in per.values())
        print(f"{name:30s} rule {rule*100:.0f} cm {kind:10s} fitness {fit:+.3f}  worst gap {worst_gap:5.2f} cm  "
              f"rollouts penalised legs {n_pen}/{len(per)} body {n_low}/{len(per)}")
    print()
    print("per-rollout detail (fitness, forward, min gap cm, clearance cm, legs_too_close, body_too_low):")
    for name, rule, kind, fit, per in rows:
        if kind == "validation":
            print(f"-- {name} rule {rule*100:.0f} cm")
            for k, v in per.items():
                print(f"   {k:18s} {v}")
