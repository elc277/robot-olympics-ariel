"""Does a fall ever pay? Candidates around a genome on the 12 race_scenarios(): per-rollout
scores at x2 / x4 / x8 against the fixed -1 and the window's failure score (read-only).

usage: failure_order.py BEST_JSON SIGMA N   (4 workers)
"""
import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
FIN = ROOT / "experiments/results/rules_window/finals"
STRENGTHS = (2.0, 4.0, 8.0)


def job(a):
    from heldout import race_scenarios
    from hexapod.controller import encoding_for, make_controller
    from hexapod.evolve import EvalSpec, on_own_sections
    from hexapod.simulation import LATERAL_WEIGHT, YAW_WEIGHT, HexapodSim

    rspec, g, idx = a
    spec = EvalSpec.from_dict(rspec)
    t = spec.terrain("race")
    s = on_own_sections(race_scenarios()[idx], t)
    sim = HexapodSim(spec.morphology, t, replace(spec.sim, rules_until_m=3.0, rules_penalty=1.0))
    c = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(np.asarray(g)), sim.control_dt)
    r = sim.rollout(c, spec.duration, scenario=s)
    return {
        "failed": r.failed, "forward": r.forward,
        "distance": r.forward - LATERAL_WEIGHT * abs(r.lateral) - YAW_WEIGHT * abs(r.yaw),
        "score": {str(k): replace(r, rules_penalty=k).fitness for k in STRENGTHS},
        "legs": r.window_legs_too_close, "body": r.window_body_too_low,
    }


def main():
    from hexapod.simulation import FAILURE_FITNESS, WORST_RULES_COST

    spec = json.loads((FIN / "rules-x4.best.json").read_text())["spec"]
    centre = np.asarray(json.loads(Path(sys.argv[1]).read_text())["genome"])
    sigma, n = float(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(7)
    candidates = [np.clip(centre + sigma * rng.standard_normal(len(centre)), -1, 1).tolist() for _ in range(n)]
    jobs = [(spec, c, i) for c in candidates for i in range(12)]
    with mp.get_context("spawn").Pool(4) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    walking = [r for r in rows if not r["failed"]]
    print(f"{Path(sys.argv[1]).name} sigma {sigma:g}: {n} candidates x 12 courses = {len(rows)} rollouts, "
          f"{len(rows) - len(walking)} failed; walking: median forward {np.median([r['forward'] for r in walking]):.1f} m, "
          f"lowest distance term {min(r['distance'] for r in walking):+.2f} m, under -1: {sum(r['distance'] < -1 for r in walking)}")
    for k in STRENGTHS:
        floor = FAILURE_FITNESS - k * WORST_RULES_COST
        scores = np.array([r["score"][str(k)] for r in rows]).reshape(n, 12)
        walks = np.array([not r["failed"] for r in rows]).reshape(n, 12)
        print(f"  x{k:g}: failure score {floor:+.0f}; walking below the old -1: {int(((scores < -1) & walks).sum())}, "
              f"below the new failure score: {int(((scores < floor) & walks).sum())}; lowest walking score "
              f"{scores[walks].min():+.2f}; candidate means below a robot that always fails: "
              f"old -1 {int((scores.mean(1) < -1).sum())}, new {int((scores.mean(1) < floor).sum())} of {n}")


if __name__ == "__main__":
    main()
