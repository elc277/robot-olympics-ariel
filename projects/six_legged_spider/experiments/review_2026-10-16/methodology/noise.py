"""Size the evaluation noise of the champions (read-only review script).

For each champion, on its own training floors:
  nominal              : exactly what best.json / replay report
  validation           : the fixed validation set stored in best.json (randomised runs)
  fresh x20            : 20 scenarios drawn with the TRAINING randomisation ranges
                         from seeds no run used (100..119), each scored separately
  heldout x12 (15 s)   : the 12 held-out scenarios of experiments/heldout.py (seed 2026)
  heldout x12 (30 s)   : same, 30 s on linoleum/carpet/rugged (reproduces heldout.py's row)
Writes nothing inside the project.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)

from hexapod.evolve import Evaluator, Randomization  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import Scenario  # noqa: E402

CHAMPIONS = ["fast-l-robust", "fast-l", "race24-cpg", "race24-legs-forever", "race24-contact-seeded-forever"]
HELDOUT_TERRAINS = ("linoleum", "carpet", "rugged_carpet")

_EVALUATORS: dict = {}


def held_out_scenarios() -> list[Scenario]:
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


def fresh_scenarios() -> list[Scenario]:
    rnd = Randomization()  # the training ranges (defaults used by --randomize)
    return [rnd.draw(np.random.default_rng([seed, 7]), 1)[0] for seed in range(100, 120)]


def evaluator(label: str, duration: float, terrains: tuple | None) -> Evaluator:
    key = (label, duration, terrains)
    if key not in _EVALUATORS:
        spec, _ = load_champion(Path("runs") / label)
        if terrains is not None:
            spec = replace(spec, terrains=tuple(t for t in spec.terrains if t.name in terrains))
        spec = replace(spec, duration=duration)
        _EVALUATORS[key] = Evaluator(spec)
    return _EVALUATORS[key]


def job(args: tuple) -> tuple:
    label, kind, index, duration, terrains, scenarios = args
    _, genome = load_champion(Path("runs") / label)
    ev = evaluator(label, duration, terrains)
    out = ev.evaluate(genome, scenarios=tuple(Scenario(**s) for s in scenarios))
    return (label, kind, index, duration, out["fitness"], out["terrains"])


def main() -> None:
    jobs = []
    for label in CHAMPIONS:
        record = json.loads((Path("runs") / label / "best.json").read_text())
        jobs.append((label, "nominal", 0, 15.0, None, []))
        jobs.append((label, "nominal30", 0, 30.0, None, []))
        val = record.get("validation_scenarios") or []
        if val:
            jobs.append((label, "validation", 0, 15.0, None, [dict(s) for s in val]))
        for i, s in enumerate(fresh_scenarios()):
            jobs.append((label, "fresh", i, 15.0, None, [s.to_dict()]))
        for i, s in enumerate(held_out_scenarios()):
            jobs.append((label, "heldout15", i, 15.0, None, [s.to_dict()]))
            jobs.append((label, "heldout30", i, 30.0, HELDOUT_TERRAINS, [s.to_dict()]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(job, jobs, chunksize=2))

    for label in CHAMPIONS:
        record = json.loads((Path("runs") / label / "best.json").read_text())
        print(f"\n=== {label}: best.json fitness {record['fitness']:.4f} (source {record.get('source')}, "
              f"best training {record.get('best_training_fitness')})")
        sel = {r[1]: [x for x in rows if x[0] == label and x[1] == r[1]] for r in rows if r[0] == label}
        nominal = sel["nominal"][0]
        print(f"  nominal 15 s fitness {nominal[4]:.4f}; per floor "
              + ", ".join(f"{k}={v['fitness']:.3f}" for k, v in nominal[5].items()))
        nom30 = sel["nominal30"][0]
        print("  nominal 30 s time to 3 m: " + ", ".join(
            f"{k}={v['time_to_3m']}" for k, v in nom30[5].items())
              + "; min leg gap cm " + ", ".join(f"{(v['min_leg_gap'] or 0)*100:.1f}" for v in nom30[5].values())
              + "; min clearance cm " + ", ".join(f"{v['min_clearance']*100:.1f}" for v in nom30[5].values()))
        if "validation" in sel:
            print(f"  validation-set fitness (re-scored) {sel['validation'][0][4]:.4f}")
        for kind in ("fresh", "heldout15"):
            f = np.array([r[4] for r in sel[kind]])
            too_low = sum(any(v["body_too_low"] > 0 for v in r[5].values()) for r in sel[kind])
            legs = sum(any(v["legs_too_close"] > 0 for v in r[5].values()) for r in sel[kind])
            print(f"  {kind:9s} n={len(f)}: mean {f.mean():.3f}  std {f.std(ddof=1):.3f}  min {f.min():.3f}  "
                  f"max {f.max():.3f}  median {np.median(f):.3f}; scenarios with body<2cm {too_low}, "
                  f"legs<1cm {legs}; drop vs nominal {nominal[4]-f.mean():+.3f}")
        # heldout.py-style row (30 s, 3 floors)
        h = sel["heldout30"]
        per = {t: [r[5][f"{t}#0"] for r in h] for t in HELDOUT_TERRAINS}
        for t in HELDOUT_TERRAINS:
            v = per[t]
            times = [x["time_to_3m"] for x in v if x["time_to_3m"] is not None]
            print(f"  heldout30 {t:14s}: too low {sum(x['body_too_low']>0 for x in v)} of 12, "
                  f"lowest {min(x['min_clearance'] for x in v)*100:.1f} cm, DNF {12-len(times)}, "
                  f"median 3 m {np.median(times) if times else float('nan'):.1f} s, "
                  f"legs {min((x['min_leg_gap'] or 0) for x in v)*100:.1f} cm, "
                  f"legs<1cm in {sum(x['legs_too_close']>0 for x in v)}")
        allv = [x for t in HELDOUT_TERRAINS for x in per[t]]
        print(f"  heldout30 TOTAL: too low {sum(x['body_too_low']>0 for x in allv)} of 36, "
              f"lowest {min(x['min_clearance'] for x in allv)*100:.1f} cm, "
              f"legs {min((x['min_leg_gap'] or 0) for x in allv)*100:.1f} cm")


if __name__ == "__main__":
    main()
