"""Read-only: the best genome found by generation G (from ARIEL's databases),
scored on the training bump layout (seed 0) and 7 unseen layouts."""
import contextlib
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.evolve import EvalSpec, EvaluationPool  # noqa: E402
from hexapod.simulation import Scenario  # noqa: E402


def best_by(run: Path, generation: int):
    rows = []
    for database in sorted(run.glob("database*.db")):
        with contextlib.closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as c:
            rows += c.execute(
                "SELECT genotype_, fitness_, time_of_birth FROM individual WHERE fitness_ IS NOT NULL "
                "AND time_of_birth <= ? ORDER BY fitness_ DESC LIMIT 1", (generation,)).fetchall()
    g, f, t = max(rows, key=lambda r: r[1])
    return np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float), f, t


def main() -> None:
    jobs = []  # (label, spec_run, genome, training_fitness)
    for run, gens in (("race24-legs-forever", (100, 250, 500, 750, 1000, 1500, 2000, 2500, 3003)),
                      ("race24-cpg", (50, 100, 200, 400, 799)),
                      ("race24-contact-seeded-forever", (100, 500, 1000, 1901))):
        for g in gens:
            genome, f, t = best_by(ROOT / "runs" / run, g)
            jobs.append((f"{run}@{g}", run, genome, f))
    for run in ("race24-legs-forever-b1", "race24-legs-forever-b2", "race24-contact-seeded-forever-b1"):
        st = pickle.loads((ROOT / "runs" / run / "checkpoint.pkl").read_bytes())
        jobs.append((f"{run} champion", run, np.asarray(st.champion["genome"]), st.champion["fitness"]))
    scenarios = tuple(Scenario(bump_seed=k) for k in range(8))
    by_spec = {}
    for label, run, genome, f in jobs:
        by_spec.setdefault(run, []).append((label, genome, f))
    out = {}
    for run, items in by_spec.items():
        spec = EvalSpec.from_dict(json.loads((ROOT / "runs" / run / "config.json").read_text())["spec"])
        pool = EvaluationPool(spec, 4)
        try:
            results = pool.evaluate([g for _, g, _ in items], scenarios=scenarios)
        finally:
            pool.close()
        for (label, _, f), res in zip(items, results):
            means = [np.mean([res["terrains"][f"{t.name}#{i}"]["fitness"] for t in spec.terrains]) for i in range(8)]
            rug = [res["terrains"][f"rugged_carpet#{i}"]["fitness"] for i in range(8)]
            flat3 = np.mean([res["terrains"][f"{n}#0"]["fitness"] for n in ("flat", "linoleum", "carpet")])
            out[label] = {"training": f, "train_layout_mean4": means[0], "unseen_mean4": float(np.mean(means[1:])),
                          "unseen_rugged": float(np.mean(rug[1:])), "flat3": float(flat3)}
            print(f"   {label:42s} training {f:+.3f} | 4-floor: layout0 {means[0]:+.3f} unseen {np.mean(means[1:]):+.3f} "
                  f"(sd {np.std(means[1:]):.3f}) | rugged unseen {np.mean(rug[1:]):+.3f} | flat+lino+carpet {flat3:+.3f}", flush=True)
    (Path(__file__).parent / "bench3_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
