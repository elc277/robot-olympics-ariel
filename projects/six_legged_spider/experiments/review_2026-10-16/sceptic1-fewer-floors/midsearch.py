"""Read-only: per-floor rank information of REAL mid-search populations
(from the ARIEL databases), at the step sizes where the runs spend most
of their generations. Nothing is written under runs/."""
import contextlib, json, sqlite3, sys, time
from pathlib import Path
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
from hexapod.evolve import EvalSpec, EvaluationPool  # noqa: E402

def population(run: Path, generation: int):
    rows = []
    for db in sorted(run.glob("database*.db")):
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
            rows += c.execute("SELECT genotype_, fitness_ FROM individual WHERE time_of_birth = ? AND fitness_ IS NOT NULL",
                              (generation,)).fetchall()
    return [(np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float), f) for g, f in rows]

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def sigma_at(run: Path, generation: int):
    import csv
    for r in csv.DictReader(open(run / "history.csv")):
        if int(r["generation"]) == generation:
            return float(r["sigma"])

def main():
    jobs = {"race24-cpg": (100, 200, 400), "race24-legs-forever": (500, 1000, 2000)}
    out = {}
    for run, gens in jobs.items():
        rdir = ROOT / "runs" / run
        spec = EvalSpec.from_dict(json.loads((rdir / "config.json").read_text())["spec"])
        names = [t.name for t in spec.terrains]
        pool = EvaluationPool(spec, 2)
        try:
            for g in gens:
                pop = population(rdir, g)
                genomes = [p[0] for p in pop]; stored = np.array([p[1] for p in pop])
                t0 = time.perf_counter()
                res = pool.evaluate(genomes)
                dt = time.perf_counter() - t0
                per = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
                mean4 = np.mean([per[n] for n in names], axis=0)
                agree = float(np.max(np.abs(mean4 - stored)))
                line = {}
                for a in names:
                    others = np.mean([per[b] for b in names if b != a], axis=0)
                    line[a] = (spearman(per[a], mean4), spearman(others, mean4), float(per[a].std()))
                subsets = {}
                for sub in (("linoleum", "rugged_carpet"), ("flat", "rugged_carpet"), ("flat", "linoleum"), ("flat", "linoleum", "carpet")):
                    subsets["+".join(x[:4] for x in sub)] = spearman(np.mean([per[n] for n in sub], axis=0), mean4)
                top = int(np.argmax(mean4))
                top_by = {("+".join(x[:4] for x in sub)): int(np.argmax(np.mean([per[n] for n in sub], axis=0)) == top)
                          for sub in (("linoleum", "rugged_carpet"), ("flat", "linoleum"), ("flat", "linoleum", "carpet"))}
                print(f"{run}@{g} sigma {sigma_at(rdir, g):.4f} n={len(pop)} (re-eval vs stored max|diff| {agree:.1e}, {dt:.0f}s) "
                      f"pop mean {mean4.mean():+.3f} std {mean4.std():.3f}")
                for a in names:
                    print(f"    {a[:6]:6s} vs-mean {line[a][0]:+.2f} drop-it {line[a][1]:+.2f} std {line[a][2]:.3f}")
                print("    subsets vs 4-floor mean: " + "  ".join(f"{k} {v:+.2f}" for k, v in subsets.items())
                      + " | subset picks same best: " + str(top_by), flush=True)
                out[f"{run}@{g}"] = {"sigma": sigma_at(rdir, g), "per_floor": line, "subsets": subsets, "pop_std": float(mean4.std())}
        finally:
            pool.close()
    Path(__file__).with_name("midsearch_results.json").write_text(json.dumps(out, indent=2))
    print("done")

if __name__ == "__main__":
    main()
