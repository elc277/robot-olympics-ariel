"""Sceptic check (read-only): per-floor rank agreement on the REAL populations of
the runs (from ARIEL's database), at the generations where the search made its gain."""
import contextlib, csv, json, pickle, sqlite3, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.evolve import EvalSpec, EvaluationPool
OUT = Path(__file__).parent

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def top(a, k=12): return set(np.argsort(-a)[:k].tolist())

def population(run, gen):
    rows = []
    for db in sorted((ROOT/"runs"/run).glob("database*.db")):
        with contextlib.closing(sqlite3.connect(db)) as c:
            rows += c.execute("SELECT genotype_, fitness_ FROM individual WHERE time_of_birth=? AND fitness_ IS NOT NULL", (gen,)).fetchall()
    return [np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float) for g, _ in rows], [f for _, f in rows]

def sigma_at(run, gen):
    for r in csv.DictReader(open(ROOT/"runs"/run/"history.csv")):
        if int(r["generation"]) == gen: return float(r["sigma"]), float(r["champion"])
    return None, None

def main():
    out = {}
    for run, gens in (("race24-cpg", (15, 35, 60)), ("fast-l", (10, 40))):
        cfg = json.loads((ROOT/"runs"/run/"config.json").read_text()); spec = EvalSpec.from_dict(cfg["spec"])
        names = [t.name for t in spec.terrains]
        for gen in gens:
            genomes, stored = population(run, gen)
            sig, champ = sigma_at(run, gen)
            pool = EvaluationPool(spec, 2)
            try: res = pool.evaluate(genomes)
            finally: pool.close()
            per = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
            mean4 = np.mean([per[n] for n in names], axis=0)
            re = np.array([r["fitness"] for r in res]); st = np.array(stored)
            print(f"-- {run} generation {gen}: sigma {sig:.3f}, champion so far {champ:+.3f}, {len(genomes)} genomes, "
                  f"pop mean {mean4.mean():+.3f} std {mean4.std():.3f}, {int((mean4<0).sum())} with mean<0, "
                  f"re-eval vs stored max|diff| {np.abs(re-st).max():.4f}", flush=True)
            for n in names:
                print(f"     {n:14s} vs mean4 {spearman(per[n], mean4):+.2f}  top12 overlap {len(top(per[n]) & top(mean4))}/12  argmax-in-top3 {int(np.argmax(per[n]) in top(mean4,3))}  floor std {per[n].std():.3f}")
            for sub in (("linoleum","rugged_carpet"), ("flat","linoleum"), ("flat","linoleum","carpet"), ("linoleum","carpet","rugged_carpet")):
                comp = [n for n in names if n not in sub]
                ms = np.mean([per[n] for n in sub], axis=0); mc = np.mean([per[n] for n in comp], axis=0)
                print(f"     subset {'+'.join(s[:6] for s in sub):22s} vs mean4 {spearman(ms, mean4):+.2f} | vs COMPLEMENT {'+'.join(c[:6] for c in comp):14s} {spearman(ms, mc):+.2f} | top12 w/ mean4 {len(top(ms)&top(mean4))}/12, w/ complement {len(top(ms)&top(mc))}/12 | argmax-in-top3(mean4) {int(np.argmax(ms) in top(mean4,3))}", flush=True)
            out[f"{run}@{gen}"] = {"sigma": sig, **{n: per[n].tolist() for n in names}}
    (OUT/"realpop_results.json").write_text(json.dumps(out, indent=1)); print("done", flush=True)

if __name__ == "__main__": main()
