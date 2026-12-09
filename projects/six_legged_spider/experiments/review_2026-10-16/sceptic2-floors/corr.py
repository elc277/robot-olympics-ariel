"""Sceptic check (read-only): reproduce bench2 B draws (rng seed 7) and add
subset-vs-COMPLEMENT correlations, top-12 overlap (CMA-ES mu = popsize/2) and
the fresh-search regime (tripod prior + sigma 0.25)."""
import json, pickle, sys, itertools
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.evolve import EvalSpec, EvaluationPool
from hexapod.controller import encoding_for
OUT = Path(__file__).parent

def load(run):
    cfg = json.loads((ROOT/"runs"/run/"config.json").read_text())
    return EvalSpec.from_dict(cfg["spec"]), pickle.loads((ROOT/"runs"/run/"checkpoint.pkl").read_bytes())

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])

def top(a, k=12): return set(np.argsort(-a)[:k].tolist())

def report(label, per, names):
    mean4 = np.mean([per[n] for n in names], axis=0)
    fails = int((mean4 < 0).sum())
    print(f"-- {label}: pop mean {mean4.mean():+.3f} std {mean4.std():.3f}, {fails}/24 samples with mean fitness < 0")
    for n in names:
        print(f"     {n:14s} vs mean4 {spearman(per[n], mean4):+.2f}  top12 overlap {len(top(per[n]) & top(mean4))}/12  argmax-in-top3 {int(np.argmax(per[n]) in top(mean4,3))}")
    subsets = [("linoleum","rugged_carpet"), ("flat","linoleum"), ("flat","rugged_carpet"), ("linoleum","carpet"), ("flat","linoleum","carpet"), ("linoleum","carpet","rugged_carpet")]
    for sub in subsets:
        comp = [n for n in names if n not in sub]
        ms = np.mean([per[n] for n in sub], axis=0); mc = np.mean([per[n] for n in comp], axis=0)
        print(f"     subset {'+'.join(s[:6] for s in sub):22s} vs mean4 {spearman(ms, mean4):+.2f} | vs COMPLEMENT {'+'.join(c[:6] for c in comp):14s} {spearman(ms, mc):+.2f} | top12 overlap w/ mean4 {len(top(ms)&top(mean4))}/12, w/ complement {len(top(ms)&top(mc))}/12 | argmax-in-top3(mean4) {int(np.argmax(ms) in top(mean4,3))}")
    return {n: per[n].tolist() for n in names}

def main():
    out = {}
    rng = np.random.default_rng(7)   # same draws as bench2.py
    runs = {"cpg": "race24-cpg", "legs": "race24-legs-forever"}
    for key in ("cpg", "legs"):
        spec, state = load(runs[key]); champ = np.asarray(state.champion["genome"]); names = [t.name for t in spec.terrains]
        for s in (0.03, 0.1):
            genomes = [np.clip(champ + rng.normal(0, s, champ.size), -1, 1) for _ in range(24)]
            pool = EvaluationPool(spec, 2)
            try: res = pool.evaluate(genomes)
            finally: pool.close()
            per = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
            out[f"{key}_champ_{s}"] = report(f"{key} champion + N(0,{s})", per, names)
    # fresh-search regime: tripod prior + sigma0 0.25 (generation 0 of every run with start='prior')
    rng2 = np.random.default_rng(11)
    for key in ("cpg",):
        spec, state = load(runs[key]); names = [t.name for t in spec.terrains]
        prior = encoding_for(spec.controller, spec.symmetry).prior()
        for s in (0.25, 0.1):
            genomes = [np.clip(prior + rng2.normal(0, s, prior.size), -1, 1) for _ in range(24)]
            pool = EvaluationPool(spec, 2)
            try: res = pool.evaluate(genomes)
            finally: pool.close()
            per = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
            out[f"{key}_prior_{s}"] = report(f"{key} tripod prior + N(0,{s}) (fresh search, gen 0 regime)", per, names)
    (OUT/"corr_results.json").write_text(json.dumps(out, indent=1))
    print("done", flush=True)

if __name__ == "__main__": main()
