import sys, time, json
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import numpy as np
from hexapod.evolve import EvalSpec, EvaluationPool
from hexapod.controller import encoding_for

def main():
    cfg = json.load(open("/Users/user/Desktop/Research Robotics/runs/cvn-cpg/config.json"))
    spec = EvalSpec.from_dict(cfg["spec"])
    out = {}
    for ctrl, sym in [("oscillator", "bilateral"), ("neural-legs", "none")]:
        s2 = EvalSpec(**{**spec.__dict__, "controller": ctrl, "symmetry": sym})
        enc = encoding_for(ctrl, sym)
        rng = np.random.default_rng(2026)
        genomes = [rng.uniform(-1, 1, enc.size) for _ in range(160)]
        pool = EvaluationPool(s2, 2)
        t0 = time.perf_counter()
        res = pool.evaluate(genomes)
        dt = time.perf_counter() - t0
        pool.close()
        f = np.array([r["fitness"] for r in res])
        out[ctrl] = f.tolist()
        q = np.percentile(f, [0, 25, 50, 75, 90, 99, 100])
        print(f"{ctrl}: {len(f)} uniform genomes x3 floors in {dt:.0f}s at 2 workers ({dt*2/(3*len(f)):.2f} CPU-s/rollout); "
              f"best {f.max():.3f}, >0: {(f>0).sum()}, >0.5: {(f>0.5).sum()}, >1: {(f>1).sum()}; pct0/25/50/75/90/99/100 = {np.round(q,2).tolist()}", flush=True)
    json.dump(out, open("random_search_sample.json", "w"))

if __name__ == "__main__":
    main()
