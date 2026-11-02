"""Random-search probe on the cvn protocol (read-only; nothing written in the project)."""
import json, sys, time, os
ROOT = "/Users/user/Desktop/Research Robotics"
sys.path.insert(0, ROOT)
import numpy as np
from hexapod.evolve import EvalSpec, EvaluationPool
from hexapod.controller import encoding_for

OUT = os.path.dirname(os.path.abspath(__file__))

def run(run_name, n_uniform, n_prior, sigma=0.25, seed=0, workers=2):
    cfg = json.load(open(f"{ROOT}/runs/{run_name}/config.json"))
    spec = EvalSpec.from_dict(cfg["spec"])
    enc = encoding_for(spec.controller, spec.symmetry)
    D = enc.size
    rng = np.random.default_rng(seed)
    prior = enc.prior()
    uni = rng.uniform(-1, 1, size=(n_uniform, D))
    around = np.clip(prior + sigma * rng.standard_normal((n_prior, D)), -1, 1)
    pool = EvaluationPool(spec, workers)
    t0 = time.perf_counter()
    res = pool.evaluate([prior] + list(uni) + list(around))
    dt = time.perf_counter() - t0
    pool.close()
    f = np.array([r["fitness"] for r in res])
    f_prior, f_uni, f_around = f[0], f[1:1 + n_uniform], f[1 + n_uniform:]
    def stats(x):
        return dict(n=int(len(x)), best=float(x.max()), p99=float(np.quantile(x, 0.99)),
                    p90=float(np.quantile(x, 0.9)), median=float(np.median(x)),
                    frac_pos=float((x > 0).mean()), frac_gt1=float((x > 1).mean()),
                    frac_gt2=float((x > 2).mean()))
    per_floor_best_uni = {k: float(max(r["terrains"][k]["fitness"] for r in res[1:1+n_uniform]))
                          for k in res[0]["terrains"]}
    out = dict(run=run_name, controller=spec.controller, genes=D, floors=list(res[0]["terrains"]),
               rollouts=len(res) * len(spec.terrains), wall_s=dt, workers=workers,
               prior_fitness=float(f_prior),
               prior_per_floor={k: v["fitness"] for k, v in res[0]["terrains"].items()},
               uniform=stats(f_uni), uniform_best_per_floor=per_floor_best_uni,
               around_prior_sigma=sigma, around_prior=stats(f_around))
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(f"{OUT}/{run_name}.json", "w"), indent=1)
    np.save(f"{OUT}/{run_name}_uniform.npy", f_uni); np.save(f"{OUT}/{run_name}_around.npy", f_around)

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "cpg":
        run("cvn-cpg", n_uniform=600, n_prior=300)
    elif which == "legs":
        run("cvn-legs-tripod-diag", n_uniform=150, n_prior=150)
