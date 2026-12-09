"""Does raising the frequency cap let CMA-ES find faster gaits under the geared servo?

Mirrors evolve.py's pycma setup (popsize 24, bounds [-1,1], seed) on the
speed-geared-knee45-thigh1-spine1 cell (3 floors, 15 s, nominal), with the
frequency gene range monkey-patched per run. Writes only to the scratchpad.
"""
import json, os, sys, time, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
OUT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

_EV = None

def _init(spec_dict, cap):
    global _EV
    import hexapod.controller as c
    c._RANGES["frequency"] = (0.2, cap, 0.8)
    from hexapod.evolve import EvalSpec, Evaluator
    _EV = Evaluator(EvalSpec.from_dict(spec_dict))

def _eval(genome):
    return _EV.evaluate(np.asarray(genome, dtype=float))["fitness"]

def run(label, cap, start, sigma0, gens, seed, spec, workers=2):
    import cma
    import hexapod.controller as c
    from hexapod.controller import encoding_for
    c._RANGES["frequency"] = (0.2, cap, 0.8)
    enc = encoding_for(spec.controller, spec.symmetry)
    fi = enc.gene_names.index("frequency")
    es = cma.CMAEvolutionStrategy(np.asarray(start, float), sigma0,
                                  {"popsize": 24, "seed": seed, "bounds": [-1.0, 1.0], "verbose": -9})
    best = (-np.inf, None, -1)
    rows = []
    t0 = time.time()
    print(f"\n### {label}: cap={cap} Hz sigma0={sigma0} gens={gens} seed={seed} start f={enc.decode(np.asarray(start)).frequency:.3f} Hz", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(spec.to_dict(), cap)) as pool:
        for g in range(gens):
            X = es.ask()
            fits = list(pool.map(_eval, X))
            es.tell(X, [-f for f in fits])
            k = int(np.argmax(fits))
            if fits[k] > best[0]:
                best = (fits[k], np.array(X[k]), g)
            fgen = enc.decode(np.array(X[k])).frequency
            fmean = enc.decode(np.clip(es.mean, -1, 1)).frequency
            rows.append((g, fits[k], best[0], fgen, fmean, es.sigma))
            if g % 10 == 0 or g == gens - 1:
                print(f"  gen {g:3d}  best-of-gen {fits[k]:6.2f} (f={fgen:.2f} Hz)  best-ever {best[0]:6.2f} (f={enc.decode(best[1]).frequency:.2f} Hz, gen {best[2]})  mean f={fmean:.2f}  sigma={es.sigma:.3f}  {time.time()-t0:5.0f}s", flush=True)
    p = enc.decode(best[1])
    print(f"  RESULT {label}: best {best[0]:.3f} at gen {best[2]}, f={p.frequency:.3f} Hz (gene {best[1][fi]:+.3f}), duty={p.duty:.2f}, hip amp={np.round(p.amplitude[:3,0],2)}", flush=True)
    with open(OUT / f"{label}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["gen", "best_of_gen", "best_ever", "f_best_of_gen", "f_mean", "sigma"]); w.writerows(rows)
    json.dump({"label": label, "cap": cap, "sigma0": sigma0, "gens": gens, "seed": seed,
               "best_fitness": best[0], "best_gen": best[2], "best_genome": best[1].tolist(),
               "gait": p.to_dict()}, open(OUT / f"{label}.json", "w"), indent=1)
    return best

if __name__ == "__main__":
    from hexapod.replay import load_champion
    from hexapod.controller import encoding_for
    import hexapod.controller as c
    spec, champ = load_champion(ROOT / "runs/speed-geared-knee45-thigh1-spine1")
    f_champ = encoding_for(spec.controller, spec.symmetry).decode(champ).frequency  # 1.984 Hz under cap 2
    enc2 = encoding_for(spec.controller, spec.symmetry)
    prior2 = enc2.prior()
    # Re-encode the champion and the prior for a 4 Hz range (same physical gait).
    def reencode(genome, cap):
        c._RANGES["frequency"] = (0.2, cap, 0.8)
        enc = encoding_for(spec.controller, spec.symmetry)
        g = np.array(genome, float).copy()
        fi = enc.gene_names.index("frequency")
        g[fi] = 2 * (f_champ - 0.2) / (cap - 0.2) - 1 if genome is champ else enc.prior()[fi]
        c._RANGES["frequency"] = (0.2, 2.0, 0.8)
        return g
    which = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "D", "B", "C"]
    plan = {
        "A_cap4_from_champion": (4.0, reencode(champ, 4.0), 0.1, 60, 42),
        "D_cap2_from_champion": (2.0, champ, 0.1, 60, 42),
        "B_cap4_from_prior":    (4.0, reencode(prior2, 4.0), 0.25, 100, 42),
        "C_cap2_from_prior":    (2.0, prior2, 0.25, 100, 42),
    }
    for label, (cap, start, sigma0, gens, seed) in plan.items():
        if label[0] in which:
            run(label, cap, start, sigma0, gens, seed, spec)
