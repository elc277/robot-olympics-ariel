"""Follow-up (read-only): bump-layout sensitivity of the champions, and the
per-floor rank correlation of populations sampled at search-scale sigmas."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.evolve import EvalSpec, EvaluationPool  # noqa: E402
from hexapod.simulation import NOMINAL, Scenario  # noqa: E402

OUT = Path(__file__).parent


def load(run: str):
    cfg = json.loads((ROOT / "runs" / run / "config.json").read_text())
    return EvalSpec.from_dict(cfg["spec"]), pickle.loads((ROOT / "runs" / run / "checkpoint.pkl").read_bytes())


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    out = {}
    runs = {"cpg": "race24-cpg", "legs": "race24-legs-forever", "fastl": "fast-l-robust"}
    print("== A. champion on other bump layouts (rugged_carpet seed 0 = training; seeds 1..7 unseen)", flush=True)
    for key, run in runs.items():
        spec, state = load(run)
        champ = np.asarray(state.champion["genome"])
        scenarios = tuple(Scenario(bump_seed=k) for k in range(8))
        pool = EvaluationPool(spec, 4)
        try:
            res = pool.evaluate([champ], scenarios=scenarios)[0]
        finally:
            pool.close()
        rug = [res["terrains"][f"rugged_carpet#{i}"]["fitness"] for i in range(8)]
        flat = [res["terrains"][f"flat#{i}"]["fitness"] for i in range(8)]
        means = [np.mean([res["terrains"][f"{t.name}#{i}"]["fitness"] for t in spec.terrains]) for i in range(8)]
        print(f"   {key:5s} rugged by bump seed: " + " ".join(f"{v:+.3f}" for v in rug)
              + f" | training seed {rug[0]:+.3f}, unseen mean {np.mean(rug[1:]):+.3f} std {np.std(rug[1:]):.3f}"
              + f" | flat (same across seeds) {flat[0]:+.3f}", flush=True)
        print(f"   {key:5s} 4-floor mean by bump seed: training {means[0]:+.3f}, unseen mean {np.mean(means[1:]):+.3f} "
              f"(champion fitness {state.champion['fitness']:+.3f})", flush=True)
        out[f"bumps_{key}"] = {"rugged": rug, "mean4": [float(m) for m in means]}

    print("== B. per-floor Spearman correlation of 24 samples at sigma 0.03 / 0.1 around the champion", flush=True)
    rng = np.random.default_rng(7)
    for key in ("cpg", "legs"):
        spec, state = load(runs[key])
        champ = np.asarray(state.champion["genome"])
        names = [t.name for t in spec.terrains]
        for s in (0.03, 0.1):
            genomes = [np.clip(champ + rng.normal(0, s, champ.size), -1, 1) for _ in range(24)]
            pool = EvaluationPool(spec, 4)
            try:
                res = pool.evaluate(genomes)
            finally:
                pool.close()
            per = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
            mean_f = np.mean([per[n] for n in names], axis=0)
            line = []
            for a in names:
                others = np.mean([per[b] for b in names if b != a], axis=0)
                line.append(f"{a[:6]}: vs-mean {spearman(per[a], mean_f):+.2f}, drop-it {spearman(others, mean_f):+.2f}, std {per[a].std():.2f}")
            print(f"   {key:5s} sigma {s:<5g} pop mean {mean_f.mean():+.3f} std {mean_f.std():.3f} | " + " | ".join(line), flush=True)
            # 2-floor subsets
            for sub in (("linoleum", "rugged_carpet"), ("flat", "rugged_carpet"), ("linoleum", "carpet"), ("flat", "linoleum", "carpet")):
                m = np.mean([per[n] for n in sub], axis=0)
                print(f"         subset {'+'.join(x[:6] for x in sub):22s} vs 4-floor mean: {spearman(m, mean_f):+.2f}", flush=True)
            out[f"corr_{key}_{s}"] = {n: float(spearman(per[n], mean_f)) for n in names}
    (OUT / "bench2_results.json").write_text(json.dumps(out, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
