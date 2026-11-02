"""Read-only review experiments (nothing is written under runs/).

1. per-floor single-rollout cost (in-process) for the CPG and the per-leg
   network on the 24-brick race body;
2. generation throughput with 1 / 2 / 4 workers (EvaluationPool, spawn);
3. per-floor rank correlation over the last population of two runs;
4. ruggedness probe: champion +- isotropic N(0, sigma^2) for several sigma.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.evolve import EvalSpec, Evaluator, EvaluationPool  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

OUT = Path(__file__).parent


def load(run: str):
    cfg = json.loads((ROOT / "runs" / run / "config.json").read_text())
    spec = EvalSpec.from_dict(cfg["spec"])
    state = pickle.loads((ROOT / "runs" / run / "checkpoint.pkl").read_bytes())
    return spec, state


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    results = {}
    runs = {"cpg": "race24-cpg", "legs": "race24-legs-forever"}
    specs = {k: load(v) for k, v in runs.items()}

    # 1. single rollout cost per floor, in-process
    print("== 1. single rollout cost per floor (s), in-process", flush=True)
    for key, (spec, state) in specs.items():
        enc = encoding_for(spec.controller, spec.symmetry)
        genome = np.asarray(state.champion["genome"])
        params = enc.decode(genome)
        per_floor = {}
        for t in spec.terrains:
            sim = HexapodSim(spec.morphology, t, spec.sim)
            ctrl = make_controller(spec.controller, params, sim.control_dt)
            sim.rollout(ctrl, spec.duration)  # warm-up (JIT-free, but caches)
            times = []
            for _ in range(2):
                ctrl = make_controller(spec.controller, params, sim.control_dt)
                t0 = time.perf_counter(); r = sim.rollout(ctrl, spec.duration); times.append(time.perf_counter() - t0)
            per_floor[t.name] = min(times)
            print(f"   {key:5s} {t.name:14s} {min(times):.3f} s  (fitness {r.fitness:+.3f})", flush=True)
        results[f"rollout_cost_{key}"] = per_floor

    # 2. throughput vs workers: evaluate the run's last population (24 genomes x 4 floors)
    print("== 2. generation throughput vs workers (24 genomes x 4 floors)", flush=True)
    pop_results = {}
    for key, (spec, state) in specs.items():
        genomes = [g for _, g in state.final_generation]
        assert len(genomes) == 24
        thr = {}
        for workers in (4, 2, 1):
            subset = genomes if workers > 1 else genomes[:8]
            pool = EvaluationPool(spec, workers)
            try:
                t0 = time.perf_counter()
                res = pool.evaluate(subset)
                dt = time.perf_counter() - t0
            finally:
                pool.close()
            rollouts = len(subset) * len(spec.terrains)
            thr[workers] = {"seconds": dt, "rollouts": rollouts, "rollouts_per_s": rollouts / dt,
                            "s_per_24x4_generation": dt * 24 / len(subset)}
            print(f"   {key:5s} workers {workers}: {rollouts} rollouts in {dt:.1f} s -> "
                  f"{rollouts / dt:.2f} rollouts/s, a 24x4 generation = {dt * 24 / len(subset):.1f} s",
                  flush=True)
            if workers == 4:
                pop_results[key] = res
        results[f"throughput_{key}"] = thr

    # 3. per-floor rank correlation across the population
    print("== 3. per-floor Spearman correlation over the last population", flush=True)
    for key, res in pop_results.items():
        names = [t.name for t in specs[key][0].terrains]
        per_floor = {n: np.array([r["terrains"][n]["fitness"] for r in res]) for n in names}
        mean_f = np.mean([per_floor[n] for n in names], axis=0)
        table = {}
        for a in names:
            table[a] = {b: round(spearman(per_floor[a], per_floor[b]), 2) for b in names}
            table[a]["mean"] = round(spearman(per_floor[a], mean_f), 2)
            # mean of the other three
            others = np.mean([per_floor[b] for b in names if b != a], axis=0)
            table[a]["mean_of_others"] = round(spearman(others, mean_f), 2)
            print(f"   {key:5s} {a:14s} " + " ".join(f"{b[:6]}={table[a][b]:+.2f}" for b in names)
                  + f"  vs mean={table[a]['mean']:+.2f}  mean-without-it vs mean={table[a]['mean_of_others']:+.2f}"
                  + f"  floor mean {per_floor[a].mean():+.3f} std {per_floor[a].std():.3f}", flush=True)
        # how often the argmax agrees
        top_mean = int(np.argmax(mean_f))
        agree = {n: int(np.argmax(per_floor[n]) == top_mean) for n in names}
        print(f"   {key:5s} population fitness std {mean_f.std():.3f}; best-by-floor == best-by-mean: {agree}", flush=True)
        results[f"floor_corr_{key}"] = table

    # 4. ruggedness probe around the champion
    print("== 4. ruggedness: champion + N(0, sigma^2 I), 6 samples per sigma, 4 floors", flush=True)
    rng = np.random.default_rng(2026)
    for key, (spec, state) in specs.items():
        champ = np.asarray(state.champion["genome"])
        sigmas = (0.0005, 0.002, 0.008, 0.03) if key == "legs" else (0.0005, 0.002, 0.008, 0.03)
        genomes, labels = [champ], ["champion"]
        for s in sigmas:
            for _ in range(6):
                genomes.append(np.clip(champ + rng.normal(0, s, champ.size), -1, 1)); labels.append(s)
        pool = EvaluationPool(spec, 4)
        try:
            res = pool.evaluate(genomes)
        finally:
            pool.close()
        f = np.array([r["fitness"] for r in res])
        print(f"   {key:5s} champion re-evaluated {f[0]:+.4f} (best.json {state.champion['fitness']:+.4f})", flush=True)
        probe = {}
        for s in sigmas:
            v = f[[i for i, l in enumerate(labels) if l == s]]
            probe[s] = {"mean": float(v.mean()), "std": float(v.std()), "max": float(v.max()), "min": float(v.min())}
            print(f"   {key:5s} sigma {s:<7g} mean {v.mean():+.3f} std {v.std():.3f} min {v.min():+.3f} max {v.max():+.3f} "
                  f"(delta vs champion: mean {v.mean() - f[0]:+.3f}, best {v.max() - f[0]:+.3f})", flush=True)
        results[f"ruggedness_{key}"] = probe

    (OUT / "bench_results.json").write_text(json.dumps(results, indent=2, default=str))
    print("done", flush=True)


if __name__ == "__main__":
    main()
