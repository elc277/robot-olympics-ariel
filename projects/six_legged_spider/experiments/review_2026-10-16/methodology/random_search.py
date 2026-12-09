"""Random-search baselines at the CMA-ES budget (read-only review script).

Two samplers, each N genomes scored exactly like the matching CMA-ES run:
  uniform  : x ~ U[-1, 1]^19 (no prior knowledge)
  prior    : x ~ prior + N(0, 0.25^2) clipped to [-1, 1]  (= CMA-ES generation 0 repeated, no adaptation)
Reports the best-so-far after 240 / 1200 / 2400 evaluations (= 10 / 50 / 100 generations of 24).
Writes nothing inside the project.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)

from hexapod.controller import encoding_for  # noqa: E402
from hexapod.evolve import Evaluator  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402

CASES = {
    # label: (run whose spec is copied, N per sampler)
    "flat-short (short body, flat, no leg rule)": ("flat-short", 2400),
    "knee45-thigh2-spine2 (24-brick body, 3 floors, leg rule)": ("speed-ariel-knee45-thigh2-spine2", 1200),
}
_EV: dict = {}


def job(args: tuple) -> tuple:
    run, sampler, i, genome = args
    if run not in _EV:
        spec, _ = load_champion(Path("runs") / run)
        _EV[run] = Evaluator(spec)
    return (run, sampler, i, _EV[run].evaluate(np.asarray(genome))["fitness"])


def main() -> None:
    jobs = []
    for label, (run, n) in CASES.items():
        spec, _ = load_champion(Path("runs") / run)
        enc = encoding_for(spec.controller, spec.symmetry)
        rng = np.random.default_rng(42)
        uniform = rng.uniform(-1, 1, size=(n, enc.size))
        prior = np.clip(enc.prior() + 0.25 * rng.standard_normal((n, enc.size)), -1, 1)
        jobs += [(run, "uniform", i, g.tolist()) for i, g in enumerate(uniform)]
        jobs += [(run, "prior", i, g.tolist()) for i, g in enumerate(prior)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(job, jobs, chunksize=8))
    for label, (run, n) in CASES.items():
        print(f"\n=== {label}: N={n} per sampler")
        for sampler in ("uniform", "prior"):
            f = np.array([r[3] for r in sorted((x for x in rows if x[0] == run and x[1] == sampler), key=lambda x: x[2])])
            best = np.maximum.accumulate(f)
            marks = [m for m in (24, 240, 1200, 2400) if m <= n]
            print(f"  {sampler:8s}: best after " + ", ".join(f"{m} evals = {best[m-1]:.3f}" for m in marks)
                  + f"; mean {f.mean():.3f}, share > 1.0 m: {(f > 1).mean():.3%}, share > 2.0 m: {(f > 2).mean():.3%}")


if __name__ == "__main__":
    main()
