"""Short scratch CMA-ES runs on the cvn-cpg spec (16-brick body, 3 floors, leg rule), 60 generations,
2 workers, written only under the scratchpad. (a) 7-gene tripod encoding from its prior;
(b) 19-gene bilateral from a uniform random start, seeds 42 and 1."""
import os, sys, time
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT)); os.chdir(PROJECT)
from dataclasses import replace
from hexapod.evolve import EvolutionConfig, evolve
from hexapod.replay import load_champion

OUT = Path(sys.argv[1])

def main():
    spec, _ = load_champion(Path("runs/cvn-cpg"))
    cases = [
        ("mini-tripod7-s42", replace(spec, symmetry="tripod"), 42, None),
        ("mini-random-s42", spec, 42, np.random.default_rng(42).uniform(-1, 1, 19)),
        ("mini-random-s1", spec, 1, np.random.default_rng(1).uniform(-1, 1, 19)),
    ]
    for name, s, seed, x0 in cases:
        cfg = EvolutionConfig(generations=60, popsize=24, sigma0=0.25, seed=seed, workers=2)
        t = time.perf_counter()
        print(f"##### {name} start", flush=True)
        rec = evolve(s, cfg, OUT / name, start_genome=x0,
                     lineage=None if x0 is None else {"start": "uniform random", "rng_seed": seed})
        print(f"##### {name} done: fitness {rec['fitness']:.3f} in {time.perf_counter()-t:.0f} s", flush=True)

if __name__ == "__main__":
    main()
