"""Time the champion validation job of fast-l-robust in one process."""
import json, time, sys
import numpy as np
sys.path.insert(0, ".")
from hexapod.evolve import (Evaluator, EvalSpec, EvolutionConfig, validation_scenarios,
                            validation_frictions, NOMINAL)

cfg = json.load(open("runs/fast-l-robust/config.json"))
best = json.load(open("runs/fast-l-robust/best.json"))
spec = EvalSpec.from_dict(cfg["spec"])
config = EvolutionConfig.from_dict(cfg["evolution"]) if hasattr(EvolutionConfig, "from_dict") else None
if config is None:
    from dataclasses import fields
    from hexapod.evolve import Randomization
    ev = dict(cfg["evolution"]); ev["randomization"] = Randomization(**ev["randomization"])
    config = EvolutionConfig(**ev)
genome = np.asarray(best["genome"])
ev = Evaluator(spec)
scen = validation_scenarios(config); fr = validation_frictions(config)
print("validation set:", len(scen), "scenarios x", len(spec.terrains), "terrains, frictions", fr)
# warm-up (builds bump sims)
ev.evaluate(genome, fr, scen)
for rep in range(2):
    t = time.perf_counter(); r = ev.evaluate(genome, fr, scen); dt = time.perf_counter() - t
    print(f"validation job (16 rollouts), single process: {dt:.2f} s  fitness {r['fitness']:.4f}")
# per-terrain nominal cost
for name, sim in ev._sims.items():
    t = time.perf_counter(); ev._rollout(sim, genome, NOMINAL); print(f"  nominal {name:14s} {time.perf_counter()-t:.3f} s")
for i, s in enumerate(scen[1:], 1):
    t = time.perf_counter()
    for name, sim in ev._sims.items():
        ev._rollout(ev._sim_for(name, s.bump_seed), genome, s)
    print(f"  scenario {i} over 4 terrains {time.perf_counter()-t:.3f} s  {s}")
# training-style job: 3 drawn scenarios x 4 terrains = 12 rollouts
rng = np.random.default_rng(7)
train = config.randomization.draw(rng, config.randomization.samples)
t = time.perf_counter(); ev.evaluate(genome, (), train); print(f"training job (12 rollouts), single process: {time.perf_counter()-t:.2f} s")
t = time.perf_counter(); ev.evaluate(genome, (), ()); print(f"nominal job (4 rollouts), single process: {time.perf_counter()-t:.2f} s")
