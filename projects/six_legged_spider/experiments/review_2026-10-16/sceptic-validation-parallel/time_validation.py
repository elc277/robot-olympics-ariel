import json, sys, time
import numpy as np
ROOT = "/Users/user/Desktop/Research Robotics"
sys.path.insert(0, ROOT)
from hexapod import evolve as ev

run = sys.argv[1] if len(sys.argv) > 1 else "fast-l-robust"
cfg = json.load(open(f"{ROOT}/runs/{run}/config.json"))
spec = ev.EvalSpec.from_dict(cfg["spec"])
evo = dict(cfg["evolution"])
if evo.get("randomization"):
    evo["randomization"] = ev.Randomization(**evo["randomization"])
if evo.get("friction_range"):
    evo["friction_range"] = tuple(evo["friction_range"])
config = ev.EvolutionConfig(**evo)
best = json.load(open(f"{ROOT}/runs/{run}/best.json"))
genome = np.asarray(best["genome"])
evaluator = ev.Evaluator(spec)
vs = ev.validation_scenarios(config)
vf = ev.validation_frictions(config)
print("floors", [t.name for t in spec.terrains], "validation scenarios", len(vs), "frictions", vf)

t = time.perf_counter(); r0 = evaluator.evaluate(genome); w = time.perf_counter() - t
print(f"warm-up nominal {len(spec.terrains)} rollouts: {w:.2f} s")
t = time.perf_counter(); r = evaluator.evaluate(genome, vf, vs); v = time.perf_counter() - t
n = len(r["terrains"])
print(f"VALIDATION one job: {n} rollouts in {v:.2f} s = {v/n:.3f} s/rollout; fitness {r['fitness']:.4f} (best.json {best['fitness']:.4f})")

print("per rollout (floor, scenario index -> seconds):")
per = {}
for name, sim in evaluator._sims.items():
    for i, sc in enumerate(vs):
        t = time.perf_counter()
        evaluator._rollout(evaluator._sim_for(name, sc.bump_seed), genome, sc)
        per[(name, i)] = time.perf_counter() - t
for k, s in per.items():
    print(f"  {k[0]:14s} #{k[1]} {s:.3f}")
print("scenarios:", [str(s) for s in vs])

rng = np.random.default_rng(123)
ts = config.randomization.draw(rng, config.randomization.samples)
t = time.perf_counter(); rt = evaluator.evaluate(genome, (), ts); tt = time.perf_counter() - t
print(f"TRAINING-style job: {len(rt['terrains'])} rollouts in {tt:.2f} s = {tt/len(rt['terrains']):.3f} s/rollout")
