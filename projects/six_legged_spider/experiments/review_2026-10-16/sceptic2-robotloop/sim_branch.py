"""Reference: an ordinary sim branch (popsize 24, sigma 0.1, 60 generations = 1440 evals)
under the same out-of-range 'robot' model, i.e. what re-evolving in sim recovers."""
import sys, json, time, math
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import cma
from hexapod.simulation import HexapodSim, Scenario, NOMINAL
from hexapod.controller import GaitEncoding, OscillatorController
from hexapod.replay import load_champion, terrain_for
ROOT = Path("/Users/user/Desktop/Research Robotics")
spec, x0 = load_champion(ROOT / "runs/fast-l-robust")
enc = GaitEncoding(spec.symmetry)
scen = Scenario(servo_scale=0.7, extra_delay=0.06, extra_payload=0.4)
robot = HexapodSim(spec.morphology, terrain_for(spec, "flat"), spec.sim)
def run(x, duration=15.0):
    return robot.rollout(OscillatorController(enc.decode(np.asarray(x, float))), duration, scenario=scen, measure_legs=True)
t0 = time.time()
es = cma.CMAEvolutionStrategy(x0, 0.1, {"popsize": 24, "seed": 1, "bounds": [-1.0, 1.0], "verbose": -9})
best, bx, hist = -math.inf, None, []
for g in range(60):
    X = es.ask(); F = []
    for x in X:
        f = run(x).fitness; F.append(-f)
        if f > best: best, bx = f, np.array(x)
    es.tell(X, F); hist.append(round(-min(F), 3))
    if g % 10 == 9: print(f"gen {g+1} best_ever {best:.3f} gen_best {-min(F):.3f} sigma {es.sigma:.3f} ({time.time()-t0:.0f}s)", flush=True)
r = run(bx); rr = run(bx, 30.0)
print(json.dumps(dict(step="sim_branch_1440", best=round(best, 3), fitness15=round(r.fitness, 3), forward15=round(r.forward, 3),
      legs_cm=round(r.min_leg_gap * 100, 1), clear_cm=round(r.min_clearance * 100, 1), race30_forward=round(rr.forward, 3), t3m=rr.time_to_3m,
      per10=hist[9::10], seconds=round(time.time() - t0))), flush=True)
