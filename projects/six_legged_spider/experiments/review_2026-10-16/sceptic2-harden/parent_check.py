"""Score the race24-legs-forever champion (a) on the fixed validation set of the
proposed branch under 1 cm vs 2 cm leg rules, (b) under single-factor
perturbations, to see what breaks the legs at 0.5 s and what the hardening
branch starts from.  Read-only: no files written in runs/."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.evolve import Evaluator, EvalSpec, EvolutionConfig, Randomization, validation_scenarios
from hexapod.simulation import Scenario, NOMINAL

run = Path("/Users/user/Desktop/Research Robotics/runs/race24-legs-forever")
saved = json.loads((run / "config.json").read_text())
genome = np.asarray(json.loads((run / "best.json").read_text())["genome"])
spec = EvalSpec.from_dict(saved["spec"])
cfg = EvolutionConfig.from_dict(saved["evolution"])
cfg = replace(cfg, randomization=Randomization())
val = validation_scenarios(cfg)
print("validation scenarios:", [s.to_dict() for s in val])

def show(tag, res):
    for name, r in res["terrains"].items():
        print(f"  {tag:14s} {name:18s} fit {r['fitness']:+.3f} fwd {r['forward']:.2f} t3 {r['time_to_3m']} "
              f"legmin {None if r['min_leg_gap'] is None else round(r['min_leg_gap']*100,2)} cm close {r['legs_too_close']:.3f} "
              f"clr {round(r['min_clearance']*100,2)} low {r['body_too_low']:.3f} lat {r['lateral']:+.2f} yaw {np.degrees(r['yaw']):+.1f} failed {r['diverged'] or r['off_terrain'] or not r['upright']}")
    print(f"  {tag:14s} MEAN fitness {res['fitness']:+.3f}")

t0 = time.perf_counter()
for gap in (0.01, 0.02):
    ev = Evaluator(replace(spec, sim=replace(spec.sim, min_leg_gap=gap)))
    res = ev.evaluate(genome, (), val)
    print(f"\n=== A. validation set, leg rule {gap*100:.0f} cm, body 2 cm")
    show(f"leg{gap*100:.0f}", res)
print("A took", round(time.perf_counter() - t0, 1), "s")

print("\n=== B. single-factor perturbations, leg rule 1 cm (training rule), 15 s")
ev = Evaluator(replace(spec, sim=replace(spec.sim, min_leg_gap=0.01), terrains=tuple(t for t in spec.terrains if t.name in ("flat", "linoleum"))))
factors = {
    "nominal": NOMINAL,
    "phase0.25": Scenario(phase=0.25), "phase0.5": Scenario(phase=0.5), "phase0.75": Scenario(phase=0.75),
    "servo0.85": Scenario(servo_scale=0.85), "servo1.15": Scenario(servo_scale=1.15),
    "delay0.03": Scenario(extra_delay=0.03), "payload0.2": Scenario(extra_payload=0.2),
    "fric0.8": Scenario(friction_scale=0.8), "fric1.2": Scenario(friction_scale=1.2),
}
for tag, sc in factors.items():
    res = ev.evaluate(genome, (), (sc,))
    show(tag, res)
print("total", round(time.perf_counter() - t0, 1), "s")
