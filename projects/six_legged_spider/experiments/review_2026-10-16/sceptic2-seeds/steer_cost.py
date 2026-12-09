"""Steering gain 2 vs 0 on the race24-cpg champion: 15 s training window and 30 s race, 4 floors."""
import dataclasses, sys, time
from pathlib import Path
import numpy as np
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller

run = Path(sys.argv[1])
spec, genome = load_champion(run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
print(f"{run.name}: controller {spec.controller}, steering_gain in run = {spec.sim.steering_gain}")
for gain in (spec.sim.steering_gain, 0.0):
    sim_config = dataclasses.replace(spec.sim, steering_gain=gain)
    for dur in (15.0, 30.0):
        tot = []
        for name in ("flat", "linoleum", "carpet", "rugged_carpet"):
            sim = HexapodSim(spec.morphology, terrain_for(spec, name, None), sim_config)
            ctl = make_controller(spec.controller, params, sim.control_dt)
            t0 = time.time()
            r = sim.rollout(ctl, dur, measure_legs=True)
            tot.append(r.fitness)
            print(f"  gain {gain:g} dur {dur:4.0f}s {name:>14s}: fitness {r.fitness:+.3f} forward {r.forward:+.3f} "
                  f"lateral {r.lateral:+.3f} yaw {np.degrees(r.yaw):+.1f} deg  3m {r.time_to_3m}  legs {None if r.min_leg_gap is None else round(r.min_leg_gap*100,2)} cm "
                  f"too_low {r.body_too_low:.3f} too_close {r.legs_too_close:.3f}  [{time.time()-t0:.1f}s]")
        print(f"  gain {gain:g} dur {dur:4.0f}s MEAN fitness {np.mean(tot):+.4f}")
