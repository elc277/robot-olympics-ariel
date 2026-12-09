"""Read-only: parent vs b1 vs b2 champions on unseen rugged layouts (bump seeds
1..14; 8..14 never used by bench3) and the 3 fixed floors, 15 s fitness and
30 s race (time to 3 m, leg gap, clearance). Single process."""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

RUNS = ["race24-legs-forever", "race24-legs-forever-b1", "race24-legs-forever-b2"]
SEEDS = list(range(1, 15))
out = {}
for run in RUNS:
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    rec = {"rugged15": {}, "rugged30": {}, "fixed15": {}, "fixed30": {}}
    for k in [0] + SEEDS:
        terrain = terrain_for(spec, "rugged_carpet")
        if k: terrain = replace(terrain, seed=terrain.seed + k)
        sim = HexapodSim(spec.morphology, terrain, spec.sim)
        for dur, key in ((15.0, "rugged15"), (30.0, "rugged30")):
            ctrl = make_controller(spec.controller, params, sim.control_dt)
            r = sim.rollout(ctrl, dur, scenario=Scenario(bump_seed=k), measure_legs=True)
            rec[key][k] = dict(fitness=r.fitness, t3=r.time_to_3m, forward=r.forward, min_leg_gap=r.min_leg_gap,
                               legs_too_close=r.legs_too_close, min_clearance=r.min_clearance,
                               body_too_low=r.body_too_low, failed=r.failed)
    for name in ("flat", "linoleum", "carpet"):
        sim = HexapodSim(spec.morphology, terrain_for(spec, name), spec.sim)
        for dur, key in ((15.0, "fixed15"), (30.0, "fixed30")):
            ctrl = make_controller(spec.controller, params, sim.control_dt)
            r = sim.rollout(ctrl, dur, measure_legs=True)
            rec[key][name] = dict(fitness=r.fitness, t3=r.time_to_3m, forward=r.forward, min_leg_gap=r.min_leg_gap,
                                  legs_too_close=r.legs_too_close, min_clearance=r.min_clearance,
                                  body_too_low=r.body_too_low, failed=r.failed)
    out[run] = rec
    f = rec["rugged15"]
    seen = [f[k]["fitness"] for k in SEEDS[:7]]; fresh = [f[k]["fitness"] for k in SEEDS[7:]]
    t3 = [rec["rugged30"][k]["t3"] for k in SEEDS]
    print(f"{run:26s} rugged15 train-layout {f[0]['fitness']:+.3f} | seeds1-7 mean {np.mean(seen):+.3f} | seeds8-14 mean {np.mean(fresh):+.3f} | all14 {np.mean(seen+fresh):+.3f} sd {np.std(seen+fresh):.3f}")
    print(f"{'':26s} rugged30 t3m seeds1-14: " + " ".join("None" if t is None else f"{t:.1f}" for t in t3) + f" | mean {np.mean([t for t in t3 if t is not None]):.2f}")
    print(f"{'':26s} rugged30 min leg gap (cm) seeds1-14: " + " ".join(f"{100*rec['rugged30'][k]['min_leg_gap']:.1f}" for k in SEEDS)
          + " | legs_too_close frac mean " + f"{np.mean([rec['rugged30'][k]['legs_too_close'] for k in SEEDS]):.3f}"
          + " | min clearance (cm) " + " ".join(f"{100*rec['rugged30'][k]['min_clearance']:.1f}" for k in SEEDS))
    fx = rec["fixed15"]; fx30 = rec["fixed30"]
    print(f"{'':26s} fixed floors 15 s fitness: " + " ".join(f"{n}={fx[n]['fitness']:+.3f}" for n in fx)
          + " | 30 s t3m: " + " ".join(f"{n}={fx30[n]['t3']:.2f}" for n in fx30)
          + " | 30 s min leg gap cm: " + " ".join(f"{n}={100*fx30[n]['min_leg_gap']:.1f}" for n in fx30))
    allk = [0] + SEEDS
    mean4_train = np.mean([fx["flat"]["fitness"], fx["linoleum"]["fitness"], fx["carpet"]["fitness"], f[0]["fitness"]])
    print(f"{'':26s} 4-floor mean training layout {mean4_train:+.3f} (best.json {json.loads((ROOT/'runs'/run/'best.json').read_text())['fitness']:+.3f})")
# paired differences
p = out["race24-legs-forever"]["rugged15"]
for b in RUNS[1:]:
    d = [out[b]["rugged15"][k]["fitness"] - p[k]["fitness"] for k in SEEDS]
    dt = [out[b]["rugged30"][k]["t3"] - out["race24-legs-forever"]["rugged30"][k]["t3"] for k in SEEDS
          if out[b]["rugged30"][k]["t3"] is not None and out["race24-legs-forever"]["rugged30"][k]["t3"] is not None]
    print(f"PAIRED {b} - parent: rugged15 fitness diff mean {np.mean(d):+.3f} sd {np.std(d, ddof=1):.3f} se {np.std(d, ddof=1)/np.sqrt(len(d)):.3f} "
          f"wins {sum(x>0 for x in d)}/{len(d)} | t3m diff mean {np.mean(dt):+.2f} s, wins(faster) {sum(x<0 for x in dt)}/{len(dt)}")
Path(__file__).with_name("unseen_race.json").write_text(json.dumps(out, indent=1, default=str))
