"""Sceptic test for the 'servo-hypothesis family' opportunity.

Hypothesis H = the grid's centre (stall 1.0 N m, no-load speed 4.5 rad/s, geared
otherwise), i.e. a 'measured' servo that is NOT the one any gait was evolved for.
Compare, on the 24-brick race body (runs/speed-geared-knee45-thigh2-spine2's spec,
3 training floors):
  (0) the 1.32 N m / 5.82 rad/s champion raced as-is under H  (= 'no family, no branch')
  (1) a 50-generation branch from it under H, sigma0 0.1       (= 'one anchor member + lab-day branch')
  (2) an 80-generation run from the tripod prior under H       (= 'a family member evolved for H')
Everything is written under the scratchpad; 2 workers; read-only on the project.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
import os
os.chdir(PROJECT)

from hexapod.calibration import Calibration  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.evolve import EvolutionConfig, evolve  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

OUT = Path(__file__).resolve().parent
PARENT = PROJECT / "runs/speed-geared-knee45-thigh2-spine2"
H = {"servo_torque_limit": 1.0, "max_joint_speed": 4.5}
RACE_FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")


def race(spec, genome, label):
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    out = {}
    for f in RACE_FLOORS:
        sim = HexapodSim(spec.morphology, spec.terrain(f), spec.sim)
        r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, measure_legs=True)
        out[f] = {"t3m": r.time_to_3m, "fwd15_est": None, "forward30": round(r.forward, 2),
                  "legs_cm": None if r.min_leg_gap is None else round(r.min_leg_gap * 100, 1),
                  "clear_cm": round(r.min_clearance * 100, 1), "lateral": round(r.lateral, 2),
                  "failed": r.failed, "legs_too_close": round(r.legs_too_close, 3),
                  "body_too_low": round(r.body_too_low, 3)}
        # 15 s fitness on the same floor, as training would score it
        r15 = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 15.0, measure_legs=True)
        out[f]["fit15"] = round(r15.fitness, 3)
        out[f]["fwd15"] = round(r15.forward, 2)
    print(f"RACE {label}: {json.dumps(out)}", flush=True)
    return out


def main():
    spec0, genome0 = load_champion(PARENT)
    cal = Calibration(sim={**spec0.calibration.sim, **H} if spec0.calibration else H,
                      terrain_friction={}, source="sceptic hypothesis H (stall 1.0, speed 4.5)")
    spec = replace(spec0, sim=replace(spec0.sim, **H), calibration=cal)
    print("spec.sim:", json.dumps(spec.sim.__dict__), flush=True)
    results = {"as_is_under_H": race(spec, genome0, "parent champion as-is under H")}

    t = time.perf_counter()
    cfg = EvolutionConfig(generations=50, popsize=24, sigma0=0.1, seed=42, workers=2)
    rec = evolve(spec, cfg, OUT / "branch-H", start_genome=genome0,
                 lineage={"run": str(PARENT), "start": "champion", "note": "sceptic test"})
    print(f"BRANCH done: fitness {rec['fitness']:.3f} in {time.perf_counter() - t:.0f} s", flush=True)
    _, gb = load_champion(OUT / "branch-H")
    results["branch50_under_H"] = race(spec, gb, "branch 50 gens under H")

    t = time.perf_counter()
    cfg = EvolutionConfig(generations=80, popsize=24, sigma0=0.25, seed=42, workers=2)
    rec = evolve(spec, cfg, OUT / "scratch-H")
    print(f"SCRATCH done: fitness {rec['fitness']:.3f} in {time.perf_counter() - t:.0f} s", flush=True)
    _, gs = load_champion(OUT / "scratch-H")
    results["scratch80_under_H"] = race(spec, gs, "scratch 80 gens under H")

    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
