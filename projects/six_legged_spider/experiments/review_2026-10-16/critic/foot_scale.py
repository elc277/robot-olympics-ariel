import sys, math
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
for run in ("fast-l-robust", "race24-legs-forever"):
    spec, genome = load_champion(Path(f"/Users/user/Desktop/Research Robotics/runs/{run}"))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for scale in (0.5, 1.0, 2.0):
        for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
            sim = HexapodSim(spec.morphology, spec.terrain(floor), replace(spec.sim, foot_friction_scale=scale))
            r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, measure_legs=True)
            print(f"{run:20s} foot x{scale:<4} {floor:14s} t3m={r.time_to_3m} fwd30={r.forward:5.2f} legs={(r.min_leg_gap or 0)*100:5.2f}cm clear={r.min_clearance*100:5.2f} low={r.body_too_low:.2f} close={r.legs_too_close:.2f} yaw={math.degrees(r.yaw):6.1f} failed={r.failed}")
            sys.stdout.flush()
