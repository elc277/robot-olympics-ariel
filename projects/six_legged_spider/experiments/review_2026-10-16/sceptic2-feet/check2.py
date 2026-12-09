import sys, json
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
R = Path("/Users/user/Desktop/Research Robotics/runs")
name = sys.argv[1]
spec, genome = load_champion(R / name)
print("sim:", {k: v for k, v in spec.sim.__dict__.items() if k.startswith("servo") or k in ("max_joint_speed", "control_delay")})
for scale in (0.5, 1.0, 2.0):
    for floor in ("linoleum", "carpet", "rugged_carpet"):
        sim = HexapodSim(spec.morphology, spec.terrain(floor), replace(spec.sim, foot_friction_scale=scale))
        params = encoding_for(spec.controller, spec.symmetry).decode(genome)
        r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 15.0, measure_legs=True)
        print(json.dumps(dict(run=name, floor=floor, scale=scale, t3m=r.time_to_3m, fwd=round(r.forward, 2), legs_cm=round((r.min_leg_gap or 0)*100, 2), clear_cm=round(r.min_clearance*100, 2), failed=r.failed))); sys.stdout.flush()
