import sys, time, json
from pathlib import Path
PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
spec, genome = load_champion(PROJECT / "runs" / "fast-l-robust")
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
print("freq", params.frequency, "cycle", 1/params.frequency, "offset@0.25", 0.25/params.frequency)
sim = HexapodSim(spec.morphology, terrain_for(spec, "flat"), spec.sim)
for ph in (0.0, 0.25):
    c = make_controller(spec.controller, params, sim.control_dt)
    t0 = time.time()
    r = sim.rollout(c, 30.0, scenario=Scenario(phase=ph), measure_legs=True)
    print(json.dumps({"phase": ph, "t3m": r.time_to_3m, "fwd30": round(r.forward,3), "gap_cm": round(r.min_leg_gap*100,2), "clear_cm": round(r.min_clearance*100,2), "wall_s": round(time.time()-t0,1)}))
