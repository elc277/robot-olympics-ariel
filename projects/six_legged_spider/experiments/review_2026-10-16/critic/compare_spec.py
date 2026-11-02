"""Replay each specialist branch champion vs fast-l-robust on each floor (nominal, steering on, 30 s race)."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
O = "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic/spec"
runs = {"fast-l-robust": Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust")}
for p in sorted(glob.glob(O + "/spec-*")):
    if Path(p, "best.json").exists(): runs[Path(p).name] = Path(p)
sims = {}
for name, rd in runs.items():
    spec, genome = load_champion(rd)
    b = json.loads((rd / "best.json").read_text())
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    row = {"run": name, "validated_fitness": round(b["fitness"], 3), "gens": b.get("generations_completed")}
    for f in ("flat", "linoleum", "carpet", "rugged_carpet"):
        if f not in sims: sims[f] = HexapodSim(spec.morphology, spec.terrain(f), spec.sim)
        r = sims[f].rollout(make_controller(spec.controller, params, sims[f].control_dt), 30.0, measure_legs=True)
        row[f] = f"{r.time_to_3m} s, fwd15~{round(r.forward/2,2)}, legs {round((r.min_leg_gap or 0)*100,1)} cm, clear {round(r.min_clearance*100,1)} cm"
    print(json.dumps(row))
