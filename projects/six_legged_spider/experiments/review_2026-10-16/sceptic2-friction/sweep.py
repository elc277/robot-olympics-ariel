"""Sceptic check: how much do the floor placeholders (friction, torsional/condim,
contact softness) and payload matter for the race controller fast-l-robust?
30 s races, read-only."""
import json, sys, time
from dataclasses import replace
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, Scenario
from hexapod.terrain import TERRAINS

RUN = sys.argv[1] if len(sys.argv) > 1 else "fast-l-robust"
spec, genome = load_champion(ROOT / "runs" / RUN)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)

cases = []
for mu in (0.2, 0.3, 0.4, 0.5, 0.6):
    cases.append((f"linoleum mu={mu}", replace(spec.terrain("linoleum"), friction=mu), {}, {}))
for mu in (0.6, 0.75, 0.9, 1.05, 1.2):
    cases.append((f"carpet mu={mu}", replace(spec.terrain("carpet"), friction=mu), {}, {}))
cases.append(("carpet condim3 tors0.005", replace(spec.terrain("carpet"), condim=3, torsional=0.005), {}, {}))
cases.append(("carpet tors0.1", replace(spec.terrain("carpet"), torsional=0.1), {}, {}))
for mu in (0.7, 0.9, 1.1):
    cases.append((f"rugged mu={mu}", replace(spec.terrain("rugged_carpet"), friction=mu), {}, {}))
for p in (0.3, 0.6):
    cases.append((f"flat payload+{p}kg", spec.terrain("flat"), {"extra_payload": p}, {}))
    cases.append((f"linoleum payload+{p}kg", spec.terrain("linoleum"), {"extra_payload": p}, {}))
for tc in (0.05, 0.1):
    for floor in ("flat", "linoleum", "carpet"):
        cases.append((f"{floor} solref={tc}", spec.terrain(floor), {}, {"solref": tc}))

rows = []
print(f"{RUN}: {'case':28s} {'3m':>6s} {'fwd30':>6s} {'lat':>6s} {'legs cm':>7s} {'body cm':>7s} flags")
for name, terrain, scen, model_edit in cases:
    t0 = time.time()
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    if "solref" in model_edit:
        sim.model.geom_solref[sim._floor, 0] = model_edit["solref"]
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(ctrl, 30.0, scenario=Scenario(**scen), measure_legs=True)
    t3 = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.2f}"
    legs = "-" if r.min_leg_gap is None else f"{r.min_leg_gap*100:.1f}"
    flags = ("FAIL " if r.failed else "") + ("LEGS " if r.legs_too_close else "") + ("LOW" if r.body_too_low else "")
    print(f"{'':{len(RUN)+2}s}{name:28s} {t3:>6s} {r.forward:6.2f} {r.lateral:+6.2f} {legs:>7s} {r.min_clearance*100:7.1f} {flags}  ({time.time()-t0:.0f}s)", flush=True)
    rows.append({"case": name, "t3m": r.time_to_3m, "forward": r.forward, "lateral": r.lateral,
                 "yaw": r.yaw, "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance,
                 "legs_too_close": r.legs_too_close, "body_too_low": r.body_too_low, "failed": r.failed})
(OUT / f"sweep_{RUN}.json").write_text(json.dumps(rows, indent=1))
