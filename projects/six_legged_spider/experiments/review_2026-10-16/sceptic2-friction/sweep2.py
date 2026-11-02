"""Follow-up: gradient of torsional friction, rolling friction and contact softness
for fast-l-robust (30 s races, read-only)."""
import json, sys
from dataclasses import replace
from pathlib import Path
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
RUN = sys.argv[1] if len(sys.argv) > 1 else "fast-l-robust"
spec, genome = load_champion(ROOT / "runs" / RUN)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
cases = []
for tors in (0.01, 0.03, 0.05):
    cases.append((f"carpet tors={tors}", replace(spec.terrain("carpet"), torsional=tors), {}))
cases.append(("carpet rolling=0.001", replace(spec.terrain("carpet"), rolling=0.001), {}))
cases.append(("carpet rolling=0.005", replace(spec.terrain("carpet"), rolling=0.005), {}))
for tc in (0.01, 0.03, 0.04):
    for floor in ("flat", "linoleum", "carpet"):
        cases.append((f"{floor} solref={tc}", spec.terrain(floor), {"solref": tc}))
cases.append(("rugged solref=0.05", spec.terrain("rugged_carpet"), {"solref": 0.05}))
cases.append(("rugged tors=0.05", replace(spec.terrain("rugged_carpet"), torsional=0.05), {}))
# softness via solimp (impedance) instead of time constant: lower impedance = softer
cases.append(("carpet solimp=0.5,0.8", spec.terrain("carpet"), {"solimp": (0.5, 0.8)}))
cases.append(("flat solimp=0.5,0.8", spec.terrain("flat"), {"solimp": (0.5, 0.8)}))
rows = []
print(f"{RUN}: {'case':28s} {'3m':>6s} {'fwd30':>6s} {'lat':>6s} {'legs cm':>7s} {'body cm':>7s} flags")
for name, terrain, edit in cases:
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    if "solref" in edit:
        sim.model.geom_solref[sim._floor, 0] = edit["solref"]
    if "solimp" in edit:
        sim.model.geom_solimp[sim._floor, 0], sim.model.geom_solimp[sim._floor, 1] = edit["solimp"]
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(ctrl, 30.0, measure_legs=True)
    t3 = "DNF" if r.time_to_3m is None else f"{r.time_to_3m:.2f}"
    legs = "-" if r.min_leg_gap is None else f"{r.min_leg_gap*100:.1f}"
    flags = ("FAIL " if r.failed else "") + ("LEGS " if r.legs_too_close else "") + ("LOW" if r.body_too_low else "")
    print(f"{'':{len(RUN)+2}s}{name:28s} {t3:>6s} {r.forward:6.2f} {r.lateral:+6.2f} {legs:>7s} {r.min_clearance*100:7.1f} {flags}", flush=True)
    rows.append({"case": name, "t3m": r.time_to_3m, "forward": r.forward, "lateral": r.lateral,
                 "min_leg_gap": r.min_leg_gap, "min_clearance": r.min_clearance,
                 "legs_too_close": r.legs_too_close, "body_too_low": r.body_too_low, "failed": r.failed})
(OUT / f"sweep2_{RUN}.json").write_text(json.dumps(rows, indent=1))
