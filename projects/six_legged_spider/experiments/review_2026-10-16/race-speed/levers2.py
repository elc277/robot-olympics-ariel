"""Sim-config levers for any controller (networks included) + stacked CPG variants."""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402

run = sys.argv[1]
floors = sys.argv[2:] or ["flat", "linoleum"]
spec, genome = load_champion(PROJECT / "runs" / run)
base = encoding_for(spec.controller, spec.symmetry).decode(genome)
is_cpg = spec.controller == "oscillator"


def amp(scale_hip):
    a = base.amplitude.copy(); a[:, 0] *= scale_hip
    return replace(base, amplitude=a)


variants = [
    ("baseline", {}),
    ("no slew limit", {"sim": replace(spec.sim, max_joint_speed=None)}),
    ("servo x1.25", {"scenario": Scenario(servo_scale=1.25)}),
    ("payload +0.25", {"scenario": Scenario(extra_payload=0.25)}),
    ("phase 0.25", {"scenario": Scenario(phase=0.25)}),
    ("phase 0.5", {"scenario": Scenario(phase=0.5)}),
    ("phase 0.75", {"scenario": Scenario(phase=0.75)}),
    ("delay 30 ms", {"scenario": Scenario(extra_delay=0.03)}),
]
if is_cpg:
    variants += [
        ("no slew + hip x1.1", {"sim": replace(spec.sim, max_joint_speed=None), "params": amp(1.1)}),
        ("no slew + hip x1.2", {"sim": replace(spec.sim, max_joint_speed=None), "params": amp(1.2)}),
        ("no slew + phase .25", {"sim": replace(spec.sim, max_joint_speed=None), "scenario": Scenario(phase=0.25)}),
        ("hip x1.1 + phase .25", {"params": amp(1.1), "scenario": Scenario(phase=0.25)}),
        ("no slew + freq x0.85", {"sim": replace(spec.sim, max_joint_speed=None), "params": replace(base, frequency=base.frequency * 0.85)}),
        ("no slew + freq x1.15", {"sim": replace(spec.sim, max_joint_speed=None), "params": replace(base, frequency=base.frequency * 1.15)}),
    ]
sims = {}
rows = []
for name, mod in variants:
    params = mod.get("params", base); sim_cfg = mod.get("sim", spec.sim); sc = mod.get("scenario", Scenario())
    row = {"variant": name}
    for floor in floors:
        key = (floor, id(sim_cfg))
        if key not in sims:
            sims[key] = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_cfg)
        sim = sims[key]
        controller = make_controller(spec.controller, params, sim.control_dt)
        r = sim.rollout(controller, 30.0, scenario=sc, measure_legs=True)
        row[floor] = {"t3m": r.time_to_3m, "forward30": round(r.forward, 3), "lateral": round(r.lateral, 3),
                      "yaw_deg": round(float(np.degrees(r.yaw)), 1), "min_gap_cm": round((r.min_leg_gap or 0) * 100, 2),
                      "legs_close": round(r.legs_too_close, 4), "min_clear_cm": round(r.min_clearance * 100, 2),
                      "too_low": round(r.body_too_low, 4), "failed": r.failed}
    rows.append(row)
    print(json.dumps(row), flush=True)
(OUT / f"levers2_{run}.json").write_text(json.dumps(rows, indent=1))
