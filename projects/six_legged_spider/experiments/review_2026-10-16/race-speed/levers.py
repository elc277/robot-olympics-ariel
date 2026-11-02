"""Cheap lever experiments: replay a CPG champion with one parameter changed.

Read-only w.r.t. the project. Each variant: 30 s race on the given floors.
Usage: levers.py <run> [floors...]
"""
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

RACE = 30.0
run = sys.argv[1]
FLOORS = sys.argv[2:] or ["flat", "linoleum"]
spec, genome = load_champion(PROJECT / "runs" / run)
base_params = encoding_for(spec.controller, spec.symmetry).decode(genome)


def amp(scale_hip=1.0, scale_knee=1.0):
    a = base_params.amplitude.copy()
    a[:, 0] *= scale_hip
    a[:, 1] *= scale_knee
    return replace(base_params, amplitude=a)


def knee_off(delta):
    o = base_params.offset.copy()
    o[:, 1] += delta
    return replace(base_params, offset=o)


VARIANTS: list[tuple[str, dict]] = [
    ("baseline", {}),
    ("hip_amp x1.1", {"params": amp(1.1)}),
    ("hip_amp x1.2", {"params": amp(1.2)}),
    ("hip_amp x1.3", {"params": amp(1.3)}),
    ("hip_amp x0.9", {"params": amp(0.9)}),
    ("knee_amp x1.15", {"params": amp(1.0, 1.15)}),
    ("knee_amp x0.85", {"params": amp(1.0, 0.85)}),
    ("freq x0.85", {"params": replace(base_params, frequency=base_params.frequency * 0.85)}),
    ("freq x1.15", {"params": replace(base_params, frequency=base_params.frequency * 1.15)}),
    ("freq x1.3", {"params": replace(base_params, frequency=base_params.frequency * 1.3)}),
    ("freq x1.5", {"params": replace(base_params, frequency=base_params.frequency * 1.5)}),
    ("duty -0.05", {"params": replace(base_params, duty=base_params.duty - 0.05)}),
    ("duty +0.05", {"params": replace(base_params, duty=base_params.duty + 0.05)}),
    ("knee_offset -0.1", {"params": knee_off(-0.1)}),
    ("knee_offset +0.1", {"params": knee_off(+0.1)}),
    ("steering 0", {"sim": replace(spec.sim, steering_gain=0.0)}),
    ("steering 1", {"sim": replace(spec.sim, steering_gain=1.0)}),
    ("steering 4", {"sim": replace(spec.sim, steering_gain=4.0)}),
    ("soft_start 0.5", {"sim": replace(spec.sim, soft_start=0.5)}),
    ("soft_start 1.0", {"sim": replace(spec.sim, soft_start=1.0)}),
    ("no slew limit", {"sim": replace(spec.sim, max_joint_speed=None)}),
    ("slew 3 rad/s", {"sim": replace(spec.sim, max_joint_speed=3.0)}),
    ("servo x1.25", {"scenario": Scenario(servo_scale=1.25)}),
    ("servo x1.5", {"scenario": Scenario(servo_scale=1.5)}),
    ("servo x2", {"scenario": Scenario(servo_scale=2.0)}),
    ("servo x3", {"scenario": Scenario(servo_scale=3.0)}),
    ("servo x0.8", {"scenario": Scenario(servo_scale=0.8)}),
    ("kp x2 only", {"sim": replace(spec.sim, servo_kp=2.0)}),
    ("kv x0.5 only", {"sim": replace(spec.sim, servo_kv=0.5)}),
    ("payload +0.25", {"scenario": Scenario(extra_payload=0.25)}),
    ("payload +0.5", {"scenario": Scenario(extra_payload=0.5)}),
    ("delay 30 ms", {"scenario": Scenario(extra_delay=0.03)}),
    ("foot friction x1.5", {"sim": replace(spec.sim, foot_friction_scale=1.5)}),
    ("foot friction x0.6", {"sim": replace(spec.sim, foot_friction_scale=0.6)}),
    ("control 100 Hz", {"sim": replace(spec.sim, control_hz=100.0)}),
]

sims: dict[tuple[str, int], HexapodSim] = {}


def get_sim(floor: str, sim_cfg):
    key = (floor, id(sim_cfg))
    if key not in sims:
        sims[key] = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_cfg)
    return sims[key]


rows = []
for name, mod in VARIANTS:
    params = mod.get("params", base_params)
    sim_cfg = mod.get("sim", spec.sim)
    scenario = mod.get("scenario", Scenario())
    row = {"variant": name}
    for floor in FLOORS:
        sim = get_sim(floor, sim_cfg)
        controller = make_controller(spec.controller, params, sim.control_dt)
        fwd15 = {}

        def on_step(s, fwd15=fwd15):
            if abs(s.data.time - 15.0) < s.control_dt / 2:
                fwd15["xy"] = s.data.xpos[s.core_body][:2].copy()

        try:
            r = sim.rollout(controller, RACE, on_step=on_step, scenario=scenario, measure_legs=True)
        except ValueError as e:
            row[floor] = {"error": str(e)}
            continue
        row[floor] = {
            "t3m": r.time_to_3m, "forward30": round(r.forward, 3), "fitness30": round(r.fitness, 3),
            "lateral": round(r.lateral, 3), "yaw_deg": round(float(np.degrees(r.yaw)), 1),
            "min_gap_cm": round((r.min_leg_gap or 0) * 100, 2), "legs_close": round(r.legs_too_close, 4),
            "min_clear_cm": round(r.min_clearance * 100, 2), "too_low": round(r.body_too_low, 4),
            "failed": r.failed,
        }
    rows.append(row)
    print(json.dumps(row), flush=True)
(OUT / f"levers_{run}.json").write_text(json.dumps(rows, indent=1))
