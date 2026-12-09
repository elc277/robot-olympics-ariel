"""Sceptic check: hinge mass, knee lever, knee/hip torque percentiles, payload sensitivity.

Read-only w.r.t. the project. Usage: torque_check.py <run> [floors...]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.morphology import LEG_NAMES, joint_names  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim, Scenario  # noqa: E402

run = sys.argv[1]
floors = sys.argv[2:] or ["flat"]
spec, genome = load_champion(PROJECT / "runs" / run)
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
STALL = 1.32
G = 9.81

out = {"run": run, "controller": spec.controller, "sim": spec.sim.to_dict()}


def mass_breakdown(sim: HexapodSim) -> dict:
    m = sim.model
    names = [m.body(i).name for i in range(m.nbody)]
    masses = m.body_mass
    robot = [i for i, n in enumerate(names) if n.startswith(ROBOT_PREFIX)]
    groups: dict[str, float] = {}
    for i in robot:
        n = names[i][len(ROBOT_PREFIX):]
        key = "core" if n == "core" else ("hinge_body" if n.endswith("hinge") or "hinge" in n and not ("stator" in n or "rotor" in n) else ("stator" if "stator" in n else ("rotor" if "rotor" in n else "brick")))
        groups[key] = groups.get(key, 0.0) + float(masses[i])
    sample = [(names[i], round(float(masses[i]), 4)) for i in robot if "L1_" in names[i]][:12]
    return {
        "total_robot_kg": round(float(sum(masses[i] for i in robot)), 4),
        "subtreemass_core": round(float(m.body_subtreemass[sim.core_body]), 4),
        "groups": {k: round(v, 4) for k, v in groups.items()},
        "n_bodies": {k: sum(1 for i in robot if (("hinge" in names[i] and "stator" not in names[i] and "rotor" not in names[i]) if k == "hinge_body" else k in names[i])) for k in ("hinge_body", "stator", "rotor")},
        "sample_L1": sample,
    }


def knee_lever(sim: HexapodSim) -> dict:
    """Horizontal moment arm of a vertical foot force about each knee axis, at rest and standing."""
    m, d = sim.model, sim.data
    res = {}
    for leg_i, leg in enumerate(LEG_NAMES):
        jid = m.joint(f"{ROBOT_PREFIX}{leg}_knee_servo").id
        anchor = d.xanchor[jid]
        axis = d.xaxis[jid] / np.linalg.norm(d.xaxis[jid])
        foot = d.geom_xpos[sim._feet[leg_i]]
        # lowest point of foot box approx: geom centre; use contact point if any
        r = foot - anchor
        lever = abs(axis @ np.cross(r, np.array([0, 0, 1.0])))
        hid = m.joint(f"{ROBOT_PREFIX}{leg}_hip_servo").id
        hr = foot - d.xanchor[hid]
        res[leg] = {"knee_lever_m": round(float(lever), 4), "hip_to_foot_horiz_m": round(float(np.hypot(hr[0], hr[1])), 4),
                    "knee_axis_z": round(float(axis[2]), 3), "foot_z": round(float(foot[2]), 4)}
    return res


def trace(sim: HexapodSim, controller, duration=15.0, scenario=Scenario()):
    rows = []
    knee_idx = np.array([i for i, j in enumerate(joint_names()) if j.endswith("knee")])
    hip_idx = np.array([i for i, j in enumerate(joint_names()) if j.endswith("hip")])
    levers = []

    def on_step(s: HexapodSim):
        f = s.data.actuator_force[s._actuators].copy()
        contacts = s.foot_contacts()
        q = s.data.qpos[[s.model.jnt_qposadr[s.model.actuator_trnid[a, 0]] for a in s._actuators]].copy()
        rows.append((s.data.time, f, contacts, q))
        if abs(s.data.time - 10.0) < 0.5:
            levers.append(knee_lever(s))

    r = sim.rollout(controller, duration, on_step=on_step, scenario=scenario, measure_legs=True)
    t = np.array([x[0] for x in rows])
    F = np.array([x[1] for x in rows])
    C = np.array([x[2] for x in rows])
    Q = np.array([x[3] for x in rows])
    win = (t >= 5.0) & (t <= 15.0)
    knee = np.abs(F[win][:, knee_idx])
    hip = np.abs(F[win][:, hip_idx])
    cont = C[win]
    knee_in = knee[cont]
    stand = (t >= 0.0) & (t <= 1.0)
    pct = lambda a, p: round(float(np.percentile(a, p)), 3) if a.size else None
    stats = {
        "fitness15": round(r.fitness, 3), "forward15": round(r.forward, 3), "t3m": r.time_to_3m,
        "knee_all": {p: pct(knee, p) for p in (50, 90, 99)},
        "knee_in_contact": {p: pct(knee_in, p) for p in (50, 90, 99)},
        "knee_frac_over_stall": round(float(np.mean(knee > STALL)), 4),
        "knee_in_contact_frac_over_stall": round(float(np.mean(knee_in > STALL)), 4) if knee_in.size else None,
        "knee_frac_over_0.9stall": round(float(np.mean(knee > 0.9 * STALL)), 4),
        "hip_all": {p: pct(hip, p) for p in (50, 90, 99)},
        "hip_frac_over_stall": round(float(np.mean(hip > STALL)), 4),
        "knee_standing_0to1s_p50": pct(np.abs(F[stand][:, knee_idx]), 50),
        "knee_standing_0to1s_max": round(float(np.abs(F[stand][:, knee_idx]).max()), 3),
        "stance_fraction": round(float(cont.mean()), 3),
        "knee_angle_p50_in_contact_rad": round(float(np.median(np.abs(Q[win][:, knee_idx][cont]))), 3),
        "knee_lever_at_10s": levers[len(levers) // 2] if levers else None,
        "min_clear_cm": round(r.min_clearance * 100, 2), "min_gap_cm": round((r.min_leg_gap or 0) * 100, 2),
    }
    return stats


for floor in floors:
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    if "mass" not in out:
        out["mass"] = mass_breakdown(sim)
        mujoco.mj_resetData(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        out["knee_lever_rest"] = knee_lever(sim)
        total = out["mass"]["total_robot_kg"]
        lev = np.mean([v["knee_lever_m"] for v in out["knee_lever_rest"].values()])
        out["static_knee_torque_3legs_rest_lever"] = round(total * G / 3 * lev, 3)
        out["static_knee_torque_6legs_rest_lever"] = round(total * G / 6 * lev, 3)
    controller = make_controller(spec.controller, params, sim.control_dt)
    out[floor] = trace(sim, controller)
    print(floor, json.dumps(out[floor]), flush=True)

# payload sensitivity (race, 30 s) on the first floor, CPG or network alike
floor = floors[0]
sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
pay = {}
for extra in (0.0, 0.25, 0.5):
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, 30.0, scenario=Scenario(extra_payload=extra), measure_legs=True)
    pay[str(extra)] = {"t3m": r.time_to_3m, "forward30": round(r.forward, 3), "failed": r.failed}
out["payload_" + floor] = pay
print("payload", floor, json.dumps(pay), flush=True)
(OUT / f"torque_{run}.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k in ("mass", "knee_lever_rest", "static_knee_torque_3legs_rest_lever", "static_knee_torque_6legs_rest_lever")}, indent=1))
