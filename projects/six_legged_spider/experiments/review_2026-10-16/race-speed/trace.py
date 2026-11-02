"""Race traces of the champions: where does the time go over 3 m?

Read-only: loads runs/<name>/best.json, rolls out 30 s on each floor, records
per control tick and writes a JSON summary + npz to this directory.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(PROJECT))
OUT = Path(__file__).resolve().parent

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.morphology import LEG_NAMES, joint_names  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import ROBOT_PREFIX, HexapodSim  # noqa: E402

RACE = 30.0
CHAMPIONS = sys.argv[1:] or [
    "fast-l-robust", "fast-k45t1s1", "race24-cpg",
    "race24-legs-forever", "race24-contact-seeded-forever",
]
FLOORS = ["flat", "linoleum", "carpet", "rugged_carpet"]


def fundamental_hz(x: np.ndarray, dt: float) -> float:
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), dt)
    spec[freqs < 0.1] = 0
    return float(freqs[int(np.argmax(spec))])


def p2p(x: np.ndarray) -> float:
    return float(np.percentile(x, 99) - np.percentile(x, 1))


def trace(run: str, floor: str) -> dict:
    spec, genome = load_champion(PROJECT / "runs" / run)
    terrain = terrain_for(spec, floor)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    model, data = sim.model, sim.data
    qadr = np.array([model.joint(f"{ROBOT_PREFIX}{j}_servo").qposadr[0] for j in joint_names()])
    dadr = np.array([model.joint(f"{ROBOT_PREFIX}{j}_servo").dofadr[0] for j in joint_names()])
    hip_jnt = [model.joint(f"{ROBOT_PREFIX}{leg}_hip_servo").id for leg in LEG_NAMES]
    knee_jnt = [model.joint(f"{ROBOT_PREFIX}{leg}_knee_servo").id for leg in LEG_NAMES]
    robot_geoms = np.array([g for g in range(model.ngeom)
                            if model.geom(g).name.startswith(ROBOT_PREFIX)])
    rec: dict[str, list] = {k: [] for k in (
        "t", "xy", "z", "ctrl", "qpos", "qvel", "contact", "clear", "gap", "heading",
        "lever", "knee_lever", "lat_ext", "torque")}

    def on_step(s: HexapodSim) -> None:
        d = s.data
        rec["t"].append(d.time)
        rec["xy"].append(d.xpos[s.core_body][:2].copy())
        rec["z"].append(float(d.xpos[s.core_body][2]))
        rec["ctrl"].append(d.ctrl[s._actuators].copy())
        rec["qpos"].append(d.qpos[qadr].copy())
        rec["qvel"].append(d.qvel[dadr].copy())
        rec["contact"].append(s.foot_contacts().copy())
        rec["clear"].append(s.body_clearance())
        rec["gap"].append(s.leg_gap())
        fwd, left = s._heading()
        rec["heading"].append(math.atan2(fwd[1], fwd[0]))
        feet = d.geom_xpos[s._feet]
        hips = np.array([d.xanchor[j] for j in hip_jnt])
        knees = np.array([d.xanchor[j] for j in knee_jnt])
        rec["lever"].append(np.linalg.norm((feet - hips)[:, :2], axis=1))
        rec["knee_lever"].append(np.linalg.norm((feet - knees)[:, :2], axis=1))
        proj = d.geom_xpos[robot_geoms][:, :2] @ left
        rb = model.geom_rbound[robot_geoms]
        rec["lat_ext"].append((float((proj - rb).min()), float((proj + rb).max())))
        rec["torque"].append(d.actuator_force[s._actuators].copy())

    result = sim.rollout(controller, RACE, on_step=on_step, measure_legs=True)
    t = np.array(rec["t"]); xy = np.array(rec["xy"]); z = np.array(rec["z"])
    ctrl = np.array(rec["ctrl"]); qpos = np.array(rec["qpos"]); qvel = np.array(rec["qvel"])
    contact = np.array(rec["contact"]); clear = np.array(rec["clear"]); gap = np.array(rec["gap"])
    heading = np.unwrap(np.array(rec["heading"])); lever = np.array(rec["lever"])
    knee_lever = np.array(rec["knee_lever"]); lat_ext = np.array(rec["lat_ext"])
    torque = np.array(rec["torque"])
    dt = sim.control_dt
    # Course frame = heading at t = 0 (the rollout's convention); first sample
    # is after one control step, close enough to the t = 0 heading.
    h0 = heading[0]
    fwd0 = np.array([math.cos(h0), math.sin(h0)]); left0 = np.array([-fwd0[1], fwd0[0]])
    start = xy[0]  # xy at the first tick ~ start; rollout uses t = 0 exactly
    forward = (xy - start) @ fwd0
    lateral = (xy - start) @ left0
    yaw = heading - h0

    def time_to(dist: float) -> float | None:
        idx = np.nonzero(forward >= dist)[0]
        return float(t[idx[0]]) if len(idx) else None

    # Speed windows
    def mean_speed(a: float, b: float) -> float:
        ia, ib = int(a / dt), min(int(b / dt), len(t) - 1)
        return float((forward[ib] - forward[ia]) / (t[ib] - t[ia]))

    steady = mean_speed(5, 15)
    late = mean_speed(15, 30)
    per_second = [mean_speed(k, k + 1) for k in range(0, 30)]
    stand_z = float(np.mean(z[int(5 / dt):int(15 / dt)]))
    stood = np.nonzero(z >= 0.9 * stand_z)[0]
    t_stand = float(t[stood[0]]) if len(stood) else None
    t3 = time_to(3.0)
    win = slice(int(5 / dt), int(15 / dt))
    j = joint_names()
    hips = [i for i in range(12) if i % 2 == 0]
    knees = [i for i in range(12) if i % 2 == 1]
    cmd_p2p = np.array([p2p(ctrl[win, i]) for i in range(12)])
    act_p2p = np.array([p2p(qpos[win, i]) for i in range(12)])
    max_delta = spec.sim.max_joint_speed * dt
    dctrl = np.abs(np.diff(ctrl, axis=0))
    slew_frac = float(np.mean(dctrl[win] >= 0.98 * max_delta))
    clip_frac = float(np.mean(np.abs(ctrl[win]) >= math.pi / 2 - 1e-6))
    # lag between command and joint at the fundamental (hip L1)
    f0 = fundamental_hz(qpos[win, 0], dt)

    def lag_s(i: int) -> float:
        a = ctrl[win, i] - ctrl[win, i].mean(); b = qpos[win, i] - qpos[win, i].mean()
        corr = np.correlate(b, a, mode="full")
        k = int(np.argmax(corr)) - (len(a) - 1)
        return k * dt

    contact_frac = contact[win].mean(axis=0)
    n_feet = contact[win].sum(axis=1)
    summary = {
        "run": run, "floor": floor, "controller": spec.controller,
        "fitness_30s": result.fitness, "forward_30s": result.forward,
        "forward_15s": float(forward[int(15 / dt) - 1]),
        "t_1m": time_to(1.0), "t_2m": time_to(2.0), "t_3m": t3, "t_3m_rollout": result.time_to_3m,
        "t_stand_up": t_stand,
        "steady_speed_5_15": steady, "speed_15_30": late,
        "speed_per_second": per_second,
        "accel_deficit_s": None if t3 is None else t3 - 3.0 / steady,
        "lateral_at_15": float(lateral[int(15 / dt) - 1]), "lateral_at_30": float(lateral[-1]),
        "lateral_max_abs": float(np.abs(lateral).max()),
        "yaw_deg_at_15": math.degrees(float(yaw[int(15 / dt) - 1])),
        "yaw_deg_at_30": math.degrees(float(yaw[-1])),
        "yaw_deg_max_abs": math.degrees(float(np.abs(yaw).max())),
        "mean_height_5_15": stand_z,
        "min_clearance_cm": float(clear[int(1 / dt):].min() * 100),
        "min_clearance_0_15_cm": float(clear[int(1 / dt):int(15 / dt)].min() * 100),
        "min_leg_gap_cm": float(gap.min() * 100),
        "min_leg_gap_0_15_cm": float(gap[:int(15 / dt)].min() * 100),
        "min_leg_gap_15_30_cm": float(gap[int(15 / dt):].min() * 100),
        "frac_gap_below_1cm_15_30": float(np.mean(gap[int(15 / dt):] < 0.01)),
        "frac_clear_below_2cm_15_30": float(np.mean(clear[int(15 / dt):] < 0.02)),
        "fundamental_hz_L1_hip": f0,
        "cmd_p2p_hip_rad": cmd_p2p[hips].round(3).tolist(),
        "act_p2p_hip_rad": act_p2p[hips].round(3).tolist(),
        "cmd_p2p_knee_rad": cmd_p2p[knees].round(3).tolist(),
        "act_p2p_knee_rad": act_p2p[knees].round(3).tolist(),
        "exec_ratio_hip": float(np.mean(act_p2p[hips] / cmd_p2p[hips])),
        "exec_ratio_knee": float(np.mean(act_p2p[knees] / cmd_p2p[knees])),
        "lag_s_L1_hip": lag_s(0), "lag_s_L1_knee": lag_s(1),
        "slew_limited_frac": slew_frac, "clip_frac": clip_frac,
        "max_abs_qvel_rad_s": float(np.abs(qvel[win]).max()),
        "p99_abs_qvel_rad_s": float(np.percentile(np.abs(qvel[win]), 99)),
        "p99_abs_qvel_hip": float(np.percentile(np.abs(qvel[win][:, hips]), 99)),
        "max_joint_speed": spec.sim.max_joint_speed,
        "foot_contact_frac": contact_frac.round(3).tolist(),
        "mean_feet_down": float(n_feet.mean()),
        "frac_lt3_feet": float(np.mean(n_feet < 3)),
        "frac_6_feet": float(np.mean(n_feet == 6)),
        "lever_hip_to_foot_m": lever[win].mean(axis=0).round(3).tolist(),
        "lever_knee_to_foot_m": knee_lever[win].mean(axis=0).round(3).tolist(),
        "sweep_width_m": float(lat_ext[:, 1].max() - lat_ext[:, 0].min()),
        "sweep_width_0_15_m": float(lat_ext[:int(15 / dt), 1].max() - lat_ext[:int(15 / dt), 0].min()),
        "torque_p99_hip_Nm": float(np.percentile(np.abs(torque[win][:, hips]), 99)),
        "torque_p99_knee_Nm": float(np.percentile(np.abs(torque[win][:, knees]), 99)),
        "torque_max_Nm": float(np.abs(torque[win]).max()),
        "frac_torque_over_1.32": float(np.mean(np.abs(torque[win]) > 1.32)),
        "mech_power_mean_W": float(np.mean(np.sum(np.abs(torque[win] * qvel[win]), axis=1))),
        "mass_kg": float(model.body_subtreemass[sim.core_body]),
    }
    np.savez_compressed(OUT / f"trace_{run}_{floor}.npz", t=t, xy=xy, z=z, ctrl=ctrl,
                        qpos=qpos, qvel=qvel, contact=contact, clear=clear, gap=gap,
                        heading=heading, lever=lever, torque=torque)
    return summary


def main() -> None:
    results = []
    for run in CHAMPIONS:
        for floor in FLOORS:
            s = trace(run, floor)
            results.append(s)
            print(json.dumps({k: v for k, v in s.items() if k != "speed_per_second"}), flush=True)
    (OUT / f"traces_{'_'.join(CHAMPIONS)[:60]}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
