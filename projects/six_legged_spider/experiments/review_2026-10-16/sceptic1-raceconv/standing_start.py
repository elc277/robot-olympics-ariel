"""Belly/crouch start (ARIEL spawn, qpos = 0) vs standing start for the race check.

Modes:
  spawn    - what every run and replay does today (mj_resetData -> qpos0 = 0)
  stand    - hinge angles set to the gait's standing command (offsets), body raised
             so the lowest robot point is 1 mm above the floor
  settled  - 'stand', then 2 s holding the standing command under gravity; the
             sagged pose becomes the initial state (a robot that stood still at
             the line)
Read-only: only writes into this scratch directory.
"""
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
OUT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

DURATION = 30.0
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def robot_geoms(model):
    return np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("robot1_")])


def lowest_and_front(model, data, robot, fwd):
    boxes = robot[model.geom_type[robot] == mujoco.mjtGeom.mjGEOM_BOX]
    others = robot[model.geom_type[robot] != mujoco.mjtGeom.mjGEOM_BOX]
    R = data.geom_xmat[boxes].reshape(-1, 3, 3)
    half = model.geom_size[boxes]
    corners = np.einsum("gij,gcj->gci", R, SIGNS[None, :, :] * half[:, None, :])
    pts = data.geom_xpos[boxes][:, None, :] + corners
    zmin = pts[:, :, 2].min()
    front = (pts[:, :, :2] @ fwd).max()
    if len(others):
        r = model.geom_rbound[others]
        zmin = min(zmin, (data.geom_xpos[others][:, 2] - r).min())
        front = max(front, (data.geom_xpos[others][:, :2] @ fwd + r).max())
    return float(zmin), float(front)


def standing_command(spec, params, sim):
    """Joint-space standing pose (radians, servo convention) of this gait."""
    if params is not None and hasattr(params, "offset"):
        centre = np.asarray(params.offset, float).reshape(-1)
    else:  # sensor-driven network: its first command from rest
        probe = make_controller(spec.controller, params, sim.control_dt)
        mujoco.mj_resetData(sim.model, sim.data)
        mujoco.mj_forward(sim.model, sim.data)
        if hasattr(probe, "observe"):
            probe.observe(sim)
        centre = np.asarray(probe(0.0), float).reshape(-1)
    return centre


def run(run_name, terrain_name, mode):
    spec, genome = load_champion(ROOT / "runs" / run_name)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    model, data = sim.model, sim.data
    robot = robot_geoms(model)
    free = int(np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0])
    zadr = model.jnt_qposadr[free] + 2
    joints = model.actuator_trnid[sim._actuators, 0]
    qadr = model.jnt_qposadr[joints]
    centre = standing_command(spec, params, sim)
    cmd = np.clip(centre, -math.pi / 2, math.pi / 2)
    if mode in ("stand", "settled"):
        model.qpos0[qadr] = sim.servo_signs * cmd
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        fwd, _ = sim._heading()
        zmin, _ = lowest_and_front(model, data, robot, fwd)
        floor_z = 0.0  # flat floors only in this script
        model.qpos0[zadr] += (floor_z + 0.001) - zmin
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        if mode == "settled":
            data.ctrl[sim._actuators] = sim.servo_signs * cmd
            mujoco.mj_step(model, data, nstep=int(2.0 / model.opt.timestep))
            model.qpos0[:] = data.qpos
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
    elif mode == "walkpose":
        # mean joint pose and core height of the steady walk (5-15 s) from the spawn start
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        acc = []
        def rec(s):
            if 5.0 <= s.data.time <= 15.0:
                acc.append(s.data.qpos.copy())
        probe = make_controller(spec.controller, params, sim.control_dt)
        sim.rollout(probe, 15.0, on_step=rec)
        mean = np.mean(acc, axis=0)
        model.qpos0[qadr] = mean[qadr]
        model.qpos0[model.jnt_qposadr[free]:model.jnt_qposadr[free]+3] = [0.0, 0.0, mean[zadr]]
        q = mean[model.jnt_qposadr[free]+3:model.jnt_qposadr[free]+7]
        model.qpos0[model.jnt_qposadr[free]+3:model.jnt_qposadr[free]+7] = q / np.linalg.norm(q)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        fwd, _ = sim._heading()
        zmin, _ = lowest_and_front(model, data, robot, fwd)
        if zmin < 0.0005:
            model.qpos0[zadr] += 0.001 - zmin
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
    else:
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
    fwd, _ = sim._heading()
    zmin0, front0 = lowest_and_front(model, data, robot, fwd)
    core = sim.core_body
    start = data.xpos[core][:2].copy()
    clear0 = sim.body_clearance()
    gap0 = sim.leg_gap()
    rows = []

    def on_step(s):
        d = s.data
        pos = (d.xpos[core][:2] - start) @ fwd
        _, front = lowest_and_front(model, d, robot, fwd)
        rows.append((d.time, pos, s.leg_gap(), s.body_clearance(), front, d.xpos[core][2]))

    controller = make_controller(spec.controller, params, sim.control_dt)
    res = sim.rollout(controller, DURATION, on_step=on_step, measure_legs=True)
    a = np.array(rows)
    t, pos, gap, clear, front, hz = a.T
    def speed(a_, b_):
        ia, ib = int(np.argmin(np.abs(t - a_))), int(np.argmin(np.abs(t - b_)))
        return float((pos[ib] - pos[ia]) / (t[ib] - t[ia]))
    t3 = res.time_to_3m
    before = t <= (t3 if t3 is not None else DURATION)
    i1 = int(np.argmin(np.abs(t - 1.0)))
    idx = np.flatnonzero(front >= front0 + 3.0)
    return dict(run=run_name, floor=terrain_name, mode=mode, failed=res.failed, t3=t3,
                t3_front=float(t[idx[0]]) if len(idx) else None,
                fwd_1s=float(pos[i1]), fwd_30=float(pos[-1]),
                gap0_cm=gap0 * 100, clear0_cm=clear0 * 100, zmin0_cm=zmin0 * 100,
                min_gap_to_3m_cm=float(gap[before].min() * 100),
                min_gap_first1s_cm=float(gap[t <= 1.0].min() * 100),
                min_clear_to_3m_cm=float(clear[before].min() * 100),
                min_clear_first1s_cm=float(clear[t <= 1.0].min() * 100),
                first_gap_rule_s=(float(t[np.flatnonzero(gap < 0.01)[0]]) if (gap < 0.01).any() else None),
                v_1_5=speed(1, 5), v_5_15=speed(5, 15), v_15_30=speed(15, 30),
                h_5_30_cm=float(hz[t >= 5].mean() * 100), yaw_end_deg=None)


def main():
    runs = sys.argv[1:] or ["fast-l-robust", "race24-cpg", "race24-legs-forever"]
    out = []
    for r in runs:
        for floor in ("flat", "linoleum", "carpet"):
            for mode in ("spawn", "stand", "settled", "walkpose"):
                d = run(r, floor, mode)
                out.append(d)
                f=lambda v, fm='.2f': '-' if v is None else format(v, fm)
                print(f"{d['run']:22s} {d['floor']:9s} {d['mode']:8s} 3m core {f(d['t3']):>6} front {f(d['t3_front']):>6} "
                      f"fwd@1s {d['fwd_1s']:+.3f} fwd30 {d['fwd_30']:.2f} v1-5 {d['v_1_5']:.3f} v5-15 {d['v_5_15']:.3f} v15-30 {d['v_15_30']:.3f} h {d['h_5_30_cm']:.1f} | "
                      f"clr0 {d['clear0_cm']:4.1f} zmin0 {d['zmin0_cm']:4.1f} | gap <1s {d['min_gap_first1s_cm']:4.1f} <3m {d['min_gap_to_3m_cm']:4.1f} 1st<1cm {f(d['first_gap_rule_s'])} | "
                      f"clr <1s {d['min_clear_first1s_cm']:4.1f} <3m {d['min_clear_to_3m_cm']:4.1f}"
                      + ("  FAILED" if d["failed"] else ""), flush=True)
    (OUT / "standing_start.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
