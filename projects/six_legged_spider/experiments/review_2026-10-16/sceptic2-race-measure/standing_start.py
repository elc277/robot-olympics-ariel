"""What-if: race from a standing start (initial hinge angles = the controller's
first command, robot lowered until its lowest point touches the floor) against
the normal belly start.  Read-only: changes only model.qpos0 of a scratch sim."""
import math, os, sys, time
from pathlib import Path
import mujoco, numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim

RUNS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["fast-l-robust", "race24-legs-forever", "race24-cpg"]
FLOORS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["flat", "linoleum"]
SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


def lowest_point(model, data, robot):
    boxes = robot[model.geom_type[robot] == mujoco.mjtGeom.mjGEOM_BOX]
    R = data.geom_xmat[boxes].reshape(-1, 3, 3)
    half = model.geom_size[boxes]
    corners = np.einsum("gij,gcj->gci", R, SIGNS[None, :, :] * half[:, None, :])
    cz = (data.geom_xpos[boxes][:, None, 2] + corners[:, :, 2]).min()
    others = robot[model.geom_type[robot] != mujoco.mjtGeom.mjGEOM_BOX]
    oz = (data.geom_xpos[others][:, 2] - model.geom_rbound[others]).min() if len(others) else np.inf
    return float(min(cz, oz))


def race(run, floor, standing):
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    model, data = sim.model, sim.data
    controller = make_controller(spec.controller, params, sim.control_dt)
    robot = np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith("robot1_")])
    if standing:
        mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data); controller.reset()
        observe = getattr(controller, "observe", None)
        if observe is not None:
            observe(sim)
        c0 = np.clip(np.asarray(controller(0.0), float), -math.pi / 2, math.pi / 2)
        joints = model.actuator_trnid[sim._actuators, 0]
        model.qpos0[model.jnt_qposadr[joints]] = sim.servo_signs * c0
        model.qpos0[2] = 1.0
        mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
        model.qpos0[2] = 1.0 - lowest_point(model, data, robot) + 0.002
        controller.reset()
    rows = []
    def on_step(s):
        rows.append((s.data.time, s.data.xpos[s.core_body][2], s.leg_gap(), s.body_clearance()))
    mujoco.mj_resetData(model, data); mujoco.mj_forward(model, data)
    z0 = float(data.xpos[sim.core_body][2]); low0 = lowest_point(model, data, robot)
    gap0 = sim.leg_gap()
    fwd0, _ = sim._heading(); p0 = data.xpos[sim.core_body][:2].copy()
    t0 = time.perf_counter()
    res = sim.rollout(controller, 30.0, on_step=on_step, measure_legs=True)
    arr = np.array(rows)
    # forward at 1 s needs the trace; recompute cheaply from a second short pass? use rollout fwd via measure: run again 1 s
    sim2 = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    if standing:
        sim2.model.qpos0[:] = model.qpos0
    c2 = make_controller(spec.controller, params, sim2.control_dt)
    r1 = sim2.rollout(c2, 15.0, measure_legs=True)  # 15 s (min allowed); forward over 15 s
    tr = []
    sim3 = HexapodSim(spec.morphology, terrain_for(spec, floor), spec.sim)
    if standing:
        sim3.model.qpos0[:] = model.qpos0
    c3 = make_controller(spec.controller, params, sim3.control_dt)
    f3, _ = sim3._heading()
    mujoco.mj_resetData(sim3.model, sim3.data); mujoco.mj_forward(sim3.model, sim3.data)
    s0 = sim3.data.xpos[sim3.core_body][:2].copy()
    sim3.rollout(c3, 15.0, on_step=lambda s: tr.append((s.data.time, (s.data.xpos[s.core_body][:2] - s0) @ f3)))
    tr = np.array(tr)
    fwd1 = tr[np.argmin(np.abs(tr[:, 0] - 1.0)), 1]
    fwd2 = tr[np.argmin(np.abs(tr[:, 0] - 2.0)), 1]
    print(f"{run:28s} {floor:9s} {'standing' if standing else 'belly   '} "
          f"3m {('DNF' if res.time_to_3m is None else f'{res.time_to_3m:5.2f}')} s  "
          f"fit15 {r1.fitness:5.3f} fwd15 {r1.forward:5.3f}  fwd@1s {fwd1:+.3f} fwd@2s {fwd2:+.3f}  "
          f"core z0 {z0:.3f} low0 {low0:+.4f} gap0 {gap0*100:5.2f}cm  "
          f"minLeg {res.min_leg_gap*100:5.2f}cm minClr {res.min_clearance*100:5.2f}cm "
          f"legsClose {res.legs_too_close:.3f} low {res.body_too_low:.3f} upright {res.upright} "
          f"meanZ {res.mean_height:.3f} lat {res.lateral:+.2f} yaw {math.degrees(res.yaw):+.0f}  ({time.perf_counter()-t0:.0f}s)", flush=True)


for run in RUNS:
    for floor in FLOORS:
        for standing in (False, True):
            race(run, floor, standing)
