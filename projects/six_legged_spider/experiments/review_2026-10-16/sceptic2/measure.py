"""Sceptic check: executed hip angle, rest width / dynamic sweep, and a corrected
16-servo body (middle legs keep 2 thigh bricks). Read-only on runs/."""
import sys, json, math
from pathlib import Path
from dataclasses import replace
import numpy as np, mujoco
CRIT = "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic"
sys.path.insert(0, CRIT)
import double_hip as DH
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.morphology import LEG_NAMES
from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule

UPPER = {}

def _attach_leg3(leg, parent, face, config, index):
    side = -1 if leg.startswith("R") else 1
    hip = HingeModule(index=index()); hip.rotate(side * config.hip_rotation_deg)
    parent.sites[face].attach_body(body=hip.body, prefix=f"{leg}_hip_")
    tip = hip
    if leg in DH.DOUBLE["legs"]:
        hip2 = HingeModule(index=index()); hip2.rotate(0)
        tip.sites[ModuleFaces.FRONT].attach_body(body=hip2.body, prefix=f"{leg}_hip2_")
        tip = hip2
    for k in range(UPPER.get(leg, config.upper_leg_bricks)):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_up{k}_"); tip = b
    knee = HingeModule(index=index()); knee.rotate(side * config.knee_rotation_deg)
    tip.sites[ModuleFaces.FRONT].attach_body(body=knee.body, prefix=f"{leg}_knee_")
    tip = knee
    for k in range(config.lower_leg_bricks):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_low{k}_"); tip = b

DH._attach_leg2 = _attach_leg3
RUN = "/Users/user/Desktop/Research Robotics/runs/fast-l-robust"
spec, genome = load_champion(Path(RUN))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
cfg = replace(spec.sim, steering_gain=0.0)

def measure(label, legs, upper_map, upper_default, spine, g2, floors):
    DH.DOUBLE["legs"] = legs; UPPER.clear(); UPPER.update(upper_map)
    for floor in floors:
        morph = replace(spec.morphology, upper_leg_bricks=upper_default, spine_spacer_bricks=spine)
        sim = HexapodSim(morph, spec.terrain(floor), cfg)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        if legs:
            drv = DH.Hip2Driver(ctrl, sim, g2, 1.0); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
        m, d = sim.model, sim.data
        hip_q = [m.joint(f"robot1_{leg}_hip_servo").qposadr[0] for leg in LEG_NAMES]
        hip2_q = [m.joint(f"robot1_{leg}_hip2_servo").qposadr[0] for leg in legs]
        robot = np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith("robot1_")])
        mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        _, left = sim._heading(); origin = d.xpos[sim.core_body][:2].copy()
        lv = np.array([left[0], left[1], 0.0])
        st = {"max": 0.0, "rest": None, "q": [], "q2": [], "cmd": []}
        hips = sim._actuators[0::2]
        def on_step(sim):
            R = d.geom_xmat[robot].reshape(-1, 3, 3); hs = m.geom_size[robot]
            proj = np.sum(np.abs(np.einsum('nij,j->ni', np.transpose(R, (0, 2, 1)), lv)) * hs, axis=1)
            lat = np.abs((d.geom_xpos[robot, :2] - origin) @ left) + proj
            st["max"] = max(st["max"], float(lat.max()))
            if st["rest"] is None: st["rest"] = float(lat.max())
            if d.time >= STAND_UP_SECONDS:
                st["q"].append(d.qpos[hip_q].copy()); st["cmd"].append(d.ctrl[hips].copy())
                if hip2_q: st["q2"].append(d.qpos[hip2_q].copy())
        r = sim.rollout(ctrl, 15.0, on_step=on_step, measure_legs=True)
        r30 = sim.rollout(ctrl, 30.0, measure_legs=True)
        q = np.array(st["q"]); c = np.array(st["cmd"])
        aq = (q.max(0) - q.min(0)) / 2; ac = (c.max(0) - c.min(0)) / 2
        row = dict(label=label, floor=floor, mass=round(float(m.body_subtreemass[sim.core_body]), 3),
                   forward15=round(r.forward, 3), fitness15=round(r.fitness, 3),
                   leg_gap_cm=round((r.min_leg_gap or 0) * 100, 2), clear_cm=round(r.min_clearance * 100, 2),
                   legs_close=round(r.legs_too_close, 3), too_low=round(r.body_too_low, 3),
                   yaw_deg=round(math.degrees(r.yaw), 1), t3m=r30.time_to_3m,
                   race_leg_gap_cm=round((r30.min_leg_gap or 0) * 100, 2), race_clear_cm=round(r30.min_clearance * 100, 2),
                   width_rest_m=round(2 * st["rest"], 3), sweep_m=round(2 * st["max"], 3),
                   hip_amp_cmd=[round(float(x), 2) for x in ac], hip_amp_exec=[round(float(x), 3) for x in aq],
                   exec_ratio=[round(float(a / b), 3) for a, b in zip(aq, ac)])
        if hip2_q:
            q2 = np.array(st["q2"]); row["hip2_amp_exec"] = [round(float(x), 3) for x in (q2.max(0) - q2.min(0)) / 2]
        print(json.dumps(row)); sys.stdout.flush()

F = ["flat", "linoleum", "carpet", "rugged_carpet"]
OUTER = ("L1", "R1", "L3", "R3")
measure("A baseline fast-l-robust (2 thigh, 2 spine)", (), {}, 2, 2, 0, F)
measure("B critic 16-servo: outer hip2 g2=1, ALL legs 1 thigh, 3 spine", OUTER, {}, 1, 3, 1.0, F)
measure("C corrected 16-servo: outer hip2 g2=1 + 1 thigh, middle 2 thigh, 3 spine", OUTER, {"L2": 2, "R2": 2}, 1, 3, 1.0, F)
measure("D corrected 16-servo g2=0.5", OUTER, {"L2": 2, "R2": 2}, 1, 3, 0.5, F)
measure("E corrected 16-servo g2=0.75", OUTER, {"L2": 2, "R2": 2}, 1, 3, 0.75, ["flat", "linoleum"])
