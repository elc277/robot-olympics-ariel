"""Zero-shot test: a second hip hinge in series (4-12 spare servos) with the
champion gait, hip2 commanded = gain x hip command. Read-only on runs/."""
from pathlib import Path
import json, sys, math
from dataclasses import replace
import numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import hexapod.simulation as S
from hexapod.simulation import HexapodSim, JOINT_LIMIT
from hexapod.morphology import HexapodConfig, LEG_NAMES, _Indexer, _attach_spine, build_hexapod as _orig_build
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from ariel.body_phenotypes.robogen_lite.config import ModuleFaces
from ariel.body_phenotypes.robogen_lite.modules.brick import BrickModule
from ariel.body_phenotypes.robogen_lite.modules.core import CoreModule
from ariel.body_phenotypes.robogen_lite.modules.hinge import HingeModule

DOUBLE = {"legs": ()}  # which legs get a second hip hinge

def _attach_leg2(leg, parent, face, config, index):
    side = -1 if leg.startswith("R") else 1
    hip = HingeModule(index=index()); hip.rotate(side * config.hip_rotation_deg)
    parent.sites[face].attach_body(body=hip.body, prefix=f"{leg}_hip_")
    tip = hip
    if leg in DOUBLE["legs"]:
        hip2 = HingeModule(index=index()); hip2.rotate(0)
        tip.sites[ModuleFaces.FRONT].attach_body(body=hip2.body, prefix=f"{leg}_hip2_")
        tip = hip2
    for k in range(config.upper_leg_bricks):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_up{k}_"); tip = b
    knee = HingeModule(index=index()); knee.rotate(side * config.knee_rotation_deg)
    tip.sites[ModuleFaces.FRONT].attach_body(body=knee.body, prefix=f"{leg}_knee_")
    tip = knee
    for k in range(config.lower_leg_bricks):
        b = BrickModule(index=index()); tip.sites[ModuleFaces.FRONT].attach_body(body=b.body, prefix=f"{leg}_low{k}_"); tip = b

def build_double(config=None):
    config = config or HexapodConfig(); index = _Indexer()
    core = CoreModule(index=0)
    front = _attach_spine(core, ModuleFaces.FRONT, "front", config, index)
    back = _attach_spine(core, ModuleFaces.BACK, "back", config, index)
    mounts = {"L1": (front, ModuleFaces.LEFT), "L2": (core, ModuleFaces.LEFT), "L3": (back, ModuleFaces.RIGHT),
              "R1": (front, ModuleFaces.RIGHT), "R2": (core, ModuleFaces.RIGHT), "R3": (back, ModuleFaces.LEFT)}
    for leg in LEG_NAMES:
        p, f = mounts[leg]; _attach_leg2(leg, p, f, config, index)
    return core

S.build_hexapod = build_double  # HexapodSim looks the builder up in its module

class Hip2Driver:
    """Wraps the gait controller; writes hip2 ctrl each control step."""
    def __init__(self, inner, sim, gain, hip_gain=1.0):
        self.inner, self.sim, self.gain, self.hip_gain = inner, sim, gain, hip_gain
        self.params = getattr(inner, "params", None)
        m = sim.model
        self.acts = np.array([m.actuator(f"robot1_{leg}_hip2_servo").id for leg in DOUBLE["legs"]])
        self.hip_index = np.array([2 * LEG_NAMES.index(leg) for leg in DOUBLE["legs"]])
        self.dofs = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in self.acts])
        # sign calibration like HexapodSim._calibrate_servo_signs
        d = sim.data; mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
        fwd, _ = sim._heading(); rest = d.geom_xpos[sim._feet].copy(); signs = []
        for leg, a in zip(DOUBLE["legs"], self.acts):
            q = m.joint(f"robot1_{leg}_hip2_servo").qposadr[0]
            mujoco.mj_resetData(m, d); d.qpos[q] = 0.1; mujoco.mj_forward(m, d)
            moved = d.geom_xpos[sim._feet[LEG_NAMES.index(leg)]] - rest[LEG_NAMES.index(leg)]
            signs.append(1.0 if moved[:2] @ fwd > 0 else -1.0)
        mujoco.mj_resetData(m, d)
        self.signs = np.array(signs)
        self.max_delta = sim.config.max_joint_speed * sim.control_dt
        self.target = np.zeros(len(self.acts))
    def reset(self):
        self.inner.reset(); self.target[:] = 0
    def __call__(self, t):
        cmd = np.asarray(self.inner(t), dtype=float).copy()
        hips = cmd[self.hip_index]
        if self.params is not None:
            centre = self.params.offset.reshape(-1)[self.hip_index]
            cmd[self.hip_index] = centre + self.hip_gain * (hips - centre)
            want = centre + self.gain * (hips - centre)
        else:
            cmd[self.hip_index] = self.hip_gain * hips
            want = self.gain * hips
        want = np.clip(want, -JOINT_LIMIT, JOINT_LIMIT)
        self.target = np.clip(want, self.target - self.max_delta, self.target + self.max_delta)
        self.sim.data.ctrl[self.acts] = self.signs * self.target
        return cmd

def apply_servo_model_to_hip2(sim, driver):
    """Give hip2 actuators the sim's servo model (gains, torque limit, gearbox)
    and extend the torque-speed line to them."""
    m, c = sim.model, sim.config
    for a in driver.acts:
        m.actuator_gainprm[a, 0] = c.servo_kp; m.actuator_biasprm[a, 1] = -c.servo_kp; m.actuator_biasprm[a, 2] = -c.servo_kv
        m.actuator_forcelimited[a] = c.servo_torque_limit is not None
        if c.servo_torque_limit is not None:
            m.actuator_forcerange[a] = (-c.servo_torque_limit, c.servo_torque_limit)
    m.dof_armature[driver.dofs] += c.servo_armature; m.dof_frictionloss[driver.dofs] += c.servo_frictionloss
    if c.servo_torque_limit is not None:
        orig = sim._limit_torque_by_speed
        def limited():
            orig()
            stall = sim._stall_torque; turning = sim.data.qvel[driver.dofs]
            push = stall * np.clip(1 - np.abs(turning) / c.max_joint_speed, 0, 1)
            m.actuator_forcerange[driver.acts, 0] = np.where(turning < 0, -push, -stall)
            m.actuator_forcerange[driver.acts, 1] = np.where(turning > 0, push, stall)
        sim._limit_torque_by_speed = limited

def sweep_tracker(sim):
    state = {"max": 0.0}
    _, left = sim._heading(); origin = sim.data.xpos[sim.core_body][:2].copy()
    rb = sim.model.geom_rbound
    def on_step(sim):
        lat = (sim.data.geom_xpos[:, :2] - origin) @ left
        state["max"] = max(state["max"], float(np.max(np.abs(lat) + rb)))
    return state, on_step

def run(run_dir, legs, upper, gains, floors, steering=0.0, label=""):
    spec, genome = load_champion(Path(run_dir))
    sim_cfg = replace(spec.sim, steering_gain=steering)
    morph = replace(spec.morphology, upper_leg_bricks=upper)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    DOUBLE["legs"] = legs
    out = []
    for gain, hip_gain in gains:
        for floor in floors:
            sim = HexapodSim(morph, spec.terrain(floor), sim_cfg)
            ctrl = make_controller(spec.controller, params, sim.control_dt)
            if legs:
                drv = Hip2Driver(ctrl, sim, gain, hip_gain); apply_servo_model_to_hip2(sim, drv); ctrl = drv
            st, cb = sweep_tracker(sim)
            r15 = sim.rollout(ctrl, 15.0, on_step=cb, measure_legs=True)
            r30 = sim.rollout(ctrl, 30.0, measure_legs=True)
            row = dict(label=label, legs=len(legs), upper=upper, hip2_gain=gain, hip_gain=hip_gain, floor=floor,
                       forward15=round(r15.forward, 3), fitness15=round(r15.fitness, 3), speed=round(r15.speed, 3),
                       leg_gap_cm=round((r15.min_leg_gap or 0) * 100, 2), clear_cm=round(r15.min_clearance * 100, 2),
                       too_low=round(r15.body_too_low, 3), legs_close=round(r15.legs_too_close, 3),
                       lateral=round(r15.lateral, 3), yaw_deg=round(math.degrees(r15.yaw), 1), failed=r15.failed,
                       sweep_m=round(2 * st["max"], 3), t3m=None if r30.time_to_3m is None else round(r30.time_to_3m, 2),
                       race_leg_gap_cm=round((r30.min_leg_gap or 0) * 100, 2), race_failed=r30.failed,
                       mass=round(float(sim.model.body_subtreemass[sim.core_body]), 3))
            print(json.dumps(row)); sys.stdout.flush(); out.append(row)
    return out

if __name__ == "__main__":
    which = sys.argv[1]
    floors = ["flat", "linoleum", "carpet", "rugged_carpet"]
    ALL = tuple(LEG_NAMES)
    if which == "soft":
        rd = "/Users/user/Desktop/Research Robotics/runs/fast-l-robust"
        run(rd, (), 2, [(0, 1)], floors, label="baseline fast-l body")
        run(rd, ALL, 1, [(0, 1), (0.5, 0.5), (0.5, 1), (1, 1)], floors, label="1 thigh + hip2 (same leg length)")
        run(rd, ALL, 2, [(1, 1)], ["flat"], label="2 thigh + hip2 (+0.1 m leg)")
        run(rd, ("L1", "R1", "L3", "R3"), 1, [(1, 1)], floors, label="hip2 on front+rear legs only (16 servos)")
    elif which == "geared":
        rd = "/Users/user/Desktop/Research Robotics/runs/speed-geared-knee45-thigh2-spine2"
        fl = ["linoleum", "carpet", "rugged_carpet"]
        run(rd, (), 2, [(0, 1)], fl, label="baseline geared")
        run(rd, ALL, 1, [(0, 1), (0.25, 1), (0.5, 1), (1, 1), (0.5, 0.5)], fl, label="1 thigh + hip2 geared")
