"""Foot slip in stance, friction-cone saturation and mechanical power of the champions."""
from pathlib import Path
import json, sys, math
import numpy as np, mujoco
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion

def measure(run_dir, floor, friction=None, duration=15.0):
    spec, genome = load_champion(Path(run_dir))
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    if friction is not None:
        sim.set_friction(friction)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    m, d = sim.model, sim.data
    feet = list(sim._feet); floor_id = sim._floor
    mu = float(m.geom_friction[floor_id, 0])
    vel = np.zeros(6); force = np.zeros(6)
    rec = dict(stance=0, slip=0, slip_speed=[], saturated=0, contacts=0, power=[], knee_t=[], hip_t=[],
               steps=0, foot_speed_all=[], stance_disp=0.0)
    core_prev = {"p": None}
    knees = sim._actuators[1::2]; hips = sim._actuators[0::2]
    kd = sim._servo_dofs[1::2]; hd = sim._servo_dofs[0::2]
    def on_step(sim):
        if d.time < STAND_UP_SECONDS: return
        rec["steps"] += 1
        tau = d.actuator_force[sim._actuators]; w = d.qvel[sim._servo_dofs]
        rec["power"].append(float(np.sum(np.abs(tau * w))))
        rec["knee_t"].append(float(np.max(np.abs(d.actuator_force[knees]))))
        rec["hip_t"].append(float(np.max(np.abs(d.actuator_force[hips]))))
        in_contact = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if floor_id not in (c.geom1, c.geom2): continue
            foot = c.geom2 if c.geom1 == floor_id else c.geom1
            if foot not in feet: continue
            in_contact.add(foot)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, foot, vel, 0)
            r = c.pos - d.geom_xpos[foot]
            v_point = vel[3:] + np.cross(vel[:3], r)
            s = float(np.linalg.norm(v_point[:2]))
            rec["contacts"] += 1
            rec["slip_speed"].append(s)
            if s > 0.03: rec["slip"] += 1
            mujoco.mj_contactForce(m, d, i, force)
            fn, ft = force[0], float(np.linalg.norm(force[1:3]))
            if fn > 0.5 and ft >= 0.95 * mu * fn: rec["saturated"] += 1
        rec["stance"] += len(in_contact)
    r = sim.rollout(ctrl, duration, on_step=on_step, measure_legs=True)
    ss = np.array(rec["slip_speed"]) if rec["slip_speed"] else np.zeros(1)
    n = max(rec["steps"], 1)
    return dict(run=run_dir.split("/")[-1], floor=floor, mu=mu, forward=round(r.forward, 3), speed=round(r.speed, 3),
                t3m=r.time_to_3m, feet_down_mean=round(rec["stance"] / n, 2),
                contact_samples=rec["contacts"], slip_frac=round(rec["slip"] / max(rec["contacts"], 1), 3),
                slip_speed_mean=round(float(ss.mean()), 3), slip_speed_p90=round(float(np.percentile(ss, 90)), 3),
                cone_saturated_frac=round(rec["saturated"] / max(rec["contacts"], 1), 3),
                mech_power_W_mean=round(float(np.mean(rec["power"])), 2), mech_power_W_p95=round(float(np.percentile(rec["power"], 95)), 2),
                knee_torque_p50=round(float(np.percentile(rec["knee_t"], 50)), 2), knee_torque_p95=round(float(np.percentile(rec["knee_t"], 95)), 2),
                hip_torque_p95=round(float(np.percentile(rec["hip_t"], 95)), 2))

if __name__ == "__main__":
    R = "/Users/user/Desktop/Research Robotics/runs/"
    jobs = [(R + "fast-l-robust", f, None) for f in ("flat", "linoleum", "carpet", "rugged_carpet")]
    jobs += [(R + "fast-l-robust", "flat", 0.2), (R + "fast-l-robust", "flat", 0.5), (R + "fast-l-robust", "flat", 1.5)]
    jobs += [(R + "race24-legs-forever", f, None) for f in ("flat", "linoleum", "carpet")]
    jobs += [(R + "speed-geared-knee45-thigh2-spine2", f, None) for f in ("linoleum", "carpet")]
    for rd, f, mu in jobs:
        print(json.dumps(measure(rd, f, mu))); sys.stdout.flush()
