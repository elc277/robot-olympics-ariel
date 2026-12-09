"""Sceptic check: knee load, lever and payload sensitivity of the 24-brick body
under the project's torque-limited (geared) servo. Read-only."""
import sys, json
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario, ROBOT_PREFIX
from hexapod.morphology import LEG_NAMES
from hexapod.calibration import load_calibration

run = sys.argv[1]; floors = sys.argv[2:] or ["linoleum"]
spec, genome = load_champion(PROJECT / "runs" / run)
sim_cfg = spec.sim
if sim_cfg.servo_torque_limit is None:
    sim_cfg = load_calibration(PROJECT / "experiments/geared_servo.json").apply_to_sim(sim_cfg)
print("sim:", {k: getattr(sim_cfg, k) for k in ("servo_kp","servo_kv","servo_torque_limit","servo_armature","servo_frictionloss","max_joint_speed","min_leg_gap")})
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
print("knee offsets", np.round(params.offset[:,1],3), "knee amp", np.round(params.amplitude[:,1],3), "hip amp", np.round(params.amplitude[:,0],3), "freq", round(float(params.frequency),3))
stall = sim_cfg.servo_torque_limit
for floor in floors:
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), sim_cfg)
    m = sim.model
    print("mass kg", float(m.body_subtreemass[sim.core_body]))
    knee_j = [m.joint(f"{ROBOT_PREFIX}{leg}_knee_servo").id for leg in LEG_NAMES]
    hip_j = [m.joint(f"{ROBOT_PREFIX}{leg}_hip_servo").id for leg in LEG_NAMES]
    rec = {k: [] for k in ("t","tq","contact","klever","hlever","qvel","qpos")}
    qadr = m.jnt_qposadr[np.array(hip_j+knee_j)]; dadr = m.jnt_dofadr[np.array(hip_j+knee_j)]
    def on_step(s):
        d = s.data
        rec["t"].append(d.time); rec["tq"].append(d.actuator_force[s._actuators].copy())
        rec["contact"].append(s.foot_contacts().copy())
        feet = d.geom_xpos[s._feet]
        rec["klever"].append(np.linalg.norm((feet - np.array([d.xanchor[j] for j in knee_j]))[:, :2], axis=1))
        rec["hlever"].append(np.linalg.norm((feet - np.array([d.xanchor[j] for j in hip_j]))[:, :2], axis=1))
        rec["qvel"].append(d.qvel[dadr].copy()); rec["qpos"].append(d.qpos[qadr].copy())
    r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, on_step=on_step, measure_legs=True)
    t = np.array(rec["t"]); tq = np.abs(np.array(rec["tq"])); c = np.array(rec["contact"]).astype(bool)
    win = (t >= 5) & (t <= 15); hips = np.arange(0,12,2); knees = np.arange(1,12,2)
    kc = tq[win][:,knees][c[win]]; ks = tq[win][:,knees][~c[win]]; hc = tq[win][:,hips][c[win]]; hs = tq[win][:,hips][~c[win]]
    p = lambda x: np.round(np.percentile(x,[50,90,99]),2)
    qv = np.abs(np.array(rec["qvel"]))[win]
    print(f"{run} {floor}: t3m {r.time_to_3m} fit30 {r.fitness:.2f} legs {r.min_leg_gap} clear {r.min_clearance:.3f} failed {r.failed}")
    print(f"  knee stance p50/90/99 {p(kc)} swing {p(ks)} | hip stance {p(hc)} swing {p(hs)} | frac knee stance >=0.95*stall {np.mean(kc>=0.95*stall):.3f} | frac any joint >=0.95 stall {np.mean(tq[win]>=0.95*stall):.3f}")
    print(f"  knee lever m {np.round(np.array(rec['klever'])[win].mean(0),3)} hip lever {np.round(np.array(rec['hlever'])[win].mean(0),3)} contact frac {np.round(c[win].mean(0),2)}")
    print(f"  |qvel| p50/90/99 hips {p(qv[:, :6].ravel())} knees {p(qv[:, 6:].ravel())} rad/s; knee qpos mean {np.round(np.array(rec['qpos'])[win][:,6:].mean(0),2)}")
    for extra in (0.25, 0.5, 0.7, 1.0):
        r2 = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, scenario=Scenario(extra_payload=extra), measure_legs=True)
        print(f"  payload +{extra}: t3m {r2.time_to_3m} fit30 {r2.fitness:.2f} legs {r2.min_leg_gap} clear {r2.min_clearance:.3f} failed {r2.failed}")
    for sc in (0.85, 0.7):
        r3 = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, scenario=Scenario(servo_scale=sc), measure_legs=True)
        print(f"  servo x{sc}: t3m {r3.time_to_3m} fit30 {r3.fitness:.2f} legs {r3.min_leg_gap} clear {r3.min_clearance:.3f} failed {r3.failed}")
