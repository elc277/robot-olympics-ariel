"""Does the code's hand-made tripod prior walk on the 24-brick race body under a
STIFF servo (the critic's hand_tuned.log only tried ARIEL's soft servo)?"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.calibration import Calibration
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim

spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
GEARED = {"servo_kp": 13.0, "servo_kv": 0.23, "servo_torque_limit": 1.32,
          "servo_armature": 0.005, "servo_frictionloss": 0.1, "max_joint_speed": 5.817764173314432}
MODELS = {
    "geared (1.32 N m, 5.8 rad/s)": GEARED,
    "geared weak (0.8 N m, 3.5 rad/s)": {**GEARED, "servo_torque_limit": 0.8, "max_joint_speed": 3.5},
    "geared mid (1.0 N m, 4.5 rad/s)": {**GEARED, "servo_torque_limit": 1.0, "max_joint_speed": 4.5},
}
enc = encoding_for(spec.controller, spec.symmetry)
floors = ["flat", "linoleum", "carpet", "rugged_carpet"]
for label, vals in MODELS.items():
    cal = Calibration(sim=vals, terrain_friction={}, source=label)
    sim_cfg = cal.apply_to_sim(spec.sim)
    for gait_name, g in (("prior tripod", enc.prior()), ("fast-l-robust champion", genome)):
        params = enc.decode(g)
        out = {}
        for f in floors:
            sim = HexapodSim(spec.morphology, cal.apply_to_terrain(spec.terrain(f)), sim_cfg)
            r = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, measure_legs=True)
            out[f] = dict(t3m=r.time_to_3m, fwd30=round(r.forward, 2), legs_cm=round((r.min_leg_gap or 0) * 100, 1),
                          clear_cm=round(r.min_clearance * 100, 1), failed=r.failed, lat=round(abs(r.lateral), 2))
        print(label, "|", gait_name, "|", json.dumps(out), flush=True)
