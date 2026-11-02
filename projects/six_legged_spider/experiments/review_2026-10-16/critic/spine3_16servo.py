import sys, math
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic")
import double_hip as DH
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
cfg = replace(spec.sim, steering_gain=0.0)
OUTER = ("L1", "R1", "L3", "R3"); MID = ("L2", "R2")
cases = [("16 servos: hip2 outer legs, 3 spine, g2=0.5", OUTER, 0.5), ("16 servos: hip2 outer legs, 3 spine, g2=1", OUTER, 1.0),
         ("14 servos: hip2 middle legs, 3 spine, g2=1", MID, 1.0)]
for label, legs, g2 in cases:
    DH.DOUBLE["legs"] = legs
    for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
        sim = HexapodSim(replace(spec.morphology, upper_leg_bricks=1, spine_spacer_bricks=3), spec.terrain(floor), cfg)
        # legs without hip2 keep 2 thigh bricks? No: morphology is global, so legs without hip2 are 0.1 m shorter here.
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        drv = DH.Hip2Driver(ctrl, sim, g2, 1.0); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
        r = sim.rollout(ctrl, 15.0, measure_legs=True); r30 = sim.rollout(ctrl, 30.0, measure_legs=True)
        print(f"{label:44s} {floor:14s} fwd15={r.forward:5.2f} fit={r.fitness:6.2f} legs={(r.min_leg_gap or 0)*100:5.2f}cm clear={r.min_clearance*100:5.2f} low={r.body_too_low:.2f} close={r.legs_too_close:.2f} yaw={math.degrees(r.yaw):6.1f} t3m={r30.time_to_3m}")
        sys.stdout.flush()
