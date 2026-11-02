import sys, json
from pathlib import Path
from dataclasses import replace
sys.path.insert(0, "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/critic")
import double_hip as DH
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.morphology import LEG_NAMES
spec, genome = load_champion(Path("/Users/user/Desktop/Research Robotics/runs/fast-l-robust"))
params = encoding_for(spec.controller, spec.symmetry).decode(genome)
cfg = replace(spec.sim, steering_gain=0.0)
cases = [("2 thigh + 2 spine (fast-l, control)", (), 2, 2, 0, 1),
         ("2 thigh + 3 spine (26 bricks)", (), 2, 3, 0, 1),
         ("1 thigh + hip2, 2 spine, g2=0.5", tuple(LEG_NAMES), 1, 2, 0.5, 1),
         ("1 thigh + hip2, 3 spine, g2=0.5", tuple(LEG_NAMES), 1, 3, 0.5, 1),
         ("1 thigh + hip2, 3 spine, g2=0.75", tuple(LEG_NAMES), 1, 3, 0.75, 1)]
for label, legs, upper, spine, g2, g1 in cases:
    DH.DOUBLE["legs"] = legs
    for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
        sim = HexapodSim(replace(spec.morphology, upper_leg_bricks=upper, spine_spacer_bricks=spine), spec.terrain(floor), cfg)
        ctrl = make_controller(spec.controller, params, sim.control_dt)
        if legs:
            drv = DH.Hip2Driver(ctrl, sim, g2, g1); DH.apply_servo_model_to_hip2(sim, drv); ctrl = drv
        r = sim.rollout(ctrl, 15.0, measure_legs=True); r30 = sim.rollout(ctrl, 30.0, measure_legs=True)
        print(f"{label:38s} {floor:14s} fwd15={r.forward:5.2f} fit={r.fitness:6.2f} legs={(r.min_leg_gap or 0)*100:5.2f}cm clear={r.min_clearance*100:5.2f} low={r.body_too_low:.2f} close={r.legs_too_close:.2f} yaw={__import__('math').degrees(r.yaw):6.1f} t3m={r30.time_to_3m}")
        sys.stdout.flush()
