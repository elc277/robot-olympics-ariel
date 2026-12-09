"""What the real servo might do to our best gaits: each gait, not retrained, on the race course's 12 courses
under weaker servo settings. Judged up to the 3 m line."""
import json, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
from hexapod.terrain import TERRAINS
import heldout
GE = json.load(open("experiments/geared_servo.json"))
GB = {k: GE[k] for k in ("servo_armature", "servo_frictionloss") if k in GE}
CASES = [("Datasheet", {}), ("Torque 1.2", {"servo_torque_limit": 1.2}), ("Torque 1.0", {"servo_torque_limit": 1.0}), ("Torque 0.8", {"servo_torque_limit": 0.8}),
         ("Speed 4.5", {"max_joint_speed": 4.5}), ("Speed 3.5", {"max_joint_speed": 3.5}), ("Gearbox", GB), ("Gearbox, 1.0", {**GB, "servo_torque_limit": 1.0}), ("Gearbox, 1.0, speed 4.5", {**GB, "servo_torque_limit": 1.0, "max_joint_speed": 4.5})]
GAITS = ["race-clean-legs-forever", "race-clean-cpg-short-forever", "race-clean-cpg-24-forever"]
def job(a):
    run, label, ch = a
    spec, g = load_champion(Path("runs") / run); p = encoding_for(spec.controller, spec.symmetry).decode(g)
    s = HexapodSim(spec.morphology, TERRAINS["race"], replace(spec.sim, **ch))
    rs = [s.rollout(make_controller(spec.controller, p, s.control_dt), 15.0, scenario=x, measure_legs=True) for x in heldout.race_scenarios()]
    t = [r.time_to_3m for r in rs]; f = [x for x in t if x is not None]
    clean = sum(x is not None and r.judged_min_clearance >= .02 and r.judged_min_leg_gap >= .01 for r, x in zip(rs, t))
    return dict(run=run, case=label, median=st.median(f) if f else None, worst=max(f) if f else None, finished=len(f), clean=clean)
if __name__ == "__main__":
    jobs = [(g, l, c) for g in GAITS for l, c in CASES]
    with ProcessPoolExecutor(2) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open("experiments/results/training_graphs/real_servo_bands.json", "w"), indent=1)
    for r in res: print(r["run"][11:24], r["case"], r["median"], r["worst"], r["finished"], r["clean"])
