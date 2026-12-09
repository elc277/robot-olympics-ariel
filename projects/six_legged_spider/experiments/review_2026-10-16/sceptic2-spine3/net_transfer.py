"""Zero-shot transfer of the 24-brick race networks to the 2+3 (26-brick) body: own spec, 30 s race, 4 floors."""
import sys, os, math
os.chdir("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, os.getcwd())
from dataclasses import replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hexapod.simulation import HexapodSim
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for

def job(args):
    run, spine, floor = args
    spec, genome = load_champion(Path("runs") / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    sim = HexapodSim(replace(spec.morphology, spine_spacer_bricks=spine), terrain_for(spec, floor), spec.sim)
    ctrl = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(ctrl, 30.0, measure_legs=True)
    return (f"{run:30s} spine={spine} {floor:14s} t3m={r.time_to_3m} fwd30={r.forward:5.2f} legs={100*(r.min_leg_gap or 0):5.2f}cm "
            f"clear={100*r.min_clearance:4.2f}cm low={r.body_too_low:.2f} close={r.legs_too_close:.2f} yaw30={math.degrees(r.yaw):5.1f} failed={r.failed}")

if __name__ == "__main__":
    jobs = [(run, sp, fl) for run in ("race24-legs-forever", "race24-contact-seeded-forever") for sp in (2, 3)
            for fl in ("flat", "linoleum", "carpet", "rugged_carpet")]
    with ProcessPoolExecutor(2) as pool:
        for line in pool.map(job, jobs):
            print(line, flush=True)
