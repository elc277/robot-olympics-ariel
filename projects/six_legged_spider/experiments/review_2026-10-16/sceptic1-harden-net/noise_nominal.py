import sys, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
RUN = Path("/Users/user/Desktop/Research Robotics/runs/race24-legs-forever")
def run(job):
    floor, sigma = job
    spec, genome = load_champion(RUN)
    sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
    ctl = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(genome), sim.control_dt)
    if sigma:
        rng = np.random.default_rng(0); orig = ctl.observe
        def observe(self, s):
            orig(s); self._sensors = np.clip(self._sensors + rng.normal(0, sigma, self._sensors.shape), -1, 1)
        ctl.observe = types.MethodType(observe, ctl)
    r = sim.rollout(ctl, 15.0, measure_legs=True)
    return floor, sigma, round(r.fitness,2), round(r.forward,2), r.time_to_3m, round(r.min_leg_gap*100,2), round(r.legs_too_close,4), round(r.min_clearance*100,2), round(r.body_too_low,4)
if __name__ == "__main__":
    jobs = [    (f, s) for s in (0.0, 0.05, 0.1, 0.2) for f in ("flat","linoleum","carpet","rugged_carpet")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for row in pool.map(run, jobs):
            print("floor %-14s sigma %.2f fitness %5.2f forward %5.2f t3m %s legs %5.2f cm close %.4f clr %5.2f cm low %.4f" % row)
