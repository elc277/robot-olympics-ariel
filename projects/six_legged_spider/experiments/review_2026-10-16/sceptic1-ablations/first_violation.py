"""When in a 30 s race does a 15 s-trained champion first break a rule, relative to the 3 m mark?"""
import sys
from pathlib import Path
import numpy as np
from hexapod.replay import load_champion, terrain_for
from hexapod.controller import encoding_for, make_controller
from hexapod.simulation import HexapodSim, STAND_UP_SECONDS

ROOT = Path("/Users/user/Desktop/Research Robotics")
CASES = [("race24-legs-forever", "rugged_carpet"), ("race24-legs-forever", "flat"),
         ("race24-cpg", "linoleum"), ("cvn-cpg-800", "flat"), ("cvn-cpg-800", "carpet"),
         ("cvn-cpg-seed1-800", "flat"), ("fast-l", "linoleum"), ("fast-l-robust", "rugged_carpet")]
for run, tname in CASES:
    spec, genome = load_champion(ROOT / "runs" / run)
    terrain = terrain_for(spec, tname, None)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    controller = make_controller(spec.controller, params, sim.control_dt)
    log = []
    start = None
    def on_step(s):
        global start
        if start is None:
            start = s.data.xpos[s.core_body][:2].copy()
        t = s.data.time
        if t < STAND_UP_SECONDS:
            return
        log.append((t, s.leg_gap(), s.body_clearance()))
    res = sim.rollout(controller, 30.0, on_step=on_step, measure_legs=True)
    arr = np.array(log)
    t3 = res.time_to_3m
    rule = spec.sim.min_leg_gap if spec.sim.min_leg_gap is not None else 0.01
    bad_leg = arr[arr[:, 1] < rule]
    bad_body = arr[arr[:, 2] < spec.sim.min_body_clearance]
    before = arr[arr[:, 0] <= (t3 if t3 else 30)]
    after = arr[arr[:, 0] > (t3 if t3 else 30)]
    f = lambda a, i: f"{a[:, i].min()*100:5.1f}" if len(a) else "  n/a"
    print(f"{run:26s} {tname:14s} 3m@{t3 if t3 is None else round(t3,2)!s:>6} | legs<{rule*100:g}cm first at "
          f"{bad_leg[0,0] if len(bad_leg) else None!s:>6} ({len(bad_leg)} steps) | body<{spec.sim.min_body_clearance*100:g}cm first at "
          f"{bad_body[0,0] if len(bad_body) else None!s:>6} ({len(bad_body)} steps) | min gap cm before/after 3m {f(before,1)}/{f(after,1)} | "
          f"min clearance cm before/after {f(before,2)}/{f(after,2)} | min gap<=15s {arr[arr[:,0]<=15][:,1].min()*100:.1f}, >15s {arr[arr[:,0]>15][:,1].min()*100:.1f}", flush=True)
