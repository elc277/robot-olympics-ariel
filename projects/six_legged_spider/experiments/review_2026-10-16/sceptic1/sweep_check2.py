"""Strip of the lane swept while crossing 3 m (perpendicular to the t = 0 heading,
every robot geom incl. its bounding radius), plus race margins. Read-only."""
import sys, math
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim
ROOT = Path("/Users/user/Desktop/Research Robotics")

def sweep(run, floor, steering, seconds=30.0):
    spec, genome = load_champion(Path(run) if run.startswith("/") else ROOT / "runs" / run)
    sim = HexapodSim(spec.morphology, terrain_for(spec, floor), replace(spec.sim, steering_gain=steering))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    m, d = sim.model, sim.data
    robot = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] > 0 and g != sim._floor])
    rb = m.geom_rbound[robot]
    rec = []  # (t, forward_of_core, min_lat, max_lat) in the t=0 frame
    frame = {}
    def on_step(s):
        if not frame:
            f, l = s._heading(); frame["f"], frame["l"], frame["o"] = f, l, d.xpos[s.core_body][:2].copy()
        lat = (d.geom_xpos[robot][:, :2] - frame["o"]) @ frame["l"]
        fwd = (d.xpos[s.core_body][:2] - frame["o"]) @ frame["f"]
        rec.append((d.time, fwd, (lat - rb).min(), (lat + rb).max()))
    r = sim.rollout(ctl, seconds, on_step=on_step, measure_legs=True)
    a = np.array(rec)
    t3 = r.time_to_3m
    upto = a[:, 1] <= 3.0 if t3 is not None else np.ones(len(a), bool)
    width = a[upto, 3].max() - a[upto, 2].min()
    rest = a[0, 3] - a[0, 2]
    print(f"{run:36s} {floor:9s} steer={steering:<3g} 3m in {t3!s:>6} | strip swept to 3 m {width*100:5.1f} cm (at rest {rest*100:5.1f} cm; "
          f"left edge {a[upto,2].min()*100:+6.1f}, right edge {a[upto,3].max()*100:+6.1f}) | 30 s: legs {(r.min_leg_gap or float("nan"))*100:5.1f} cm body {r.min_clearance*100:4.1f} cm lateral {r.lateral:+5.2f} m yaw {math.degrees(r.yaw):+6.1f} deg", flush=True)

import json
D = "/private/tmp/claude-501/-Users-user-Desktop-Research-Robotics/ca37bd99-58be-4332-8953-78b779ad7dcf/scratchpad/review2/sceptic1/dryrun/final-dry60"
b = json.load(open(D + "/best.json")); print("final-dry60 gait:", round(b["gait"]["frequency_hz"], 2), "Hz, duty", round(b["gait"]["duty"], 2), "| steering gain", b["spec"]["sim"]["steering_gain"], "| executed hip ranges", {k: [round(x, 2) for x in v] for k, v in b["executed_command_range"].items() if k in ("L1_hip", "L2_hip", "L3_hip")})
for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
    sweep(D, floor, b["spec"]["sim"]["steering_gain"], seconds=30.0 if floor != "rugged_carpet" else 20.0)
