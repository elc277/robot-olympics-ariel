import sys
sys.path.insert(0, ".")
from check import *
import json
print("seed7 fitness", json.load(open(RUNS["R1-seed7"] / "best.json"))["fitness"])
for tag in ("H1-legs-noslew-2", "R1-seed7", "H3-L-ns2"):
    _, sim, ctl = mk(tag)
    p = []
    r = sim.rollout(ctl, 60.0, lambda s: p.append(s.data.xpos[s.core_body][:2].copy()), measure_legs=True, measure_lane=True)
    p = np.array(p); seg = [round(float((p[int((t + 15) / .02) - 1, 1] - p[max(int(t / .02) - 1, 0), 1]) / 15), 3) for t in (0, 15, 30, 45)]
    print(tag, "60 s: fwd", round(r.forward, 2), "v per 15 s", seg, "body", round(r.min_clearance * 100, 2), "legs", round(r.min_leg_gap * 100, 2), "lane", round(r.lane, 2), "failed", r.failed, flush=True)
