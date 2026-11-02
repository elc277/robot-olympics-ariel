import sys, json
sys.path.insert(0, ".")
from check import *
rng = np.random.default_rng(31)
draws = [dict(friction_scale=float(rng.uniform(.9, 1.1)), phase=float(rng.uniform(0, 1)) * 0, servo_scale=float(rng.uniform(.95, 1.05)), extra_delay=float(rng.uniform(0, .02)), extra_payload=float(rng.uniform(0, .1))) for _ in range(40)]
for tag in sys.argv[1:]:
    ts, keep, b, l, w = [], 0, [], [], []
    for dr in draws:
        _, sim, ctl = mk(tag)
        r = sim.rollout(ctl, 15.0, None, Scenario(**dr), measure_legs=True, measure_lane=True)
        ts.append(r.time_to_3m if r.time_to_3m else np.nan); b.append(r.min_clearance * 100); l.append(r.min_leg_gap * 100); w.append(r.lane)
        keep += r.min_clearance >= .02 and r.min_leg_gap >= .01 and r.lane <= 1.5 and not r.failed
    ts = np.array(ts); b, l, w = map(np.array, (b, l, w))
    print(f"{tag:20s} t3 p10/med/p90 {np.nanpercentile(ts,10):.2f}/{np.nanmedian(ts):.2f}/{np.nanpercentile(ts,90):.2f} max {np.nanmax(ts):.2f} DNF {int(np.isnan(ts).sum())} | all rules {keep}/40 | body<2 {int((b<2).sum())} legs<1 {int((l<1).sum())} lane>1.5 {int((w>1.5).sum())} lane max {w.max():.2f}", flush=True)
