import sys, os
os.chdir(sys.argv[1]); sys.path.insert(0, ".")
from cma2 import *
NS = replace(RULES, max_joint_speed=None)
for name in ("noslew_rules2",):
    g = json.load(open(f"cma_{name}.json"))["gait"]
    for D in (15.0, 20.0, 30.0):
        sm = HexapodSim(RACE, TERRAINS["flat"], NS)
        rr = sm.rollout(C2(g), D, measure_legs=True, measure_lane=True)
        print(name, D, "t3", rr.time_to_3m, "lat", round(rr.lateral, 3), "body", round(rr.min_clearance * 100, 2), "legs", round(rr.min_leg_gap * 100, 2), "lane", round(rr.lane, 3))
# first-order bound of the stock ARIEL Controller on a free joint: q' = u - q (tau 1 s); u from ctrl
import numpy as np
for f in (0.5, 0.75, 1.0, 1.5, 1.82, 2.0, 3.0):
    res = {}
    for mode in ("direct50", "slew5.82", "stock10"):
        dt = 0.002; q = 0.0; u = 0.0; rate = []; T = 20.0; n = int(T / dt)
        for i in range(n):
            t = i * dt; w = (np.pi / 2) * np.sign(np.sin(2 * np.pi * f * t) + 1e-12)
            if mode == "direct50":
                if i % 10 == 0: u = w
            elif mode == "slew5.82":
                if i % 10 == 0: u = float(np.clip(w, u - 5.82 * .02, u + 5.82 * .02))
            else:
                if i % 50 == 0: u = float(np.clip(.5 * u + .5 * w, -np.pi / 2, np.pi / 2))
            qd = u - q; q += dt * qd
            if t > 10: rate.append(abs(qd))
        res[mode] = round(float(np.mean(rate)), 3)
    print("f", f, res)
