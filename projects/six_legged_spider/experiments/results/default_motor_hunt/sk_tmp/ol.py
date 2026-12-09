import sys, os
os.chdir(sys.argv[1]); sys.path.insert(0, ".")
from cma2 import *
from hexapod.simulation import Scenario
NS = replace(RULES, max_joint_speed=None)
class Sh:
    def __init__(s, c, dt): s.c = c; s.dt = dt
    def reset(s): s.c.reset()
    def __call__(s, t): return s.c(t + s.dt)
for name in ("noslew_rules2", "noslew_free2"):
    r = json.load(open(f"cma_{name}.json")); g = r["gait"]
    f = g.get("freq", g.get("f", g.get("frequency", 1.67)))
    print(name, {k: round(v, 3) for k, v in g.items() if isinstance(v, (int, float))})
    for lab, ct, fs, sft in (("nominal", NS, 1.0, 0), ("friction .9", NS, .9, 0), ("friction 1.1", NS, 1.1, 0), ("phase .05", NS, 1, .05), ("phase .1", NS, 1, .1), ("phase .25", NS, 1, .25), ("phase .5", NS, 1, .5)):
        sm = HexapodSim(RACE, TERRAINS["flat"], ct)
        ctl = C2(g)
        if sft: ctl = Sh(ctl, sft / f)
        rr = sm.rollout(ctl, 30.0, None, Scenario(friction_scale=fs), measure_legs=True, measure_lane=True)
        print(f"  {lab:14s} t3 {rr.time_to_3m} v {rr.forward/30:.3f} lat {rr.lateral:+.2f} yaw {rr.yaw:+.2f} body {rr.min_clearance*100:.2f} low {rr.body_too_low:.3f} legs {rr.min_leg_gap*100:.2f} close {rr.legs_too_close:.3f} lane {rr.lane:.2f} fail {rr.failed}", flush=True)
    sm = HexapodSim(RACE, TERRAINS["flat"], NS); m = sm.model
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.noslip_iterations = 20
    rr = sm.rollout(C2(g), 30.0, measure_legs=True, measure_lane=True)
    print(f"  elliptic+noslip t3 {rr.time_to_3m} v {rr.forward/30:.3f} lat {rr.lateral:+.2f} yaw {rr.yaw:+.2f} body {rr.min_clearance*100:.2f} legs {rr.min_leg_gap*100:.2f} lane {rr.lane:.2f}", flush=True)
