"""The weak-servo overnight gaits on the 12 held-out race courses (heldout.race_scenarios, seed 2029), each under
its own servo; rules judged up to the 3 m line. Then the leaders and the clean-score parents across servo models."""
import json, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, NOMINAL
from hexapod.terrain import TERRAINS
import heldout
OUT = Path("experiments/results/weak_servo")
RUNS = ["weak-cpg-short", "weak-cpg-short-forever", "weak-cpg-short-forever-b1", "weak-cpg-short-forever-b2", "weak-legs", "weak-legs-forever"] + [f"weak-legs-forever-b{k}" for k in range(1, 9)]
PARENTS = ["race-clean-legs-forever", "race-clean-cpg-short-forever"]
GB = dict(servo_armature=0.005, servo_frictionloss=0.1)
BARE = dict(servo_armature=0.0, servo_frictionloss=0.0)
CASES = [("datasheet 1.32", {**BARE, "servo_torque_limit": 1.32}), ("gearbox 1.32", {**GB, "servo_torque_limit": 1.32}), ("gearbox 1.2", {**GB, "servo_torque_limit": 1.2}),
         ("gearbox 1.0", {**GB, "servo_torque_limit": 1.0}), ("gearbox 0.8", {**GB, "servo_torque_limit": 0.8}), ("gearbox 1.0, speed 4.5", {**GB, "servo_torque_limit": 1.0, "max_joint_speed": 4.5}),
         ("gearbox 1.0, speed 3.5", {**GB, "servo_torque_limit": 1.0, "max_joint_speed": 3.5})]
def measure(run, change):
    spec, g = load_champion(Path("runs") / run); P = encoding_for(spec.controller, spec.symmetry).decode(g)
    cfg = replace(spec.sim, **change) if change else spec.sim
    def roll(floor, s=NOMINAL):
        sim = HexapodSim(spec.morphology, TERRAINS[floor], cfg); rec = []; left = np.array([-1.0, 0.0]); org = np.zeros(2)
        def on(m): rec.append((m.data.time, m.leg_gap(), m.body_clearance(), 2 * m._lateral_extent(org, left)))
        r = sim.rollout(make_controller(spec.controller, P, sim.control_dt), 15.0, scenario=s, on_step=on, measure_legs=True, measure_lane=True)
        return r, np.array(rec)
    f, _ = roll("flat"); l, _ = roll("linoleum"); n, _ = roll("race")
    out = [roll("race", s) for s in heldout.race_scenarios()]; t = [r.time_to_3m for r, _ in out]; ok = [x for x in t if x is not None]
    L = B = C = 0; H = []; dp = 9; lo = 9; lanes = []
    for (r, a), tt in zip(out, t):
        w = a[a[:, 0] <= (tt or 15.0)]; leg = w[:, 1]; cl = w[w[:, 0] >= 0.26, 2]
        bl = (leg < .01).any(); bb = (cl < .02).any(); L += bl; B += bb; C += (tt is not None) and not (bl or bb)
        H.append(int(((leg[1:] < 0) & (leg[:-1] >= 0)).sum() + (leg[0] < 0))); dp = min(dp, leg.min()); lo = min(lo, cl.min()); lanes.append(w[:, 3].max())
    return dict(run=run, controller=spec.controller, kp=cfg.servo_kp, kv=cfg.servo_kv, torque=cfg.servo_torque_limit, armature=cfg.servo_armature, friction=cfg.servo_frictionloss, speed=cfg.max_joint_speed,
                flat=f.time_to_3m, lino=l.time_to_3m, nominal=n.time_to_3m, nominal_score=n.fitness, median=st.median(ok) if ok else None, worst=max(ok) if ok else None, dnf=sum(x is None for x in t),
                legs=int(L), body=int(B), clean=int(C), overlaps=float(np.median(H)), deep=float(100 * dp), low=float(100 * lo), lane_med=float(np.median(lanes)), lane_max=float(max(lanes)), lane_over=int(sum(x > 1.5 for x in lanes)), times=t)
def own(run): return measure(run, None)
def cross(a):
    run, label, ch = a; d = measure(run, ch); d["case"] = label; return d
fm = lambda x: "DNF" if x is None else f"{x:.2f}"
def row(d): return f"{fm(d['flat']):>5s} {fm(d['lino']):>5s} {fm(d['nominal']):>5s} {fm(d['median']):>5s} {fm(d['worst']):>5s} {d['dnf']:3d} {d['legs']:4d} {d['body']:4d} {d['clean']:5d} {d['overlaps']:5.1f} {d['deep']:5.1f} {d['low']:5.1f} {d['lane_med']:5.2f} {d['lane_max']:5.2f} {d['lane_over']:4d}"
HEAD = f"{'flat':>5s} {'lino':>5s} {'race':>5s} {'med':>5s} {'worst':>5s} {'DNF':>3s} {'legs':>4s} {'body':>4s} {'clean':>5s} {'over':>5s} {'deep':>5s} {'low':>5s} {'lane':>5s} {'max':>5s} {'>1.5':>4s}"
if __name__ == "__main__":
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(own, RUNS + PARENTS))
        print(f"{'run':30s} {'tq':>4s} {'arm':>6s} {HEAD}")
        for d in res: print(f"{d['run']:30s} {d['torque']:4.2f} {d['armature']:6.3f} {row(d)}", flush=True)
        json.dump(res, open(OUT / "own_servo.json", "w"), indent=1)
        fin = [d for d in res if d["run"].startswith("weak") and d["median"] is not None]
        key = lambda d: (d["dnf"], -d["clean"], d["median"])
        leaders = {}
        for prefix in ("weak-cpg", "weak-legs"):
            for d in sorted([x for x in fin if x["run"].startswith(prefix)], key=key)[:3]: leaders[d["run"]] = 1
        names = list(leaders) + PARENTS
        crossed = list(ex.map(cross, [(n, l, c) for n in names for l, c in CASES]))
        json.dump(crossed, open(OUT / "across_servos.json", "w"), indent=1)
        print(); print(f"{'run':30s} {'case':24s} {HEAD}")
        for d in crossed: print(f"{d['run']:30s} {d['case']:24s} {row(d)}", flush=True)
