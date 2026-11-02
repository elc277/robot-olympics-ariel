"""Spawn and settle on `race`: clearance per control step for standing and fast gaits (read-only)."""
import sys, json
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from heldout import race_scenarios
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import on_own_sections
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
from hexapod.terrain import TERRAINS

class Fixed:
    """Standing: holds one joint target forever."""
    def __init__(self, target): self.target = np.asarray(target, float).ravel()
    def reset(self): pass
    def __call__(self, t): return self.target

RUNS = ["race-ds-legs-forever","race-cpg-24-forever","race-cpg-short-forever","race-legs-forever" ,"lab-legs-forever","fast-l-robust"]
scen = [Scenario(), *race_scenarios()]
out = {}
TH = 0.02
for run in RUNS:
    d = ROOT/"runs"/run
    if not (d/"best.json").exists():
        print("absent", run); continue
    spec, genome = load_champion(d)
    terrain = spec.terrain("race") if any(t.name=="race" for t in spec.terrains) else terrain_for(spec,"race")
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    for mode in ("stand0","standoffset","knee-.2","knee-.4","knee-.6","gait"):
        if mode=="standoffset" and getattr(params,"offset",None) is None: continue
        rows=[]
        for i,s in enumerate(scen):
            s2 = on_own_sections(s, terrain)
            cfg = spec.sim if mode=="gait" else replace(spec.sim, steering_gain=0.0, soft_start=0.0)
            sim = HexapodSim(spec.morphology, terrain, cfg)
            trace=[]
            def on_step(x): trace.append((x.body_clearance(), x.leg_gap(), float(x.data.xpos[x.core_body][1])))
            if mode=="gait":
                c = make_controller(spec.controller, params, sim.control_dt)
            elif mode=="stand0":
                c = Fixed(np.zeros(12))
            elif mode=="standoffset":
                c = Fixed(np.clip(params.offset,-np.pi/2,np.pi/2))
            else:
                c = Fixed(np.tile([0.0,float(mode[4:])],6))
            r = sim.rollout(c, 15.0, on_step=on_step, scenario=s2, measure_legs=True)
            tr=np.array(trace); cl=tr[:,0]; gap=tr[:,1]
            low=np.where(cl<TH)[0]
            # last too-low step inside the first 1.5 s; time clearance first and for good >= rule
            first_ok = np.argmax(cl>=TH) if (cl>=TH).any() else -1
            early=low[low<75]
            rows.append(dict(scen=i, c0=cl[0],c_min_first_1s=cl[:50].min(), first_ok_s=(first_ok+1)*.02 if first_ok>=0 else None,
               last_low_lt1p5s=(early[-1]+1)*.02 if len(early) else None, low_steps_total=len(low), low_frac=len(low)/len(cl),
               c_end=cl[-1], c_min_after_1s=cl[50:].min(),
               c_at={f"{t:.2f}":float(cl[round(t/.02)-1]) for t in (.02,.04,.1,.2,.3,.4,.5,.6,.8,1.0,1.5,2,5,15)},
               gap_min=gap.min(), gap_t0=gap[0], y_at_1=tr[49,2], t3=r.time_to_3m, failed=r.failed, up=r.upright))
        out[f"{run}/{mode}"]=rows
        cls=np.array([list(x['c_at'].values()) for x in rows])
        print(f"\n{run} {mode}: servo kp {spec.sim.servo_kp} tq {spec.sim.servo_torque_limit}")
        print("  t:      "+" ".join(f"{k:>6s}" for k in rows[0]['c_at']))
        print("  cm min: "+" ".join(f"{v*100:6.2f}" for v in cls.min(0)))
        print("  cm med: "+" ".join(f"{v*100:6.2f}" for v in np.median(cls,0)))
        print("  cm max: "+" ".join(f"{v*100:6.2f}" for v in cls.max(0)))
        fo=[x['first_ok_s'] for x in rows]; ll=[x['last_low_lt1p5s'] for x in rows]
        print("  first >=2cm s:", [None if v is None else round(float(v),2) for v in fo])
        print("  last low step before 1.5 s:", [None if v is None else round(float(v),2) for v in ll])
        print("  low frac total:", [round(x['low_frac'],3) for x in rows], "min after 1 s cm:", [round(float(x['c_min_after_1s']*100),1) for x in rows])
        print("  gapmin cm", [round(float(x['gap_min']*100),1) for x in rows][:4], "t3:", [x['t3'] for x in rows], "failed", sum(x['failed'] for x in rows), "y@1s", [round(float(x['y_at_1']),2) for x in rows][:4])
json.dump(out, open(Path(__file__).with_name("settle.json"),"w"), indent=1, default=float)
