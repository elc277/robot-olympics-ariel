"""Settle under the run's own randomised validation scenarios (servo, payload, delay), not only the held-out course draws. Read-only."""
import json, sys, multiprocessing as mp
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
class Fixed:
    def __init__(self, t): self.t=np.asarray(t,float).ravel()
    def reset(self): pass
    def __call__(self,t): return self.t
def job(a):
    from hexapod.controller import encoding_for, make_controller
    from hexapod.evolve import EvalSpec
    from hexapod.replay import bumped
    from hexapod.simulation import HexapodSim, Scenario
    run, mode, rspec, g, sd, i = a
    spec = EvalSpec.from_dict(rspec)
    s = Scenario.from_dict(sd)
    t = spec.terrain("race")
    cfg = replace(spec.sim, rules_until_m=3.0, rules_penalty=4.0)
    if mode != "gait": cfg = replace(cfg, steering_gain=0.0, soft_start=0.0)
    sim = HexapodSim(spec.morphology, bumped(t, s), cfg)
    tr=[]
    def on(x): tr.append(x.body_clearance())
    c = make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(np.asarray(g)), sim.control_dt) if mode=="gait" else Fixed(np.tile([0.0,float(mode)],6))
    r = sim.rollout(c, 15.0, on_step=on, scenario=s)
    cl=np.array(tr); low=cl<0.02
    # state index k = time (k+1)*dt; first stretch that starts in the first 0.3 s
    first=int(np.argmax(low)) if low.any() else None
    end=None
    if first is not None and first<15:
        end=first
        while end<len(cl) and low[end]: end+=1
    return dict(run=run,mode=mode,i=i,servo=s.servo_scale,pay=s.extra_payload,delay=s.extra_delay,phase=s.phase,
        last_low=None if end is None else end*.02, wb=r.window_body_too_low, wmin=r.window_min_clearance, flagged=r.window_body_too_low>0,
        st0=float(cl[11]), low11=bool(low[11]), low12=bool(low[12]), t3=r.time_to_3m, n=round(r.window_seconds/.02),
        low_times=[round((k+1)*.02,2) for k in np.where(low[12:round(r.window_seconds/.02)])[0]+12][:40], fit=r.fitness, failed=r.failed)
def main():
    jobs=[]
    for run in ["race-ds-legs-forever","race-cpg-24-forever","race-cpg-short-forever"]:
        rec=json.loads((ROOT/"runs"/run/"best.json").read_text())
        sc=rec["validation_scenarios"]
        modes=["gait","-0.2","-0.4","-0.6"]
        for m in modes:
            for i,s in enumerate(sc):
                jobs.append((run,m,rec["spec"],rec["genome"],s,i))
    with mp.get_context("spawn").Pool(4) as p:
        rows=p.map(job,jobs,chunksize=1)
    json.dump(rows,open(Path(__file__).with_name("settle_rand.json"),"w"),default=float)
    for run in dict.fromkeys(r["run"] for r in rows):
        for m in dict.fromkeys(r["mode"] for r in rows):
            sel=[r for r in rows if r["run"]==run and r["mode"]==m]
            print(run,m,"n",len(sel),"servo",round(min(r["servo"] for r in sel),2),round(max(r["servo"] for r in sel),2),"payload max",round(max(r["pay"] for r in sel),3),"delay max",round(max(r["delay"] for r in sel),3))
            print("   last low state of first dip s:",[r["last_low"] for r in sel])
            print("   flagged:",sum(r["flagged"] for r in sel),"window body frac",[round(r["wb"],3) for r in sel],"lowest cm",[None if r["wmin"] is None else round(r["wmin"]*100,1) for r in sel])
if __name__=="__main__": main()
