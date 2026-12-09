import sys, statistics as st, os
from pathlib import Path
sys.path.insert(0,"."); sys.path.insert(0,"experiments")
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, NOMINAL
from hexapod.terrain import TERRAINS
import heldout
scen=heldout.race_scenarios()
RUNS=['race-clean-legs-forever', 'race-clean-cpg-24-forever', 'race-clean-cpg-short-forever', 'race-ds-legs-forever']
print(f"{'run':30s} {'flat':>5s} {'lino':>5s} {'race':>5s} {'med':>5s} {'worst':>5s} {'DNF':>3s} {'legs<1':>6s} {'body<2':>6s} {'clean':>5s} {'over':>5s} {'deep':>5s} {'low':>5s} {'lane@3m med':>11s} {'max':>5s} {'>1.5':>4s}")
for run in RUNS:
    spec,g=load_champion(Path("runs")/run); P=encoding_for(spec.controller,spec.symmetry).decode(g)
    def roll(floor,s=NOMINAL):
        sim=HexapodSim(spec.morphology,TERRAINS[floor],spec.sim); rec=[]; left=np.array([-1.0,0.0]); org=np.zeros(2)
        def on(m): rec.append((m.data.time,m.leg_gap(),m.body_clearance(),2*m._lateral_extent(org,left)))
        r=sim.rollout(make_controller(spec.controller,P,sim.control_dt),15.0,scenario=s,on_step=on,measure_legs=True,measure_lane=True)
        return r,np.array(rec)
    f,_=roll("flat"); l,_=roll("linoleum"); n,_=roll("race")
    out=[roll("race",s) for s in scen]; t=[r.time_to_3m for r,_ in out]; ok=[x for x in t if x is not None]
    L=B=C=0; H=[];dp=9;lo=9;lanes=[]
    for (r,a),tt in zip(out,t):
        w=a[a[:,0]<=(tt or 15.0)]; leg=w[:,1]; cl=w[w[:,0]>=0.26,2]
        bl=(leg<.01).any(); bb=(cl<.02).any(); L+=bl;B+=bb;C+=not(bl or bb)
        H.append(int(((leg[1:]<0)&(leg[:-1]>=0)).sum()+(leg[0]<0))); dp=min(dp,leg.min()); lo=min(lo,cl.min()); lanes.append(w[:,3].max())
    fm=lambda x:"DNF" if x is None else f"{x:.2f}"
    print(f"{run:30s} {fm(f.time_to_3m):>5s} {fm(l.time_to_3m):>5s} {fm(n.time_to_3m):>5s} {st.median(ok):5.2f} {max(ok):5.2f} {sum(x is None for x in t):3d} {L:6d} {B:6d} {C:5d} {np.median(H):5.1f} {100*dp:5.1f} {100*lo:5.1f} {np.median(lanes):11.2f} {max(lanes):5.2f} {sum(x>1.5 for x in lanes):4d}")
