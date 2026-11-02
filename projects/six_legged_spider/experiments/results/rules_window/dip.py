"""When does the spawn dip end? First contiguous too-low stretch of each gait on 13 race courses (read-only)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
from heldout import race_scenarios
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import on_own_sections
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
scen=[Scenario(),*race_scenarios()]
out={}
for run in ["race-ds-legs-forever","race-cpg-24-forever","race-cpg-short-forever","race-legs-forever","lab-legs-forever","fast-l-robust"]:
    spec,genome=load_champion(ROOT/"runs"/run)
    terrain=terrain_for(spec,"race") if not any(t.name=="race" for t in spec.terrains) else spec.terrain("race")
    params=encoding_for(spec.controller,spec.symmetry).decode(genome)
    rows=[]
    for s in scen:
        sim=HexapodSim(spec.morphology,terrain,spec.sim); tr=[]
        def on(x): tr.append(x.body_clearance())
        r=sim.rollout(make_controller(spec.controller,params,sim.control_dt),15.0,on_step=on,scenario=on_own_sections(s,terrain))
        c=np.array(tr)
        low=c<0.02
        # first stretch that starts in the first 0.3 s
        first=np.argmax(low) if low.any() else None
        end=None
        if first is not None and first<15:
            end=first
            while end<len(c) and low[end]: end+=1
        rows.append((None if first is None or end is None else (first+1)*.02, None if end is None else end*.02, float(c[:15].min()), [round(float(v)*100,1) for v in c[:30:2]]))
    ends=[r[1] for r in rows]
    print(run,"first dip starts",[None if r[0] is None else round(r[0],2) for r in rows])
    print(run,"first dip ends  ",[None if e is None else round(e,2) for e in ends])
    print("   nominal clearance cm each 0.04 s:",rows[0][3])
    out[run]=rows
json.dump(out,open(Path(__file__).with_name("dip.json"),"w"))
