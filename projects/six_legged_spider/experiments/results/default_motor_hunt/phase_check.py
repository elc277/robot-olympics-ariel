import sys, statistics as st
from pathlib import Path
sys.path.insert(0,".")
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, Scenario
from hexapod.terrain import TERRAINS
rng=np.random.default_rng(31)
phases=[0.0]+[float(x) for x in rng.uniform(0,1,23)]
for run in ("noslew/legs-noslew-2","noslew/hard-noslew","noslew/sprint-noslew"):
    spec,g=load_champion(Path("runs")/run); P=encoding_for(spec.controller,spec.symmetry).decode(g)
    for floor in ("linoleum","flat","carpet"):
        sim=HexapodSim(spec.morphology,TERRAINS[floor],spec.sim)
        rs=[sim.rollout(make_controller(spec.controller,P,sim.control_dt),15.0,scenario=Scenario(phase=p),measure_legs=True,measure_lane=True) for p in phases]
        t=[r.time_to_3m for r in rs]; f=[x for x in t if x is not None]
        ok=sum(r.min_clearance>=.02 and r.min_leg_gap>=.01 and r.lane<=1.5 for r in rs)
        print(f"{run:24s} {floor:9s} nominal {t[0]}  median {round(st.median(f),2) if f else None}  range {min(f) if f else None}-{max(f) if f else None}  DNF {sum(x is None for x in t)}/24  all rules {ok}/24  widest lane {max(r.lane for r in rs):.2f}  closest {100*min(r.min_leg_gap for r in rs):.1f}  lowest {100*min(r.min_clearance for r in rs):.1f}")
