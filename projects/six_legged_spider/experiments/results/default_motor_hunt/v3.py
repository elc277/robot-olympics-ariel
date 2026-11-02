from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
for run in (Path(ROOT)/"runs/race24-legs-forever",Path("runs/legs-noslew-2")):
    spec,g=load_champion(run)
    sm=HexapodSim(spec.morphology,TERRAINS["flat"],spec.sim)
    ctl=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),sm.control_dt)
    Y=[]
    sm.rollout(ctl,15.,on_step=lambda s:Y.append(s.data.xpos[s.core_body][1]))
    Y=np.array(Y)
    print(run.name,{d:round(float((np.argmax(Y>=d)+1)*.02),2) for d in (1.0,2.06,2.13,2.46,3.0)},"body span y: front",None)
