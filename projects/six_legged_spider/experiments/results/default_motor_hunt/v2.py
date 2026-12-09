from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
for run in ("runs/legs-noslew","runs/legs-noslew-2"):
    spec,g=load_champion(Path(run))
    for terr in ("flat","linoleum","carpet"):
        sm=HexapodSim(spec.morphology,TERRAINS[terr],spec.sim)
        ctl=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),sm.control_dt)
        P=Probe(sm,5.);qm=[0]
        def st(s):
            P(s);qm[0]=max(qm[0],np.abs(s.data.qvel[s._servo_dofs]).max())
        r=sm.rollout(ctl,15.,on_step=st,measure_legs=True,measure_lane=True);s=P.summary(sm)
        print(run,terr,"slew",spec.sim.max_joint_speed,"freq",getattr(ctl,'frequency',None),f"t3={r.time_to_3m} v15={r.forward/15:.3f} steady={s['v_steady']:.3f} lat={r.lateral:.2f} yaw={r.yaw:.2f} clear={100*r.min_clearance:.1f} low={r.body_too_low:.3f} gap={100*r.min_leg_gap:.1f} close={r.legs_too_close:.3f} lane={r.lane:.2f} fit={r.fitness:.2f} hip_swing={s['hip_swing']:.3f} rate={s['hip_rate']:.3f} maxqd={qm[0]:.2f} feet={s['feet_down']:.2f}",flush=True)
    r30=HexapodSim(spec.morphology,TERRAINS["flat"],spec.sim)
    ctl=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),r30.control_dt)
    r=r30.rollout(ctl,30.,measure_legs=True,measure_lane=True);print(" 30 s:",f"t3={r.time_to_3m} v={r.forward/30:.3f} clear={100*r.min_clearance:.1f} gap={100*r.min_leg_gap:.1f} lane={r.lane:.2f} fail={r.failed}")
