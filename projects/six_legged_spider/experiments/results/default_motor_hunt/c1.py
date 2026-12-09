from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
R=Path(ROOT)/"runs"
for name in ("race24-legs-forever","race24-cpg","fast-xl" ):
    p=R/name
    if not (p/"best.json").exists(): print("no",name);continue
    spec,g=load_champion(p)
    for terr,dur in (("flat",15.0),("linoleum",15.0)):
        sm=HexapodSim(spec.morphology,TERRAINS[terr],spec.sim)
        par=encoding_for(spec.controller,spec.symmetry).decode(g)
        ctl=make_controller(spec.controller,par,sm.control_dt)
        P=Probe(sm,5.0)
        cmds=[]
        class Rec:
            def __init__(s,c): s.c=c
            def reset(s): s.c.reset()
            def __call__(s,t):
                o=s.c(t); cmds.append(np.clip(o,-np.pi/2,np.pi/2)); return o
            def __getattr__(s,k): return getattr(s.c,k)
        r=sm.rollout(Rec(ctl),dur,on_step=P,measure_legs=True,measure_lane=True)
        s=P.summary(sm)
        c=np.array(cmds)
        hip=c[250:,0::2];kn=c[250:,1::2]
        # fundamental freq of executed hip
        q=np.array(P.q)[:,0]; q=q-q.mean(); sp=np.abs(np.fft.rfft(q)); fr=np.fft.rfftfreq(len(q),sm.control_dt)
        print(name,terr,spec.morphology.upper_leg_bricks,spec.morphology.spine_spacer_bricks,"ctrl",spec.controller,"steer",spec.sim.steering_gain)
        print("  t3",r.time_to_3m,"fw",round(r.forward,3),"v15",round(r.forward/dur,3),"v_steady",round(s['v_steady'],3),"lat",round(r.lateral,2),"yaw",round(r.yaw,2),"clear",round(r.min_clearance*100,1),"low",round(r.body_too_low,3),"gap",round(r.min_leg_gap*100,1),"close",round(r.legs_too_close,3),"lane",round(r.lane,2))
        print("  executed f",round(fr[sp.argmax()],3),"hip swing",round(s['hip_swing'],3),"knee swing",round(s['knee_swing'],3),"knee range",np.round(s['knee_range'],2),"hip mean",round(s['hip_mean'],2),"hip rate |dq/dt|",round(s['hip_rate'],3))
        print("  cmd hip range",hip.min().round(2),hip.max().round(2),"frac at limit",round(float((np.abs(hip)>1.5).mean()),3),"knee cmd range",kn.min().round(2),kn.max().round(2),"frac at limit",round(float((np.abs(kn)>1.5).mean()),3))
        print("  contact frac",round(s['contact_frac'],3),"feet down",round(s['feet_down'],2),"stance foot speed",round(s['stance_foot_speed'],3),"stance foot vy",round(s['stance_foot_vy'],3),"swing foot vy",None if s['swing_foot_vy'] is None else round(s['swing_foot_vy'],3),"foot z swing",round(s['foot_z_swing'],4),"z",round(s['z_mean'],3))
        if name=="race24-cpg" and terr=="flat":print("  gait",json.dumps({k:par.__dict__[k].round(2).tolist() if hasattr(par.__dict__[k],'round') else par.__dict__[k] for k in par.__dict__})[:600])
