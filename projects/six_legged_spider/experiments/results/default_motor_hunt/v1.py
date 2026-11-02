import sys
from cma2 import *
NS=replace(RULES,max_joint_speed=None)
def verify(name):
    r=json.load(open(f"cma_{name}.json")); gait=r['gait']
    print("==",name,{k:round(v,3) for k,v in gait.items()})
    for label,sc,terr in (("noslew flat",NS,"flat"),("noslew linoleum",NS,"linoleum"),("noslew carpet",NS,"carpet"),("slew5.82 flat",RULES,"flat"),("slew12 flat",replace(RULES,max_joint_speed=12.),"flat"),("slew8 flat",replace(RULES,max_joint_speed=8.),"flat")):
        sm=HexapodSim(RACE,TERRAINS[terr],sc)
        m=sm.model;d=sm.data
        qmax=[0,0];P=Probe(sm,5.)
        def st(s):
            P(s)
            v=np.abs(d.qvel[s._servo_dofs]);qmax[0]=max(qmax[0],v[0::2].max());qmax[1]=max(qmax[1],v[1::2].max())
        rr=sm.rollout(C2(gait),15.,on_step=st,measure_legs=True,measure_lane=True);s=P.summary(sm)
        print(f" {label}: t3={rr.time_to_3m} v15={rr.forward/15:.3f} steady={s['v_steady']:.3f} lat={rr.lateral:.2f} yaw={rr.yaw:.2f} clear={100*rr.min_clearance:.1f}cm low={rr.body_too_low:.3f} gap={100*rr.min_leg_gap:.1f}cm close={rr.legs_too_close:.3f} lane={rr.lane:.2f} fit={rr.fitness:.2f} | hip_swing={s['hip_swing']:.3f} knee_swing={s['knee_swing']:.3f} hip_rate={s['hip_rate']:.3f} v/hiprate={s['v_steady']/max(s['hip_rate'],1e-6):.3f} maxqd hip={qmax[0]:.2f} knee={qmax[1]:.2f} feet={s['feet_down']:.2f} stance_foot_speed={s['stance_foot_speed']:.3f} stance_vy={s['stance_foot_vy']:.3f} swing_vy={s['swing_foot_vy']:.3f} z={s['z_mean']:.3f}",flush=True)
    class Stock:
        def __init__(s,c): s.c=c;s.old=np.zeros(12)
        def reset(s): s.c.reset();s.old=np.zeros(12)
        def __call__(s,t):
            if int(round(t/.02))%5==0: s.old=.5*s.old+.5*np.clip(s.c(t),-np.pi/2,np.pi/2)
            return s.old
    sm=HexapodSim(RACE,TERRAINS["flat"],NS)
    rr=sm.rollout(Stock(C2(gait)),15.,measure_legs=True,measure_lane=True)
    print(f" ARIEL stock filter 10 Hz alpha .5, no slew: t3={rr.time_to_3m} v15={rr.forward/15:.3f} clear={100*rr.min_clearance:.1f} gap={100*rr.min_leg_gap:.1f} lane={rr.lane:.2f}")
    # 3 m crossing from a start with ramp? first seconds
    rr=sm.rollout(C2(gait),30.,measure_legs=True,measure_lane=True)
    print(f" 30 s rollout: t3={rr.time_to_3m} v30={rr.forward/30:.3f} lat={rr.lateral:.2f} yaw={rr.yaw:.2f} clear={100*rr.min_clearance:.1f} gap={100*rr.min_leg_gap:.1f} lane={rr.lane:.2f} failed={rr.failed}")
    a=sm.rollout(C2(gait),15.); b=sm.rollout(C2(gait),15.)
    print(" repeat identical:",a.forward==b.forward,a.forward)
for n in sys.argv[1:]: verify(n)
