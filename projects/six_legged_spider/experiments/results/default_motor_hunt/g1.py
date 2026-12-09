from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
class Stock:
    def __init__(s,c): s.c=c;s.old=np.zeros(12)
    def reset(s): s.c.reset();s.old=np.zeros(12)
    def __call__(s,t):
        if int(round(t/.02))%5==0: s.old=.5*s.old+.5*np.clip(s.c(t),-np.pi/2,np.pi/2)
        return s.old
NS=replace(RULES,max_joint_speed=None)
H=G(f=1.0,knee_off=-.6,knee_amp=1.0,knee_phase=0.0,knee_shape="square")
print("--- friction sweep: champion (slew) and hand gait (no slew); does friction waste speed?")
spec,g=load_champion(Path(ROOT)/"runs/race24-legs-forever")
smc=HexapodSim(spec.morphology,TERRAINS["flat"],spec.sim)
smh=HexapodSim(RACE,TERRAINS["flat"],NS)
for mu in (.2,.3,.4,.6,.8,1.,1.5,2.):
    smc.set_friction(mu);smh.set_friction(mu)
    c=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),smc.control_dt)
    P=Probe(smc,5.);r=smc.rollout(c,15.,on_step=P,measure_legs=True);s=P.summary(smc)
    P2=Probe(smh,5.);r2=smh.rollout(Ctl(H),15.,on_step=P2,measure_legs=True);s2=P2.summary(smh)
    print(f"mu={mu} champion t3={r.time_to_3m} steady={s['v_steady']:.3f} swing={s['hip_swing']:.3f} hiprate={s['hip_rate']:.3f} stance_foot_vy={s['stance_foot_vy']:.3f} feet={s['feet_down']:.2f} | hand t3={r2.time_to_3m} steady={s2['v_steady']:.3f} swing={s2['hip_swing']:.3f} hiprate={s2['hip_rate']:.3f} stance_foot_vy={s2['stance_foot_vy']:.3f} feet={s2['feet_down']:.2f}",flush=True)
smc.set_friction(1.);smh.set_friction(1.)
print("--- ARIEL stock Controller filter (10 Hz, alpha .5) no slew vs our 50 Hz no slew, hand tripod")
for f in (.65,.8,1,1.25,1.5):
    best=None
    for kp in np.arange(8)/8:
      for ko,ka in ((-.6,1.0),(-.3,1.3)):
        gg=G(f=f,knee_off=ko,knee_amp=ka,knee_phase=float(kp),knee_shape="square")
        o=run(gg,sc=NS,ctl=Stock(Ctl(gg)))
        if best is None or o['fw']>best[0]['fw']: best=(o,kp,ko,ka)
    o,kp,ko,ka=best;print(f"f={f} stock-filter v15={o['fw']/15:.3f} t3={o['t3']} clear={100*o['clear']:.1f} gap={100*o['gap']:.1f} lane={o['lane']:.2f} kp={kp} ko={ko} ka={ka}",flush=True)
print("--- hand tripod no slew on other bodies / knee mounts (best of knee grid)")
for name,cfg in (("race 2t 2s k45",RACE),("3t 2s k45",replace(RACE,upper_leg_bricks=3)),("3t 3s k45",replace(RACE,upper_leg_bricks=3,spine_spacer_bricks=3)),("4t 4s k45",replace(RACE,upper_leg_bricks=4,spine_spacer_bricks=4)),("2t 2s k-45",replace(RACE,knee_rotation_deg=-45)),("2t 2s k90",replace(RACE,knee_rotation_deg=90)),("2t 2s low2",replace(RACE,lower_leg_bricks=2))):
    for sname,sc in (("noslew",NS),("slew",RULES)):
        try:
          best=None
          for f in (.65,.8,1.,1.25):
           for kp in np.arange(8)/8:
            for ko,ka in ((-.6,1.0),(-.3,1.3),(-.9,1.0)):
              gg=G(f=f,knee_off=ko,knee_amp=ka,knee_phase=float(kp),knee_shape="square")
              o=run(gg,cfg=cfg,sc=sc)
              if best is None or o['fw']>best[0]['fw']: best=(o,f,kp,ko,ka)
          o,f,kp,ko,ka=best;print(f"{name} {sname}: v15={o['fw']/15:.3f} t3={o['t3']} clear={100*o['clear']:.1f} gap={100*o['gap']:.1f} lane={o['lane']:.2f} f={f} kp={kp} ko={ko} ka={ka}",flush=True)
        except Exception as e: print(name,"ERR",e)
