# Which joint binds? what-if probes on a private copy of the model: knee servo stiffened, hips default; hips stiffened, knees default; friction.
from gl import *
sm=HexapodSim(RACE,TERRAINS["flat"],RULES)
m=sm.model
K=sm._actuators[1::2];H=sm._actuators[0::2]
def setgain(act,kp,kv):
    m.actuator_gainprm[act,0]=kp;m.actuator_biasprm[act,1]=-kp;m.actuator_biasprm[act,2]=-kv
def go(g,dur=15.0):
    P=Probe(sm,5.0)
    r=sm.rollout(Ctl(g),dur,on_step=P,measure_legs=True,measure_lane=True);s=P.summary(sm)
    return r,s
print("A. stiff knee (kp 30 kv 2, a magic foot lift) + DEFAULT hips, square hip +-pi/2, knee square target: stance -0.9 +-0.35 (5 cm foot lift)")
setgain(K,30,2)
for f in (.4,.6,.8,1,1.25,1.5,2,2.5,3,4,5):
  best=None
  for kph in (.0,.125,.25,.375,.5,.625,.75,.875):
    g=G(f=f,hip_shape="square",knee_shape="square",knee_off=-.75,knee_amp=.35,knee_phase=kph)
    r,s=go(g)
    if best is None or r.forward>best[0].forward: best=(r,s,kph)
  r,s,kph=best
  print(f" f={f} v15={r.forward/15:.3f} v_steady={s['v_steady']:.3f} t3={r.time_to_3m} kph={kph} hip_swing={s['hip_swing']:.3f} 2f*swing={2*f*s['hip_swing']:.3f} rad/s, hip_rate={s['hip_rate']:.3f} contact={s['contact_frac']:.2f} stance foot speed={s['stance_foot_speed']:.3f} clear={100*r.min_clearance:.1f} gap={100*r.min_leg_gap:.1f} lane={r.lane:.2f} yaw={r.yaw:.2f}",flush=True)
print("B. same, hip SINE +-pi/2")
for f in (.6,.8,1,1.5,2,3):
  best=None
  for kph in (.0,.125,.25,.375,.5,.625,.75,.875):
    g=G(f=f,hip_shape="sine",knee_shape="square",knee_off=-.75,knee_amp=.35,knee_phase=kph)
    r,s=go(g)
    if best is None or r.forward>best[0].forward: best=(r,s,kph)
  r,s,kph=best
  print(f" f={f} v15={r.forward/15:.3f} v_steady={s['v_steady']:.3f} kph={kph} hip_swing={s['hip_swing']:.3f} 2f*swing={2*f*s['hip_swing']:.3f} contact={s['contact_frac']:.2f} stance foot speed={s['stance_foot_speed']:.3f} clear={100*r.min_clearance:.1f} gap={100*r.min_leg_gap:.1f}",flush=True)
print("C. stiff knees, friction what-if, f=2 and best f")
for fr in (.2,.4,.7,1.,1.5,3.):
  sm.set_friction(fr)
  for f in (1,2):
    best=None
    for kph in (.0,.125,.25,.375,.5,.625,.75,.875):
      r,s=go(G(f=f,hip_shape="square",knee_shape="square",knee_off=-.75,knee_amp=.35,knee_phase=kph))
      if best is None or r.forward>best[0].forward: best=(r,s,kph)
    r,s,kph=best
    print(f" friction={fr} f={f} v15={r.forward/15:.3f} v_steady={s['v_steady']:.3f} stance foot speed={s['stance_foot_speed']:.3f} hip_swing={s['hip_swing']:.3f}",flush=True)
sm.set_friction(1.0)
print("D. stiff hips (kp 30 kv 2, slew 5.8) + DEFAULT knees, square knee search")
setgain(K,1,1);setgain(H,30,2)
for f in (.4,.8,1.25,2,3):
  best=None
  for ka,ko in ((1.5,-.3),(1.0,-.6),(1.8,.0)):
   for kph in (.0,.25,.5,.75):
    for ha in (.2,.4):
     g=G(f=f,hip_shape="sine",hip_amp=ha,knee_shape="square",knee_off=ko,knee_amp=ka,knee_phase=kph)
     r,s=go(g)
     if best is None or r.forward>best[0].forward: best=(r,s,kph,ka,ko,ha)
  r,s,kph,ka,ko,ha=best
  print(f" f={f} v15={r.forward/15:.3f} hip amp {ha} ka={ka} ko={ko} kph={kph} contact={s['contact_frac']:.2f} foot z swing={s['foot_z_swing']:.3f} clear={100*r.min_clearance:.1f}",flush=True)
setgain(H,1,1)
