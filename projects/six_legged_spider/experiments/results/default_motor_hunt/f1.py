# slew limit on/off, same gaits; champion zero-shot; open-loop square. Also ARIEL stock filter (10 Hz, alpha .5)
from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
class Stock:
    """ARIEL Controller semantics in front of the sim's loop: 10 Hz tick, ctrl=.5 old+.5 output"""
    def __init__(s,c): s.c=c;s.old=np.zeros(12);s.last=-1
    def reset(s): s.c.reset();s.old=np.zeros(12);s.last=-1
    def __call__(s,t):
        k=int(round(t/.02))
        if k%5==0: s.old=.5*s.old+.5*np.clip(s.c(t),-np.pi/2,np.pi/2)
        return s.old
    def __getattr__(s,n): return getattr(s.c,n)
NS=replace(RULES,max_joint_speed=None)
print("open-loop tripod, square hip +-pi/2, slew vs noslew: best knee of 3x4x2")
for f in (.65,.8,1,1.25,1.5,2,3):
  for name,sc in (("slew",RULES),("noslew",NS)):
    best=None
    for ko,ka in ((-.6,1.0),(-.3,1.3)):
      for kp in (0,.125,.25,.375,.5,.625,.75,.875):
        for ks in ("square",):
          o=run(G(f=f,knee_off=ko,knee_amp=ka,knee_phase=kp,knee_shape=ks),sc=sc)
          if best is None or o['fw']>best[0]['fw']: best=(o,ko,ka,kp,ks)
    o,ko,ka,kp,ks=best
    print(f,name,"v15 %.3f t3 %s clear %.1f gap %.1f lane %.2f"%(o['fw']/15,o['t3'],100*o['clear'],100*o['gap'],o['lane']),ko,ka,kp,ks,flush=True)
