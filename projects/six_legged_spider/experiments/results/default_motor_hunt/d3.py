from gl import *
from d1lib import account
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
# champion hip command over one cycle
spec,g=load_champion(Path(ROOT)/"runs/race24-legs-forever")
sm0=HexapodSim(spec.morphology,TERRAINS["flat"],spec.sim)
ctl=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),sm0.control_dt)
m=sm0.model;d=sm0.data
adr=np.array([m.jnt_qposadr[m.actuator_trnid[a,0]] for a in sm0._actuators])
tr=[]
sm0.rollout(ctl,15.0,on_step=lambda s:tr.append((d.time,*(d.ctrl[s._actuators]*s.servo_signs)[:2],*(d.qpos[adr]*s.servo_signs)[:2],*s.foot_contacts()[:1],d.xpos[s.core_body][1])))
tr=np.array(tr)
i0=int(10/.02);per=int(round(1/.8/.02))
print("champion L1: t cmd_hip cmd_knee hip knee contact")
for x in tr[i0:i0+per:4]: print(" ".join(f"{v:7.2f}" for v in x[:6]))
print("frequency ctl",getattr(ctl,'frequency',None))
sm=sim()
for f,ko,ka,kph,ks in ((.8,-.6,1.0,.25,"square"),(1.25,-.6,1.0,.25,"square"),(2,-.6,1.0,.25,"square"),(3,-.6,1.0,.25,"square"),(2,-.3,1.3,.25,"square"),(2,-.6,1.0,.5,"square"),(2,-.6,1.0,.0,"square"),(2,-.6,1.0,.75,"square")):
    account(sm,Ctl(G(f=f,knee_off=ko,knee_amp=ka,knee_phase=kph,knee_shape=ks)),label=f"f={f} ko={ko} ka={ka} kph={kph}")
