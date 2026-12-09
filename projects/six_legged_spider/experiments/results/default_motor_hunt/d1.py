from gl import *
from pathlib import Path
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
def account(sm,ctl,dur=15.0,t0=5.0,label=""):
    m=sm.model;d=sm.data
    adr=np.array([m.jnt_qposadr[m.actuator_trnid[a,0]] for a in sm._actuators])
    rec=[]
    def st(s):
        t=d.time
        if t<t0: return
        contact=s.foot_contacts()
        # contact-point slip: velocity of foot geom body at contact approximated by geom centre
        rec.append(dict(q=d.qpos[adr]*s.servo_signs,qd=d.qvel[s._servo_dofs]*s.servo_signs,tau=d.actuator_force[s._actuators]*s.servo_signs,cmd=d.ctrl[s._actuators]*s.servo_signs,c=contact.copy(),ft=d.geom_xpos[s._feet].copy(),core=d.xpos[s.core_body].copy(),F=s.foot_forces()))
    r=sm.rollout(ctl,dur,on_step=st,measure_legs=True,measure_lane=True)
    q=np.array([x['q'] for x in rec]);qd=np.array([x['qd'] for x in rec]);tau=np.array([x['tau'] for x in rec]);c=np.array([x['c'] for x in rec]);cmd=np.array([x['cmd'] for x in rec]);ft=np.array([x['ft'] for x in rec]);core=np.array([x['core'] for x in rec]);F=np.array([x['F'] for x in rec])
    h=q[:,0::2];hd=qd[:,0::2];ht=tau[:,0::2];hc=cmd[:,0::2];kt=tau[:,1::2];k=q[:,1::2];kc=cmd[:,1::2]
    dt=sm.control_dt
    v=np.gradient(ft[:,:,:2],dt,axis=0)
    vb=np.gradient(core[:,:2],dt,axis=0)
    # stance: foot loaded (normal force > 1 N)
    S=F>1.0
    print(label,"t3",r.time_to_3m,"v",round(r.forward/dur,3),"clear",round(r.min_clearance*100,1),"gap",round(r.min_leg_gap*100,1))
    print("  stance frac %.3f loaded feet avg %.2f, total normal force %.1f N (peak %.1f)"%(S.mean(),S.sum(1).mean(),F.sum(1).mean(),F.sum(1).max()))
    print("  hip rate: stance |qd| %.3f swing |qd| %.3f ; hip error |cmd-q| stance %.3f swing %.3f; hip torque (toward stance dir) stance %.3f swing %.3f N m"%(np.abs(hd[S]).mean(),np.abs(hd[~S]).mean(),np.abs(hc-h)[S].mean(),np.abs(hc-h)[~S].mean(),np.abs(ht)[S].mean(),np.abs(ht)[~S].mean()))
    print("  hip mean qd sign: stance %.3f swing %.3f  (stance should be negative)"%(hd[S].mean(),hd[~S].mean()))
    print("  knee torque stance %.3f swing %.3f; knee q stance %.3f swing %.3f; knee cmd stance %.3f swing %.3f"%(kt[S].mean(),kt[~S].mean(),k[S].mean(),k[~S].mean(),kc[S].mean(),kc[~S].mean()))
    print("  foot speed in stance: |vx| %.3f |vy| %.3f mean vy %.3f ; body vy %.3f (std %.3f) vx std %.3f"%(np.abs(v[:,:,0])[S].mean(),np.abs(v[:,:,1])[S].mean(),v[:,:,1][S].mean(),vb[:,1].mean(),vb[:,1].std(),vb[:,0].std()))
    print("  power: hip servo out in stance %.3f W, swing %.3f W per leg; damping fraction: mean(qd^2) stance %.3f swing %.3f"%((ht*hd)[S].mean(),(ht*hd)[~S].mean(),(hd**2)[S].mean(),(hd**2)[~S].mean()))
    print("  per row hip swing",np.round([(h[:,i].max()-h[:,i].min()) for i in range(3)],3),"hip mean",np.round(h[:,:3].mean(0),2),"knee mean",np.round(k[:,:3].mean(0),2),"z",core[:,2].mean().round(3))
    return r
R=Path(ROOT)/"runs"
spec,g=load_champion(R/"race24-legs-forever")
sm=HexapodSim(spec.morphology,TERRAINS["flat"],spec.sim)
ctl=make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),sm.control_dt)
account(sm,ctl,label="race24-legs-forever flat")
sm2=HexapodSim(spec.morphology,TERRAINS["linoleum"],spec.sim)
account(sm2,make_controller(spec.controller,encoding_for(spec.controller,spec.symmetry).decode(g),sm.control_dt),label="same on linoleum")
for f in (.8,1.5,3):
    account(sim(),Ctl(G(f=f,knee_off=-1.2,knee_amp=.5,knee_phase=.25,knee_shape="square")),label=f"open tripod square f={f}")
