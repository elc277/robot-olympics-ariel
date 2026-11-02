from gl import *
import time
sm=sim()
m=sm.model
print("mass total",m.body_mass.sum(), "core",m.body_mass[sm.core_body], "weight N",m.body_mass.sum()*9.81, "nbody",m.nbody)
for n in ("L1_hip_stator","L1_hip_rotor") :
    try: print(n, m.body(ROBOT_PREFIX+n).mass)
    except Exception as e: print(e)
mujoco.mj_resetData(m,sm.data);mujoco.mj_forward(m,sm.data)
# levers at zero pose
d=sm.data
foot=d.geom_xpos[sm._feet]
hipj=[m.joint(f"{ROBOT_PREFIX}{l}_hip_servo").id for l in LEG_NAMES];kneej=[m.joint(f"{ROBOT_PREFIX}{l}_knee_servo").id for l in LEG_NAMES]
for i,l in enumerate(LEG_NAMES):
    hp=d.xanchor[hipj[i]];ka=d.xanchor[kneej[i]]
    print(l,"hip anchor",hp.round(3),"knee anchor",ka.round(3),"knee axis",d.xaxis[kneej[i]].round(2),"foot",foot[i].round(3),"lever hip->foot xy",round(float(np.linalg.norm((foot[i]-hp)[:2])),3),"knee->foot",round(float(np.linalg.norm((foot[i]-ka))),3))
print("spawn core z",d.xpos[sm.core_body])
t=time.time(); o=run(G(),probe=True); print("time",time.time()-t); print(o)
t=time.time(); sm.rollout(Ctl(G()),15.0); print("bare rollout",time.time()-t)
# inertia: free-air response. gravity 0, body lifted, mirrored command so body stays put
m2=m; g0=m.opt.gravity.copy(); 
sm2=HexapodSim(RACE,TERRAINS["flat"],SimConfig())
m2=sm2.model; m2.opt.gravity[:]=0; d2=sm2.data
mujoco.mj_resetData(m2,d2); d2.qpos[2]=2.0
adr=np.array([m2.jnt_qposadr[m2.actuator_trnid[a,0]] for a in sm2._actuators]);vad=sm2._servo_dofs
print("free-air step: hips +1 rad command from 0, knees 0 (body floats, g=0, all legs in mirror)")
cmd=np.zeros(12);cmd[0::2]=1.0
d2.ctrl[sm2._actuators]=sm2.servo_signs*cmd
ts=[];
for k in range(1500):
    mujoco.mj_step(m2,d2)
    if (k+1)%250==0: print(" t",round((k+1)*.002,2),"hip",(d2.qpos[adr]*sm2.servo_signs)[0::2].round(3)[:3],"rate",(d2.qvel[vad]*sm2.servo_signs)[0::2].round(3)[:3],"core z yaw", d2.qpos[3:7].round(3))
for shape,fs in (("square",(0.3,.5,1,2,4)),("sine",(0.3,.5,1,2,4))):
  for f in fs:
    mujoco.mj_resetData(m2,d2); d2.qpos[2]=2.0
    # tripod phases, knees held at 0
    c=Ctl(G(f=f,hip_shape=shape,knee_amp=0,knee_off=0))
    Q=[]
    N=int(max(12,8/f)/.02)
    for s in range(N):
        d2.ctrl[sm2._actuators]=sm2.servo_signs*np.clip(c(s*.02),-np.pi/2,np.pi/2)
        mujoco.mj_step(m2,d2,nstep=10)
        if s>N/2: Q.append(d2.qpos[adr]*sm2.servo_signs)
    Q=np.array(Q)[:,0::2]; sw=(Q.max(0)-Q.min(0)).mean()
    print(f"free-air {shape} +-pi/2 f={f}: executed hip swing {sw:.3f} rad, mean rate 2*swing*f={2*sw*f:.3f} rad/s, theory square 2pi f tanh(1/4f)={2*np.pi*f*np.tanh(1/(4*f)):.3f}, sine {2*f*2*(np.pi/2)/np.sqrt(1+(2*np.pi*f)**2):.3f}")
