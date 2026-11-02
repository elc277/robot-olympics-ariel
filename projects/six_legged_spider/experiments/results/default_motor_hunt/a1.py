from gl import *
sm2=HexapodSim(RACE,TERRAINS["flat"],SimConfig())
m=sm2.model; d=sm2.data
a=sm2._actuators[0]
print("forcerange",m.actuator_forcerange[a],"limited",m.actuator_forcelimited[a],"gain",m.actuator_gainprm[a][:3],"bias",m.actuator_biasprm[a][:3],"ctrlrange",m.actuator_ctrlrange[a],"dyn",m.actuator_dynprm[a][:2],m.actuator_dyntype[a])
j=m.actuator_trnid[a,0];print("jnt range",m.jnt_range[j],"limited",m.jnt_limited[j],"damp",m.dof_damping[sm2._servo_dofs[0]],"armature",m.dof_armature[sm2._servo_dofs[0]],"frictionloss",m.dof_frictionloss[sm2._servo_dofs[0]],"integrator",m.opt.integrator,"M",)
m.opt.gravity[:]=0
adr=np.array([m.jnt_qposadr[m.actuator_trnid[a,0]] for a in sm2._actuators])
mujoco.mj_resetData(m,d); d.qpos[2]=2.0
c=Ctl(G(f=.3,hip_shape="square",knee_amp=0,knee_off=0))
for s in range(1000):
    d.ctrl[sm2._actuators]=sm2.servo_signs*np.clip(c(s*.02),-np.pi/2,np.pi/2)
    mujoco.mj_step(m,d,nstep=10)
    if 400<s<600 and s%12==0: print(round(s*.02,2),"cmd",(c(s*.02))[0].round(2),"L1 hip",(d.qpos[adr[0]]*sm2.servo_signs[0]).round(3),"R1 hip",(d.qpos[adr[6]]*sm2.servo_signs[6]).round(3),"force",d.actuator_force[sm2._actuators[0]].round(3),"qvel",d.qvel[5].round(2))
# stand-still load: how high does the body sit at knee commands
sm=sim()
for ko in (-1.57,-1.2,-.9,-.6,-.3,0,.3):
    o=run(G(f=.5,hip_amp=0,knee_amp=0,knee_off=ko),probe=True)
    print("static knee cmd",ko,"knee q",round(o['knee_mean'],3),"z_mean",round(o['z_mean'],3),"clear",round(o['clear'],3),"feet",o['feet_down'])
