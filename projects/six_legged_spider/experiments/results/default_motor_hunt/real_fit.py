import sys, json
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,".")
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
from hexapod.terrain import TERRAINS
spec,g=load_champion(Path("runs/noslew/legs-noslew-2"))
P=encoding_for(spec.controller,spec.symmetry).decode(g)
def run(floor,sim_cfg,label,stats=False):
    sim=HexapodSim(spec.morphology,TERRAINS[floor],sim_cfg)
    c=make_controller(spec.controller,P,sim.control_dt)
    tq=[];vel=[];cmd=[];q=[]
    def on_step(s):
        tq.append(s.data.actuator_force[s._actuators].copy()); vel.append(np.abs(s.data.qvel[s.model.jnt_dofadr[s.model.actuator_trnid[s._actuators,0]]]).copy())
        q.append(s.data.qpos[s.model.jnt_qposadr[s.model.actuator_trnid[s._actuators,0]]].copy()); cmd.append(s.data.ctrl[s._actuators].copy())
    r=sim.rollout(c,15.0,on_step=on_step,measure_legs=True,measure_lane=True)
    print(f"{label:34s} {floor:9s} 3 m {r.time_to_3m}  fwd {r.forward:.2f}  body {100*r.min_clearance:.1f} cm  legs {100*r.min_leg_gap:.1f} cm  lane {r.lane:.2f}  failed {r.failed}")
    if stats:
        tq=np.abs(np.array(tq))[50:]; vel=np.array(vel)[50:]; q=np.array(q)[50:]; cmd=np.array(cmd)[50:]
        for name,i in (("hip",slice(0,None,2)),("knee",slice(1,None,2))):
            print(f"   {name}: torque peak {tq[:,i].max():.2f} p99 {np.percentile(tq[:,i],99):.2f} median {np.median(tq[:,i]):.2f} N m; above 1.32 N m {100*(tq[:,i]>1.32).mean():.1f}% above 1.47 {100*(tq[:,i]>1.47).mean():.1f}%; speed peak {vel[:,i].max():.2f} p99 {np.percentile(vel[:,i],99):.2f} rad/s; commanded swing +-{np.percentile(np.abs(cmd[:,i]),95):.2f} rad, executed +-{np.percentile(np.abs(q[:,i]-q[:,i].mean(0)),95):.2f} rad")
base=spec.sim
run("linoleum",base,"soft motor, limit off",stats=True)
ds=json.load(open("experiments/datasheet_servo.json")); ge=json.load(open("experiments/geared_servo.json"))
keys=("servo_kp","servo_kv","servo_torque_limit","servo_armature","servo_frictionloss","max_joint_speed")
for label,d in (("datasheet servo (no gearbox)",ds),("geared servo",ge)):
    cfg=replace(base,**{k:d[k] for k in keys if k in d}); cfg=replace(cfg,max_joint_speed=5.82)
    for fl in ("linoleum","flat"): run(fl,cfg,label+" zero-shot")
cfg=replace(base,servo_torque_limit=1.32,max_joint_speed=5.82)
run("linoleum",cfg,"soft gains, 1.32 N m cap, 5.82 rad/s")
for r,fl in (("speed-datasheet-knee45-spine1","linoleum"),("speed-geared-knee45-thigh2-spine2","linoleum")):
    sp,gg=load_champion(Path("runs")/r); sim=HexapodSim(sp.morphology,TERRAINS[fl],sp.sim); pp=encoding_for(sp.controller,sp.symmetry).decode(gg)
    x=sim.rollout(make_controller(sp.controller,pp,sim.control_dt),15.0,measure_legs=True,measure_lane=True)
    print(f"{r:34s} {fl:9s} 3 m {x.time_to_3m}  body {100*x.min_clearance:.1f}  legs {100*x.min_leg_gap:.1f}  lane {x.lane:.2f} (trained for that stiff servo)")
