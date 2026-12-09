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
def adr(s): return s.model.jnt_qposadr[s.model.actuator_trnid[s._actuators,0]]
for floor in ("linoleum","flat"):
    sim=HexapodSim(spec.morphology,TERRAINS[floor],spec.sim)
    rec=[]
    res0=sim.rollout(make_controller(spec.controller,P,sim.control_dt),30.0,on_step=lambda s: rec.append(s.data.qpos[adr(s)].copy()))
    rec=np.array(rec); signs=sim.servo_signs; dt=sim.control_dt
    print(floor,"soft original: 3 m",res0.time_to_3m,"steps",len(rec),"joint path peak hip",round(np.abs(rec[:,::2]).max(),2),"knee",round(np.abs(rec[:,1::2]).max(),2))
    class Replay:
        def __init__(self,lead=0.0): self.lead=lead
        def reset(self): pass
        def __call__(self,t):
            i=min(len(rec)-1,int(round((t+self.lead)/dt)))
            return signs*rec[i]
    ds=json.load(open("experiments/datasheet_servo.json")); ge=json.load(open("experiments/geared_servo.json"))
    keys=("servo_kp","servo_kv","servo_torque_limit","servo_armature","servo_frictionloss")
    for label,d,extra in (("datasheet 1.32 N m",ds,{}),("geared 1.32 N m",ge,{}),("geared 1.0 N m",ge,{"servo_torque_limit":1.0}),("geared 0.8 N m",ge,{"servo_torque_limit":0.8})):
        cfg=replace(spec.sim,**{**{k:d[k] for k in keys if k in d},**extra},max_joint_speed=5.82)
        for lead in (0.0,):
            s=HexapodSim(spec.morphology,TERRAINS[floor],cfg)
            r=s.rollout(Replay(lead),15.0,measure_legs=True,measure_lane=True)
            print(f"  joint path on {label:18s} lead {int(lead*1000):3d} ms: 3 m {r.time_to_3m}  fwd {r.forward:.2f}  body {100*r.min_clearance:.1f}  legs {100*r.min_leg_gap:.1f}  lane {r.lane:.2f}")
