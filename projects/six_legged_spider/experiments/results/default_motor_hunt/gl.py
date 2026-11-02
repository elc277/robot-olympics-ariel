"""Open-loop gait lab (scratch): direct joint commands on the race body, default motor."""
import os, sys, math, json, time
os.environ.setdefault("PYTHONDONTWRITEBYTECODE","1")
sys.dont_write_bytecode=True
ROOT="/Users/user/Desktop/Research Robotics"
sys.path.insert(0,ROOT)
import numpy as np, mujoco
from dataclasses import dataclass, field, asdict, replace
from hexapod.morphology import HexapodConfig, LEG_NAMES, joint_names
from hexapod.simulation import HexapodSim, SimConfig, ROBOT_PREFIX
from hexapod.terrain import TERRAINS

RACE=HexapodConfig(upper_leg_bricks=2,lower_leg_bricks=1,hip_rotation_deg=0,knee_rotation_deg=45,spine_spacer_bricks=2)
RULES=SimConfig(min_body_clearance=0.02,min_leg_gap=0.01,leg_gap_from_start=True)   # same as race24-legs-forever config.json (kp=kv=1, 50 Hz, slew 5.82)
GROUPS={ # phase (fraction of a cycle) per leg L1 L2 L3 R1 R2 R3
 "tripod":(0,.5,0,.5,0,.5),
 "ripple":(0,1/3,2/3,.5,5/6,1/6),
 "wave":(0,1/6,2/6,.5,4/6,5/6),
 "tetrapod":(0,1/3,2/3,1/3,2/3,0),
 "bound":(0,0,0,.5,.5,.5),   # side vs side
 "gallop":(0,.5,0,0,.5,0),   # rows: outer rows vs middle row, L=R
 "pronk":(0,0,0,0,0,0),
 "rowwave":(0,1/3,2/3,0,1/3,2/3),
}
def wave(phi,shape,sharp=8.0,duty=.5):
    """phi in cycles. +1 at phi=0 ... stance is the falling half (hip goes forward->back)."""
    phi=np.mod(phi,1.0)
    # warp so that the stance half [0,.5) takes duty of the cycle
    w=np.where(phi<duty,phi/(2*duty),.5+(phi-duty)/(2*(1-duty)))
    if shape=="sine": return np.cos(2*np.pi*w)
    if shape=="square": return np.sign(np.cos(2*np.pi*w))+(np.cos(2*np.pi*w)==0)
    if shape=="tanh": return np.tanh(sharp*np.cos(2*np.pi*w))/np.tanh(sharp)
    if shape=="saw":  # slow fall in stance, instant reset in swing (or reverse via duty)
        return 1-2*np.mod(phi,1.0)
    if shape=="waw":
        return -1+2*np.mod(phi,1.0)
    raise ValueError(shape)
@dataclass
class G:
    f:float=1.0; group:str="tripod"; hip_shape:str="square"; hip_amp:float=np.pi/2; hip_off:float=0.0; hip_duty:float=.5
    knee_shape:str="sine"; knee_amp:float=.5; knee_off:float=-.9; knee_phase:float=.25; sharp:float=8.0
    # per-row offsets
    hip_off_row:tuple=(0.,0.,0.); knee_off_row:tuple=(0.,0.,0.); hip_scale_row:tuple=(1.,1.,1.); knee_scale_row:tuple=(1.,1.,1.)
    phase_row:tuple=(0.,0.,0.); knee_phase_row:tuple=(0.,0.,0.)
    ramp:float=0.0
    def d(self): return asdict(self)
class Ctl:
    def __init__(s,g):
        s.g=g; s.ph=np.array(GROUPS[g.group])+np.tile(g.phase_row,2)
        s.hoff=g.hip_off+np.tile(g.hip_off_row,2); s.koff=g.knee_off+np.tile(g.knee_off_row,2)
        s.hamp=g.hip_amp*np.tile(g.hip_scale_row,2); s.kamp=g.knee_amp*np.tile(g.knee_scale_row,2)
        s.kph=g.knee_phase+np.tile(g.knee_phase_row,2)
    def reset(s): pass
    def __call__(s,t):
        g=s.g; phi=g.f*t+s.ph
        h=s.hoff+s.hamp*wave(phi,g.hip_shape,g.sharp,g.hip_duty)
        k=s.koff+s.kamp*wave(phi+s.kph,g.knee_shape,g.sharp)
        o=np.zeros(12); o[0::2]=h; o[1::2]=k
        if g.ramp and t<g.ramp:
            o=np.array([0.0]*12)+(o)*(t/g.ramp)
        return o
_S={}
def sim(cfg=None,terr="flat",sc=None):
    cfg=cfg or RACE; sc=sc or RULES
    k=(cfg,terr,sc)
    if k not in _S: _S[k]=HexapodSim(cfg,TERRAINS[terr],sc)
    return _S[k]
class Probe:
    """per control step: joint angles, foot state; summarised after t0"""
    def __init__(s,sm,t0=5.0):
        s.sm=sm; s.t0=t0; s.n=0; m=sm.model
        s.qadr=np.array([m.jnt_qposadr[m.actuator_trnid[a,0]] for a in sm._actuators])
        s.q=[];s.feet=[];s.con=[];s.y=[];s.z=[];s.xc=[]
    def __call__(s,sm):
        s.n+=1
        t=s.n*sm.control_dt
        d=sm.data
        s.y.append(d.xpos[sm.core_body].copy())
        if t<s.t0: return
        s.q.append(d.qpos[s.qadr]*sm.servo_signs)
        s.feet.append(d.geom_xpos[sm._feet].copy()); s.con.append(sm.foot_contacts())
    def summary(s,sm):
        if len(s.q)<10: return {}
        q=np.array(s.q);ft=np.array(s.feet);con=np.array(s.con);y=np.array(s.y)
        dt=sm.control_dt
        hip=q[:,0::2];knee=q[:,1::2]
        v=np.diff(ft[:,:,:2],axis=0)/dt   # foot velocity in world (geom centre, not contact point)
        vf=v[:,:,1]  # along +y
        c=con[:-1]
        speed=np.linalg.norm(v,axis=2)
        out=dict(
          hip_swing=float(np.mean(hip.max(0)-hip.min(0))),knee_swing=float(np.mean(knee.max(0)-knee.min(0))),
          hip_mean=float(hip.mean()),knee_mean=float(knee.mean()),hip_rate=float(np.mean(np.abs(np.diff(hip,axis=0)))/dt),
          knee_range=(float(knee.min()),float(knee.max())),
          contact_frac=float(con.mean()),
          stance_foot_speed=float(speed[c].mean()) if c.any() else None,  # 0 = no slip
          stance_foot_vy=float(vf[c].mean()) if c.any() else None,
          swing_foot_vy=float(vf[~c].mean()) if (~c).any() else None,
          feet_down=float(con.sum(1).mean()),
          z_mean=float(y[int(s.t0/dt):,2].mean()),
          v_steady=float((y[-1,1]-y[int(s.t0/dt),1])/((len(y)-1-int(s.t0/dt))*dt)),
          foot_z_swing=float(np.mean(ft[:,:,2].max(0)-ft[:,:,2].min(0))),
        )
        return out
def run(g,cfg=None,terr="flat",dur=15.0,sc=None,probe=False,t0=5.0,ctl=None):
    sm=sim(cfg,terr,sc)
    p=Probe(sm,t0) if probe else None
    r=sm.rollout(ctl or Ctl(g),dur,on_step=p,measure_legs=True,measure_lane=True)
    o=dict(t3=r.time_to_3m,fw=r.forward,lat=r.lateral,yaw=r.yaw,clear=r.min_clearance,low=r.body_too_low,gap=r.min_leg_gap,close=r.legs_too_close,lane=r.lane,fit=r.fitness,fail=r.failed,z=r.mean_height)
    if p: o.update(p.summary(sm))
    return o
