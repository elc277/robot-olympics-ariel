"""Own CMA-ES on open-loop waves (scratch). Usage: cma1.py name mode gens pop seed [opts]"""
from pool import *
import cma, multiprocessing as mp, sys, pickle
class Lab:  # continuous wave family: sharpness 0 -> sine, large -> square
    def __init__(s,x,B): s.v=B.values(x);s.B=B
GENES=[("f",.3,4.),("hduty",.25,.75),("hsharp",.2,12.),("hamp",.2,3.0),("hoff",-.8,.8),
       ("kduty",.25,.75),("ksharp",.2,12.),("kamp",.2,3.0),("koff",-1.57,.8),("kph",-.5,.5),
       ("ph2",-.25,.25),("ph3",-.25,.25),
       ("ho1",-.5,.5),("ho2",-.5,.5),("ho3",-.5,.5),
       ("hs1",.3,1.),("hs2",.3,1.),("hs3",.3,1.),
       ("ko1",-.6,.6),("ko2",-.6,.6),("ko3",-.6,.6),
       ("kp1",-.25,.25),("kp2",-.25,.25),("kp3",-.25,.25),
       ("ks1",.3,1.),("ks2",.3,1.),("ks3",.3,1.)]
NAMES=[g[0] for g in GENES];LO=np.array([g[1] for g in GENES]);HI=np.array([g[2] for g in GENES])
def dec(x): 
    x=np.clip(x,-1,1); return dict(zip(NAMES,LO+(x+1)/2*(HI-LO)))
def enc(d):
    v=np.array([d.get(n,(l+h)/2) for n,l,h in GENES]);return 2*(v-LO)/(HI-LO)-1
def sw(phi,sharp,duty):
    phi=np.mod(phi,1.0); w=np.where(phi<duty,phi/(2*duty),.5+(phi-duty)/(2*(1-duty)))
    c=np.cos(2*np.pi*w); return np.tanh(sharp*c)/np.tanh(sharp)
class C2:
    def __init__(s,d,group="tripod"):
        s.d=d
        G0=np.array(GROUPS[group]); s.ph=G0+np.tile([0,d['ph2'],d['ph3']],2)
        s.hoff=d['hoff']+np.tile([d['ho1'],d['ho2'],d['ho3']],2);s.hamp=d['hamp']*np.tile([d['hs1'],d['hs2'],d['hs3']],2)
        s.koff=d['koff']+np.tile([d['ko1'],d['ko2'],d['ko3']],2);s.kamp=d['kamp']*np.tile([d['ks1'],d['ks2'],d['ks3']],2)
        s.kph=d['kph']+np.tile([d['kp1'],d['kp2'],d['kp3']],2)
    def reset(s):pass
    def __call__(s,t):
        d=s.d;phi=d['f']*t+s.ph
        o=np.zeros(12);o[0::2]=s.hoff+s.hamp*sw(phi,d['hsharp'],d['hduty']);o[1::2]=s.koff+s.kamp*sw(phi+s.kph,d['ksharp'],d['kduty']);return o
_sm={}
def getsim(cfgd,terr):
    k=(json.dumps(cfgd),terr)
    if k not in _sm:
        _sm[k]=HexapodSim(HexapodConfig(**{a:b for a,b in cfgd.items() if a!='_noslew'}) if cfgd and len(cfgd)>('_noslew' in cfgd) else RACE,TERRAINS[terr],replace(RULES,max_joint_speed=None) if cfgd and cfgd.get('_noslew') else RULES)
    return _sm[k]
def evalx(a):
    x,mode,cfgd,terr,lim=a
    d=dec(np.array(x))
    if lim:
        for k,v in lim.items():
            if k[0]!='_': d[k]=float(np.clip(d[k],v[0],v[1]))
    sm=getsim(cfgd,terr)
    r=sm.rollout(C2(d,(lim or {}).get('_group','tripod')),15.0,measure_legs=True,measure_lane=True)
    o=dict(t3=r.time_to_3m,fw=r.forward,lat=r.lateral,yaw=r.yaw,clear=r.min_clearance,low=r.body_too_low,gap=r.min_leg_gap,close=r.legs_too_close,lane=r.lane,fit=r.fitness,fail=r.failed)
    if r.failed: score=-1.0
    elif mode=="rules": 
        score=r.fitness-(5*max(0,r.lane-1.5))
    elif mode=="free":
        score=r.forward-.5*abs(r.lateral)-.2*abs(r.yaw)
    elif mode=="lane":
        score=r.forward-.5*abs(r.lateral)-.2*abs(r.yaw)-(5*max(0,r.lane-1.5))
    return score,o
def search(name,mode,gens,pop,seed,x0=None,sigma=.3,cfgd=None,terr="flat",lim=None,pool=None,verbose=20):
    x0=enc(x0) if isinstance(x0,dict) else (np.zeros(len(GENES)) if x0 is None else x0)
    es=cma.CMAEvolutionStrategy(x0,sigma,{"seed":seed,"popsize":pop,"bounds":[-1,1],"verbose":-9})
    best=(-9,None,None);t=time.time()
    for g in range(gens):
        X=es.ask()
        out=pool.map(evalx,[(x.tolist(),mode,cfgd,terr,lim) for x in X])
        es.tell(X,[-o[0] for o in out])
        i=int(np.argmax([o[0] for o in out]))
        if out[i][0]>best[0]: best=(out[i][0],X[i].copy(),out[i][1])
        if g%verbose==0 or g==gens-1:
            b=best[2];print(f"{name} g{g} best={best[0]:.3f} t3={b['t3']} fw={b['fw']:.2f} clear={100*b['clear']:.1f} gap={100*b['gap']:.1f} lane={b['lane']:.2f} sigma={es.sigma:.3f} wall={time.time()-t:.0f}",flush=True)
    res=dict(name=name,mode=mode,score=best[0],o=best[2],gait=dec(best[1]),x=best[1].tolist(),gens=gens,pop=pop,seed=seed,cfg=cfgd,terr=terr,lim=lim)
    if lim:
        for k,v in lim.items():
            if k[0]!='_': res['gait'][k]=float(np.clip(res['gait'][k],v[0],v[1]))
    json.dump(res,open(f"cma_{name}.json","w"),indent=0)
    return res
