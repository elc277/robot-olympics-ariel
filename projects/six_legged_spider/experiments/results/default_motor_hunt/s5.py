from cma2 import *
import cma2
from s1 import SEED
class Stock:
    def __init__(s,c): s.c=c;s.old=np.zeros(12)
    def reset(s): s.c.reset();s.old=np.zeros(12)
    def __call__(s,t):
        if int(round(t/.02))%5==0: s.old=.5*s.old+.5*np.clip(s.c(t),-np.pi/2,np.pi/2)
        return s.old
class Slew:
    """slew only some joints in the controller (sim has no slew)"""
    def __init__(s,c,hip,knee): s.c=c;s.m=np.tile([hip*.02,knee*.02],6);s.t=np.zeros(12)
    def reset(s): s.c.reset();s.t=np.zeros(12)
    def __call__(s,t):
        s.t=np.clip(np.clip(s.c(t),-np.pi/2,np.pi/2),s.t-s.m,s.t+s.m);return s.t
def evs(a):
    x,lim=a; d=dec(np.array(x))
    for k,v in lim.items(): d[k]=float(np.clip(d[k],v[0],v[1]))
    sm=getsim({"_noslew":True},"flat")
    r=sm.rollout(Stock(C2(d)),15.0,measure_legs=True,measure_lane=True)
    return (-1. if r.failed else r.forward-.5*abs(r.lateral)-.2*abs(r.yaw)),dict(t3=r.time_to_3m,fw=r.forward,clear=r.min_clearance,gap=r.min_leg_gap,lane=r.lane)
if __name__=="__main__":
    fr=json.load(open("cma_noslew_free.json"));gait=fr['gait'];x0=np.array(fr['x'])
    NS=replace(RULES,max_joint_speed=None)
    sm=HexapodSim(RACE,TERRAINS["flat"],NS)
    for lab,h,k in (("both free",1e9,1e9),("hip slew 5.82 only",5.82,1e9),("knee slew 5.82 only",1e9,5.82),("both slew 5.82",5.82,5.82)):
        r=sm.rollout(Slew(C2(gait),h,k),15.,measure_legs=True,measure_lane=True)
        print(f"zero-shot {lab}: t3={r.time_to_3m} v15={r.forward/15:.3f} clear={100*r.min_clearance:.1f} gap={100*r.min_leg_gap:.1f} lane={r.lane:.2f}",flush=True)
    ctx=mp.get_context("spawn")
    with ctx.Pool(1) as P:
        search("noslew_cpgcap","free",30,12,7,x0={**SEED,"f":1.2,"hsharp":.25,"ksharp":.25,"hamp":1.25,"kamp":1.2,"koff":-.6,"kph":0.},sigma=.2,cfgd={"_noslew":True},lim={"hsharp":(.2,.3),"ksharp":(.2,.3),"hamp":(0,1.3),"kamp":(0,1.5),"f":(.2,2.0),"koff":(-1.57,.4)},pool=P,verbose=10)
        # stock ARIEL filter, own loop
        es=cma.CMAEvolutionStrategy(enc({**SEED,"f":.8}),.2,{"seed":8,"popsize":12,"bounds":[-1,1],"verbose":-9})
        best=(-9,None,None)
        for g in range(35):
            X=es.ask();out=P.map(evs,[(x.tolist(),{}) for x in X]);es.tell(X,[-o[0] for o in out])
            i=int(np.argmax([o[0] for o in out]))
            if out[i][0]>best[0]: best=(out[i][0],X[i].copy(),out[i][1])
            if g%10==0 or g==34: print("stockfilter g",g,best[0],best[2],"f",round(dec(best[1])['f'],2),flush=True)
        json.dump(dict(o=best[2],gait=dec(best[1])),open("cma_stock.json","w"))
