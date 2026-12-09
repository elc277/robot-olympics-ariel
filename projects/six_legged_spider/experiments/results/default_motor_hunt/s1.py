from cma1 import *
SEED=dict(f=.8,hduty=.5,hsharp=6,hamp=3,hoff=0,kduty=.5,ksharp=3,kamp=1.5,koff=-.6,kph=0,ph2=0,ph3=0,ho1=0,ho2=0,ho3=0,hs1=1,hs2=1,hs3=1,ko1=0,ko2=0,ko3=0,kp1=0,kp2=0,kp3=0,ks1=1,ks2=1,ks3=1)
# hs/ks at the top of their range are on the bound: nudge in
for k in ("hs1","hs2","hs3","ks1","ks2","ks3"): SEED[k]=.9
if __name__=="__main__":
    ctx=mp.get_context("spawn")
    with ctx.Pool(3) as P:
        kw=dict(pool=P,verbose=20)
        search("free","free",110,16,1,x0=SEED,sigma=.25,**kw)
        search("rules","rules",110,16,1,x0=SEED,sigma=.25,**kw)
        # the CPG's corner: sine-like wave, hip amp<=1.3+offset, knee amp<=1.5
        search("cpgcap_rules","rules",60,16,1,x0={**SEED,"hsharp":.25,"ksharp":.25,"hamp":1.25},sigma=.2,lim={"hsharp":(.2,.3),"ksharp":(.2,.3),"hamp":(0,1.3),"kamp":(0,1.5),"f":(.2,2.0),"koff":(-1.57,.4)},**kw)
        search("highf_free","free",60,16,1,x0={**SEED,"f":1.6},sigma=.2,lim={"f":(1.3,4.0)},**kw)
        for grp in ("ripple","tetrapod","bound","pronk"):
            search("grp_"+grp,"free",22,16,1,x0={**SEED,"f":.8},sigma=.25,lim={"_group":grp},**kw)
