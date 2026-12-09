from cma2 import *
from s1 import SEED
if __name__=="__main__":
    ctx=mp.get_context("spawn")
    fr=json.load(open("cma_noslew_free.json"));x=np.array(fr['x'])
    NS={"_noslew":True}
    with ctx.Pool(3) as P:
        kw=dict(pool=P,verbose=10,cfgd=NS)
        search("noslew_rules","rules",60,16,3,x0=x,sigma=.12,**kw)
        search("noslew_f2","free",25,16,4,x0=x,sigma=.12,lim={"f":(2.,2.)},**kw)
        search("noslew_f3","free",25,16,5,x0=x,sigma=.12,lim={"f":(3.,3.)},**kw)
        X={**SEED,"f":1.25,"hsharp":8,"hamp":2.9,"hduty":.5,"ksharp":8,"kamp":1.0,"koff":-.6,"kph":0.}
        search("noslew_free_s2","free",45,16,6,x0=X,sigma=.2,**kw)
