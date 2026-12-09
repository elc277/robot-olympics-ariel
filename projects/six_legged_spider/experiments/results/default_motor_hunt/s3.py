from cma2 import *
from s1 import SEED
if __name__=="__main__":
    ctx=mp.get_context("spawn")
    with ctx.Pool(1) as P:
        X={**SEED,"f":1.25,"hsharp":8,"hamp":2.9,"hduty":.5,"ksharp":8,"kamp":1.0,"koff":-.6,"kph":0.}
        search("noslew_rules_1p25","rules",60,12,2,x0=X,sigma=.15,cfgd={"_noslew":True},pool=P,verbose=10)
