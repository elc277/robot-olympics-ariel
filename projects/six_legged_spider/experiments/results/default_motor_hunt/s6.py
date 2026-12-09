from cma2 import *
if __name__=="__main__":
    ctx=mp.get_context("spawn")
    NS={"_noslew":True}
    with ctx.Pool(3) as P:
        kw=dict(pool=P,verbose=10,cfgd=NS)
        x=np.array(json.load(open("cma_noslew_rules.json"))['x'])
        search("noslew_rules2","rules",45,16,11,x0=x,sigma=.08,**kw)
        x=np.array(json.load(open("cma_noslew_f2.json"))['x'])
        search("noslew_free2","free",30,16,12,x0=x,sigma=.08,lim={"f":(.3,4.)},**kw)
