from cma2 import *
if __name__=="__main__":
    ctx=mp.get_context("spawn")
    fr=json.load(open("cma_free.json"))
    with ctx.Pool(1) as P:
        search("noslew_free","free",55,12,1,x0=np.array(fr['x']),sigma=.15,cfgd={"_noslew":True},pool=P,verbose=10)
