from pool import *
if __name__=="__main__":
    t=time.time()
    jobs=[]
    for f in (.5,.75,1,1.5,2,3,4):
     for hs in ("square","sine"):
      for ko in (-1.57,-1.2,-.9,-.6):
       for ka in (.25,.5,1.0):
        for kp in np.arange(8)/8:
         for ks in ("sine","square"):
          jobs.append((dict(f=f,hip_shape=hs,knee_off=ko,knee_amp=ka,knee_phase=float(kp),knee_shape=ks),dict()))
    print(len(jobs))
    R=many(jobs,3)
    json.dump(R,open("b1.json","w"))
    print("wall",time.time()-t)
    print("best overall");
    for r in sorted(R,key=lambda r:-r['fw'])[:12]: print(show(r))
    print("best per f,shape (no rules)")
    for f in (.5,.75,1,1.5,2,3,4):
     for hs in ("square","sine"):
      S=[r for r in R if r['g']['f']==f and r['g']['hip_shape']==hs]
      b=max(S,key=lambda r:r['fw']); print(show(b))
      L=[r for r in S if r['clear']>=.02 and r['gap']>=.01]
      if L: b=max(L,key=lambda r:r['fw']); print("  rules",show(b))
