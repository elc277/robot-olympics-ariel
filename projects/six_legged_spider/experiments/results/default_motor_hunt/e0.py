import json
R=json.load(open('b2.json'))+json.load(open('b1.json'))
import collections
for f in sorted({r['g']['f'] for r in R}):
    S=[r for r in R if r['g']['f']==f]
    a=max(S,key=lambda r:r['fw']);L=[r for r in S if r['clear']>=.02 and r['gap']>=.01 and r['lane']<=1.5];b=max(L,key=lambda r:r['fw']) if L else None
    print(f,"max v15 free %.3f (t3 %s, clear %.1f gap %.1f)"%(a['fw']/15,a['t3'],100*a['clear'],100*a['gap']),"max rules %.3f t3 %s"%(b['fw']/15,b['t3']) if b else None)
