import multiprocessing as mp, json, sys
from gl import *
def _job(a):
    gd,kw=a
    gd=dict(gd)
    for k in ("hip_off_row","knee_off_row","hip_scale_row","knee_scale_row","phase_row","knee_phase_row"):
        if k in gd: gd[k]=tuple(gd[k])
    cfg=kw.pop("cfg",None); 
    if cfg: cfg=HexapodConfig(**cfg)
    sc=kw.pop("sc",None)
    if sc: sc=SimConfig(**sc)
    o=run(G(**gd),cfg=cfg,sc=sc,**kw)
    return {"g":gd,**o}
def many(jobs,workers=3):
    ctx=mp.get_context("spawn")
    with ctx.Pool(workers) as p:
        return list(p.imap(_job,jobs,chunksize=4))
def show(r):
    g=r['g']; 
    t=r['t3']; 
    return f"t3={'DNF' if t is None else round(t,2)} v15={r['fw']/15:.3f} lat={r['lat']:.2f} yaw={r['yaw']:.2f} clear={100*r['clear']:.1f}cm low={r['low']:.2f} gap={100*r['gap']:.1f}cm close={r['close']:.2f} lane={r['lane']:.2f} fit={r['fit']:.2f} fail={r['fail']} | "+" ".join(f"{k}={g[k]}" for k in g if k in("f","group","hip_shape","hip_amp","hip_off","knee_shape","knee_amp","knee_off","knee_phase"))
