import sys, glob, os
import numpy as np
d = sys.argv[1]
runs = {}
for f in sorted(glob.glob(os.path.join(d, "*.npy"))):
    tag = os.path.basename(f)[:-4]
    run, floor, k = tag.rsplit("__", 2)
    a = np.load(f)
    t, fwd, lat, yaw, gap, clear, ext, front, rear = a.T
    m15 = t <= 15.0 + 1e-9
    i15 = np.argmax(t >= 15.0 - 1e-9)
    runs.setdefault(run, []).append((floor, int(k), abs(lat[i15]), abs(np.degrees(yaw[i15])),
                                     ext[m15].max(), ext[m15].max() > 0.75,
                                     0.5*abs(lat[i15]) + 0.2*abs(yaw[i15]), fwd[i15]))
for run, rows in runs.items():
    print(run)
    for floor in ("flat", "linoleum", "carpet", "rugged_carpet"):
        sel = [r for r in rows if r[0] == floor]
        if not sel: continue
        nom = [r for r in sel if r[1] == 0]
        held = [r for r in sel if r[1] >= 1]
        def s(rs, i, f=max): return f(r[i] for r in rs) if rs else float('nan')
        print(f"  {floor:14s} nominal: |lat|15={s(nom,2):.2f} |yaw|15={s(nom,3):.1f} ext15max={s(nom,4):.2f} cost={s(nom,6):.3f} fwd15={s(nom,7):.2f}"
              + (f" | held-out max: |lat|15={s(held,2):.2f} |yaw|15={s(held,3):.1f} ext15max={s(held,4):.2f} laneExit<15s={sum(r[5] for r in held)}/{len(held)} cost max={s(held,6):.3f} mean={np.mean([r[6] for r in held]):.3f}" if held else ""))
