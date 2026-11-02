"""Per floor: does phase p beat phase 0 across the 12 held-out perturbations?"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
by = defaultdict(dict)  # (floor, scenario) -> phase -> row
for r in rows:
    by[(r["floor"], r["scenario"])][r["phase"]] = r
phases = sorted({r["phase"] for r in rows})
floors = ["flat", "linoleum", "carpet", "rugged_carpet"]
print(f"{len(rows)} rows; phases {phases}")
for floor in floors:
    keys = [k for k in by if k[0] == floor and all(p in by[k] for p in phases)]
    print(f"\n== {floor}: {len(keys)} held-out scenarios")
    print(f"{'phase':>6s} {'median t3m':>10s} {'mean t3m':>9s} {'DNF':>3s} {'wins vs 0':>9s} {'mean diff':>9s} {'worst diff':>10s} "
          f"{'legs<1cm':>8s} {'body<2cm':>8s} {'min gap':>7s} {'min clr':>7s}")
    for p in phases:
        t = [by[k][p]["t3m"] for k in keys]
        t0 = [by[k][0.0]["t3m"] for k in keys]
        ok = [(a, b) for a, b in zip(t, t0) if a is not None and b is not None]
        diffs = [a - b for a, b in ok]
        wins = sum(d < 0 for d in diffs)
        ties = sum(d == 0 for d in diffs)
        legs = sum(by[k][p]["legs_close"] > 0 for k in keys)
        low = sum(by[k][p]["too_low"] > 0 for k in keys)
        tt = [x for x in t if x is not None]
        print(f"{p:6.3f} {np.median(tt):10.2f} {np.mean(tt):9.2f} {len(t) - len(tt):3d} "
              f"{wins:3d}/{len(ok)}{'' if not ties else f' ({ties} tie)':<6s} {np.mean(diffs):+9.2f} {max(diffs):+10.2f} "
              f"{legs:8d} {low:8d} {min(by[k][p]['min_gap_cm'] for k in keys):7.2f} "
              f"{min(by[k][p]['min_clear_cm'] for k in keys):7.2f}")
    print("per scenario t3m (phase 0 | 0.125 | 0.25 | 0.375), legs_close>0 marked *:")
    for k in sorted(keys, key=lambda k: k[1]):
        cells = []
        for p in phases:
            r = by[k][p]
            cells.append(f"{(r['t3m'] if r['t3m'] is not None else float('nan')):6.2f}{'*' if r['legs_close'] > 0 else ' '}{'L' if r['too_low'] > 0 else ' '}")
        print(f"  s{k[1]:02d} " + " | ".join(cells))
