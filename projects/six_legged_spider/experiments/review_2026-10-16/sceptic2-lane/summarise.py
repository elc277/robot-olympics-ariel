import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda v: float(v) if v not in ("", None) else None
print(f"{len(rows)} rows")
by = defaultdict(list)
for r in rows: by[(r['run'], r['label'].startswith('heldout'), r['terrain'])].append(r)
for run in dict.fromkeys(r['run'] for r in rows):
    print(f"\n=== {run}")
    for r in rows:
        if r['run'] == run and not r['label'].startswith('heldout'):
            print(f"  {r['label']:>12s} {r['terrain']:>13s}: 3m {f(r['t3'])} s | yaw@3m {f(r['yaw_3m']):+.1f} deg lat@3m {f(r['lat_3m']):+.3f} m ext<3m {f(r['ext_before_3m']):.3f} | 30s: yaw {f(r['yaw_30']):+.1f} lat {f(r['lat_30']):+.3f} ext {f(r['ext_30']):.3f} max {f(r['ext_max']):.3f} first exit {r['first_exit_s'] or '-'} s | legs {100*f(r['min_leg_gap']):.1f} cm")
    for tn in ("linoleum", "carpet", "rugged_carpet"):
        hs = by[(run, True, tn)]
        if not hs: continue
        y3 = [abs(f(r['yaw_3m'])) for r in hs if r['yaw_3m']]
        l3 = [abs(f(r['lat_3m'])) for r in hs if r['lat_3m']]
        e3 = [f(r['ext_before_3m']) for r in hs]
        l30 = [abs(f(r['lat_30'])) for r in hs]; e30 = [f(r['ext_30']) for r in hs]; emax=[f(r['ext_max']) for r in hs]
        ex3 = sum(r['exits_before_3m'] == 'True' for r in hs); ex30 = sum(bool(r['first_exit_s']) for r in hs)
        t3 = sorted(f(r['t3']) for r in hs if r['t3'])
        print(f"  heldout {tn:>13s} n={len(hs)}: |yaw@3m| max {max(y3):.1f} deg (>5: {sum(y>5 for y in y3)}) | |lat@3m| max {max(l3):.3f} | ext<3m max {max(e3):.3f} exits<3m {ex3} | 30 s: |lat| max {max(l30):.2f} ext max {max(emax):.2f} exits/30s {ex30} | 3m median {t3[len(t3)//2]:.1f} s")
