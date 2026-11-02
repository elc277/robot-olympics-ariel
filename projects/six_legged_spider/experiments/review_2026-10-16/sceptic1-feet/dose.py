import sys, json
from creep_test import measure
jobs = [("fast-l-robust", f, s, "default") for f in ("carpet", "rugged_carpet") for s in (0.3, 0.75)]
jobs += [("race24-cpg", f, s, "default") for f in ("flat", "linoleum", "carpet", "rugged_carpet") for s in (1.0, 0.5)]
for j in jobs:
    print(json.dumps(measure(*j))); sys.stdout.flush()
