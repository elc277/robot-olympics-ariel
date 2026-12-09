import sys, json
from creep_test import measure
for f in ("linoleum", "carpet"):
    for s in (0.5, 1.0, 2.0):
        print(json.dumps(measure("speed-geared-knee45-thigh2-spine2", f, s, "default", duration=15.0))); sys.stdout.flush()
