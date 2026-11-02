"""The treatments of the sweep (S6a third fix round). Prints JSON lists by key."""
import json, sys
RIG = dict(timeconst=0.02, d0=0.9, dwidth=0.95, width=0.001)
ELL = dict(elliptic=True, impratio=100)
def solver(suffix, extra, soft6, soft20):
    t = [dict(name="rigid" + suffix, pile=0.0, **RIG, **extra)]
    for mm in (2, 3, 4, 6, 12, 20):
        t.append(dict(name=f"R{mm}" + suffix, pile=mm / 1000, **RIG, **extra))
    # the height control: project-code height (spawn moves too in nominal) and spawn only
    for mm in (6, 7, 9, 10):
        t.append(dict(name=f"H{mm}" + suffix, pile=0.0, turf_height=mm / 1000, **RIG, **extra))
    for mm in (2, 6):
        t.append(dict(name=f"spawn{mm}" + suffix, pile=0.0, spawn_lift=mm / 1000, **RIG, **extra))
    t.append(dict(name="R6s" + suffix, pile=0.006, spawn_lift=0.006, **RIG, **extra))
    # the factorial: real turf (6 mm depth) and the superseded 20 mm upper what-if
    t.append(dict(name="S0p6" + suffix, pile=0.0, width=0.006, **soft6, **extra))
    t.append(dict(name="S6" + suffix, pile=0.006, **soft6, **extra))
    t.append(dict(name="S0p20" + suffix, pile=0.0, width=0.02, **soft20, **extra))
    t.append(dict(name="S20" + suffix, pile=0.02, **soft20, **extra))
    # layered: real and superseded
    t.append(dict(name="L6" + suffix, pile=0.006, timeconst=0.3, d0=0.1, dwidth=0.1, layered=True, **extra))
    t.append(dict(name="L20a" + suffix, pile=0.02, timeconst=0.3, d0=0.1, dwidth=0.1, layered=True, **extra))
    t.append(dict(name="L20b" + suffix, pile=0.02, timeconst=1.0, d0=0.1, dwidth=0.1, layered=True, **extra))
    return t
PYR = solver("", {}, dict(timeconst=0.05, d0=0.2, dwidth=0.99), dict(timeconst=0.1, d0=0.2, dwidth=0.99))
EL = solver("-e", ELL, dict(timeconst=0.05, d0=0.5, dwidth=0.99), dict(timeconst=0.05, d0=0.5, dwidth=0.99))
MAIN = PYR + EL
KEEP = ("rigid", "R6", "R20", "S0p6", "S6", "S20", "rigid-e", "R6-e", "R20-e", "S0p6-e", "S6-e", "S20-e")
NORAMP = [t for t in MAIN if t["name"] in KEEP]
BASE = ("rigid", "R2", "R3", "R4", "R6", "R12", "R20", "S0p6", "S6", "S0p20", "S20", "L6", "L20a", "L20b")
ARRIVAL = [t for t in MAIN if t["name"].removesuffix("-e") in BASE]
print(json.dumps({"main": MAIN, "noramp": NORAMP, "arrival": ARRIVAL}[sys.argv[1]]))
