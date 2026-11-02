import os, sys, time
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT)); os.chdir(PROJECT)
from dataclasses import replace
from hexapod.controller import encoding_for
from hexapod.evolve import Evaluator
from hexapod.replay import load_champion
spec, champ = load_champion(Path("runs/cvn-cpg"))
print("spec controller", spec.controller, "symmetry", spec.symmetry, "terrains", [t.name for t in spec.terrains])
ev = Evaluator(spec)
x = np.asarray(champ)
t = time.perf_counter(); r = ev.evaluate(x); osc = time.perf_counter() - t
print("oscillator 3 floors:", f"{osc:.1f} s", "fitness", r["fitness"])
spec2 = replace(spec, controller="nacpg")
ev2 = Evaluator(spec2)
t = time.perf_counter(); r2 = ev2.evaluate(x); na = time.perf_counter() - t
print("nacpg 3 floors:", f"{na:.1f} s", "fitness (same genome)", r2["fitness"], "ratio", f"{na/osc:.1f}x")
# tripod 7-gene prior and symmetry none prior: do they evaluate, and what does the prior score on the cvn body?
for sym in ("tripod", "none", "bilateral"):
    s = replace(spec, symmetry=sym); e = Evaluator(s); enc = encoding_for(s.controller, sym)
    t = time.perf_counter(); rr = e.evaluate(enc.prior()); dt = time.perf_counter() - t
    print(f"prior {sym:9s} size={enc.size:2d} fitness={rr['fitness']:.3f} ({dt:.1f} s)")
