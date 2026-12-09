import os, sys
from pathlib import Path
import numpy as np
PROJECT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(PROJECT)); os.chdir(PROJECT)
from dataclasses import replace
from hexapod.controller import GaitEncoding, TRIPOD_PHASE, LEG_NAMES
from hexapod.evolve import Evaluator
from hexapod.replay import load_champion
for run in ["cvn-cpg", "cvn-cpg-seed1", "fast-l-robust"]:
    spec, x = load_champion(Path("runs") / run)
    enc19 = GaitEncoding("bilateral"); enc7 = GaitEncoding("tripod")
    p = enc19.decode(np.asarray(x))
    print(f"\n== {run}: fitness in best.json; freq {p.frequency:.3f} Hz duty {p.duty:.3f}")
    print("  leg phase deviation from tripod (rad):", np.round(p.leg_phase - TRIPOD_PHASE, 2).tolist())
    print("  per-leg hip amp", np.round(p.amplitude[:,0],2).tolist(), "knee amp", np.round(p.amplitude[:,1],2).tolist())
    print("  per-leg hip off", np.round(p.offset[:,0],2).tolist(), "knee off", np.round(p.offset[:,1],2).tolist(), "knee lag", np.round(p.knee_lag,2).tolist())
    names = enc19.gene_names; g = dict(zip(names, np.asarray(x)))
    ev7 = Evaluator(replace(spec, symmetry="tripod"))
    kinds = ["knee_lag", "hip_amp", "knee_amp", "hip_offset", "knee_offset"]
    for label, pick in [("row1", lambda k: g[f"{k}_row1"]), ("row2", lambda k: g[f"{k}_row2"]), ("row3", lambda k: g[f"{k}_row3"]),
                        ("mean", lambda k: np.mean([g[f"{k}_row{i}"] for i in (1,2,3)]))]:
        x7 = np.array([g["frequency"], g["duty"]] + [pick(k) for k in kinds])
        r = ev7.evaluate(x7)
        print(f"  7-gene projection ({label:4s}): fitness {r['fitness']:.3f}")
    # bilateral with phases zeroed only (keeps per-row shapes): isolates the cost of fixed tripod timing
    xz = np.asarray(x).copy(); 
    for n in ("phase_row2", "phase_row3"): xz[names.index(n)] = enc19.prior()[names.index(n)]
    r = Evaluator(spec).evaluate(xz); print(f"  19-gene, row phases reset to tripod: fitness {r['fitness']:.3f}")
