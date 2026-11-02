"""Read-only: (A) paired per-layout scores of the race-body champions on 15 unseen layouts (seeds 1-15);
(B) flat-only champions (never saw rugged) on layouts 0-7: is layout 0 intrinsically easier?;
(C) 30 s races on rugged: time to 3 m on layout 0 vs unseen layouts."""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

def one(job):
    run, terrain_name, seed, duration = job
    spec, genome = load_champion(ROOT / "runs" / run)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(ctl, duration, scenario=Scenario(bump_seed=seed), measure_legs=True)
    return (run, terrain_name, seed, duration, r.fitness, r.forward, r.time_to_3m, r.failed,
            r.body_too_low, r.legs_too_close, r.min_leg_gap, r.min_clearance)

if __name__ == "__main__":
    jobs = []
    race = ["race24-legs-forever", "race24-legs-forever-b2", "race24-legs-forever-b1", "race24-cpg",
            "race24-contact-seeded-forever", "fast-l-robust"]
    for run in race:
        for k in range(0, 16):
            jobs.append((run, "rugged_carpet", k, 15.0))      # A
    for run in ["flat-knee45", "flat-short", "fast-k45t1s1", "fast-l"]:
        for k in range(0, 8):
            jobs.append((run, "rugged_carpet", k, 15.0))      # B
    for run in race:
        for k in range(0, 8):
            jobs.append((run, "rugged_carpet", k, 30.0))      # C
    with Pool(2) as p:
        rows = p.map(one, jobs, chunksize=4)
    (OUT / "paired.json").write_text(json.dumps(rows, indent=0))
    def sel(run, dur): return {r[2]: r for r in rows if r[0] == run and r[3] == dur}
    print("== A. rugged fitness, 15 s: layout 0 (trained) vs 15 unseen layouts (seeds 1-15)")
    A = {}
    for run in race:
        s = sel(run, 15.0); v = np.array([s[k][4] for k in range(16)])
        A[run] = v
        print(f"  {run:32s} layout0 {v[0]:+.3f} | unseen mean {v[1:].mean():+.3f} sd {v[1:].std():.3f} min {v[1:].min():+.3f} max {v[1:].max():+.3f} "
              f"| seeds1-7 {v[1:8].mean():+.3f} seeds8-15 {v[8:].mean():+.3f} | low {sum(s[k][8] > 0 for k in range(1,16))}/15 legs {sum(s[k][9] > 0 for k in range(1,16))}/15 fail {sum(s[k][7] for k in range(1,16))}")
    d = A["race24-legs-forever-b2"][1:] - A["race24-legs-forever"][1:]
    print(f"  paired b2 - forever on 15 unseen: mean {d.mean():+.3f} sd {d.std(ddof=1):.3f} se {d.std(ddof=1)/np.sqrt(15):.3f} wins {int((d>0).sum())}/15")
    d = A["race24-legs-forever-b1"][1:] - A["race24-legs-forever"][1:]
    print(f"  paired b1 - forever on 15 unseen: mean {d.mean():+.3f} sd {d.std(ddof=1):.3f} wins {int((d>0).sum())}/15")
    d = A["race24-legs-forever"][1:] - A["race24-cpg"][1:]
    print(f"  paired legs-forever - cpg on 15 unseen: mean {d.mean():+.3f} sd {d.std(ddof=1):.3f} wins {int((d>0).sum())}/15")
    print("== B. champions that never trained on rugged (or on another body), rugged fitness by layout 0..7")
    for run in ["flat-knee45", "flat-short", "fast-k45t1s1", "fast-l"]:
        s = sel(run, 15.0); v = np.array([s[k][4] for k in range(8)])
        print(f"  {run:32s} " + " ".join(f"{x:+.3f}" for x in v) + f" | layout0 {v[0]:+.3f} others mean {v[1:].mean():+.3f} sd {v[1:].std():.3f} rank of layout0 {int((v > v[0]).sum())+1}/8")
    print("== C. 30 s race on rugged: time to 3 m, layout 0 vs unseen 1..7")
    for run in race:
        s = sel(run, 30.0)
        t = [s[k][6] for k in range(8)]
        ts = [x for x in t[1:] if x is not None]
        print(f"  {run:32s} layout0 {t[0] if t[0] else 'DNF':>5} s | unseen: " + " ".join(f"{x:4.1f}" if x else " DNF" for x in t[1:])
              + f" | median {np.median(ts):.1f} mean {np.mean(ts):.1f} max {max(ts):.1f} DNF {7-len(ts)} | legs<1cm {sum(s[k][9] > 0 for k in range(1,8))}/7 low {sum(s[k][8] > 0 for k in range(1,8))}/7")
