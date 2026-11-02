"""(a) best-so-far genomes of race24-legs-forever at gens 300/500/1000/2000 on 16 rugged layouts + 3 smooth floors;
(b) 6 neighbours of the race24-cpg champion at sigma 0.0005 on the 4 training floors (winner's curse check)."""
import os, sys, json, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np

PROJECT = Path("/Users/user/Desktop/Research Robotics")
os.chdir(PROJECT); sys.path.insert(0, str(PROJECT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario
HERE = Path(__file__).parent

def job(args):
    run, label, genome, terrain_name, seed = args
    spec, champ = load_champion(Path("runs") / run)
    genome = champ if genome is None else np.asarray(genome, dtype=float)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, 15.0, scenario=Scenario(bump_seed=seed or None), measure_legs=True)
    return (run, label, terrain_name, seed, r.fitness, r.forward, r.time_to_3m, r.body_too_low, r.min_clearance, r.min_leg_gap)

if __name__ == "__main__":
    hist = json.load(open(HERE / "legs_history_genomes.json"))
    seeds = [0,1,2,3,4,5,6,7,10,11,12,13,14,15,16,17]
    jobs = []
    for label, rec in hist.items():
        for s in seeds:
            jobs.append(("race24-legs-forever", label, rec["genome"], "rugged_carpet", s))
        for t in ("flat", "linoleum", "carpet"):
            jobs.append(("race24-legs-forever", label, rec["genome"], t, 0))
    # winner's curse: champion + 6 neighbours at sigma 0.0005 (CPG) / 0.0079 (legs)
    rng = np.random.default_rng(7)
    for run, sigma in (("race24-cpg", 0.0005), ("race24-legs-forever", 0.0079)):
        spec, champ = load_champion(Path("runs") / run)
        variants = {"champion": champ} | {f"nb{i}": np.clip(champ + rng.normal(0, sigma, champ.shape), -1, 1) for i in range(6)}
        for label, g in variants.items():
            for t in ("flat", "linoleum", "carpet", "rugged_carpet"):
                jobs.append((run, f"wc_{label}", g.tolist(), t, 0))
    print(len(jobs), "rollouts"); sys.stdout.flush()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(job, jobs, chunksize=4))
    with (HERE / "trajectory.jsonl").open("w") as f:
        for row in rows: f.write(json.dumps(row) + "\n")
    print("== race24-legs-forever best-so-far genomes (training layout 0 vs 15 other layouts, 15 s)")
    for label, rec in hist.items():
        rug = [r for r in rows if r[1] == label and r[2] == "rugged_carpet"]
        l0 = [r for r in rug if r[3] == 0][0]; oth = [r for r in rug if r[3] != 0]
        smooth = {r[2]: r for r in rows if r[1] == label and r[2] != "rugged_carpet"}
        t3 = [r[6] for r in oth if r[6] is not None]
        print(f"{label:12s} gen {rec['generation']:4d} train {rec['fitness']:.3f} | rugged layout0 fit {l0[4]:.3f} fwd {l0[5]:.3f} t3m {l0[6]:.2f} | "
              f"others fit {np.mean([r[4] for r in oth]):.3f}+-{np.std([r[4] for r in oth]):.3f} fwd {np.mean([r[5] for r in oth]):.3f} t3m med {np.median(t3):.2f} "
              f"legs<1cm {sum(1 for r in oth if (r[9] is None or r[9] < 0.01))}/15 body<2cm {sum(1 for r in oth if r[7] > 0)}/15 | "
              f"smooth fit " + " ".join(f"{t[:4]} {smooth[t][4]:.3f}/{smooth[t][6]:.2f}s" for t in ("flat","linoleum","carpet"))
              + f" | 4-floor unseen mean {(np.mean([r[4] for r in oth]) + sum(smooth[t][4] for t in smooth))/4:.3f}")
    print("== winner's curse (4 training floors, layout 0)")
    for run in ("race24-cpg", "race24-legs-forever"):
        sel = [r for r in rows if r[0] == run and r[1].startswith("wc_")]
        labels = sorted({r[1] for r in sel}, key=lambda s: (s != "wc_champion", s))
        means = {}
        for label in labels:
            per = {r[2]: r[4] for r in sel if r[1] == label}
            means[label] = np.mean(list(per.values()))
            print(f"  {run} {label:12s} 4-floor {means[label]:.3f}  " + " ".join(f"{t[:4]} {per[t]:.3f}" for t in ("flat","linoleum","carpet","rugged_carpet")))
        nb = [v for k, v in means.items() if k != "wc_champion"]
        print(f"  {run}: champion {means['wc_champion']:.3f} vs neighbours {np.mean(nb):.3f} +- {np.std(nb):.3f} -> +{means['wc_champion']-np.mean(nb):.3f}")
