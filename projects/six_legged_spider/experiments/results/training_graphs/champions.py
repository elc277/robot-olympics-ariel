"""Rebuild race-clean-legs' champions from its ARIEL databases: at each generation the
validated champion changed, take that generation's best genomes, confirm against history.csv by
re-scoring on the run's own validation set, then time on the 12 held-out race courses."""
import csv, glob, json, sqlite3, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np
from hexapod.controller import encoding_for, make_controller
from hexapod.evolve import EvalSpec, EvolutionConfig, validation_scenarios
from hexapod.simulation import HexapodSim, NOMINAL
import heldout
RUNS = [("runs/race-clean-legs-forever", "main", 0), ("runs/race-clean-legs-forever-b1", "b1", None), ("runs/race-clean-legs-forever-b2", "b2", None)]
def setup(run):
    c = json.load(open(run + "/config.json")); return EvalSpec.from_dict(c["spec"]), c
def score(job):
    run, genome, kind = job
    spec, c = setup(run)
    g = np.asarray(genome, float); p = encoding_for(spec.controller, spec.symmetry).decode(g)
    sim = HexapodSim(spec.morphology, spec.terrains[0], spec.sim)
    def roll(s, d): return sim.rollout(make_controller(spec.controller, p, sim.control_dt), d, scenario=s, measure_legs=True)
    if kind == "val":
        cfg = EvolutionConfig.from_dict(c["evolution"])
        return float(np.mean([roll(s, spec.duration).fitness for s in validation_scenarios(cfg)]))
    n = roll(NOMINAL, 15.0)
    rs = [roll(s, 15.0) for s in heldout.race_scenarios()]
    t = [r.time_to_3m for r in rs]; f = [x for x in t if x is not None]
    return dict(default=n.time_to_3m, median=st.median(f) if f else None, worst=max(f) if f else None, dnf=sum(x is None for x in t),
                clean=sum(r.judged_min_clearance >= .02 and r.judged_min_leg_gap >= .01 and x is not None for r, x in zip(rs, t)) if hasattr(rs[0], "judged_min_clearance") else None)
def genomes_at(run, gen, k=6):
    rows = []
    for db in glob.glob(run + "/database*.db"):
        con = sqlite3.connect(db); rows += con.execute("SELECT genotype_, fitness_ FROM individual WHERE fitness_ IS NOT NULL AND time_of_birth=? ORDER BY fitness_ DESC LIMIT ?", (gen, k)).fetchall(); con.close()
    rows.sort(key=lambda r: -r[1]); return [json.loads(r[0]) if isinstance(r[0], str) else r[0] for r in rows[:k]]
if __name__ == "__main__":
    out = []
    with ProcessPoolExecutor(3) as ex:
        for run, tag, _ in RUNS:
            r = list(csv.DictReader(open(run + "/history.csv")))
            ch = [i for i in range(len(r)) if i == 0 or r[i]["champion"] != r[i - 1]["champion"]]
            for g in ch:
                target = float(r[g]["champion"]); found = None
                gs = genomes_at(run, g)
                vals = list(ex.map(score, [(run, x, "val") for x in gs]))
                for x, v in zip(gs, vals):
                    if abs(v - target) < 1e-6: found = x; break
                if found is None:
                    print(tag, g, "NO MATCH", target, [round(v, 3) for v in vals][:3], flush=True); out.append(dict(run=tag, gen=g, fitness=target, match=False)); continue
                m = ex.submit(score, (run, found, "time")).result()
                out.append(dict(run=tag, gen=g, fitness=target, match=True, **m)); print(tag, g, round(target, 3), m, flush=True)
    json.dump(out, open("experiments/results/training_graphs/champions.json", "w"), indent=1)
