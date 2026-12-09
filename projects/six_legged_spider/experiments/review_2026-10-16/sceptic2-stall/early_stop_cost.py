"""Read-only: what the last generations of race24-legs-forever bought in race
seconds: best genome by generation 500 / 750 / 1000 / 1500 vs final champion on
the 3 fixed floors and 14 unseen rugged layouts, 30 s rollouts."""
import contextlib, json, sqlite3, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

def best_by(run, generation):
    rows = []
    for db in sorted(run.glob("database*.db")):
        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
            rows += c.execute("SELECT genotype_, fitness_, time_of_birth FROM individual WHERE fitness_ IS NOT NULL AND time_of_birth <= ? ORDER BY fitness_ DESC LIMIT 1", (generation,)).fetchall()
    g, f, t = max(rows, key=lambda r: r[1])
    return np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float), f, t

run = ROOT / "runs" / "race24-legs-forever"
spec, final = load_champion(run)
enc = encoding_for(spec.controller, spec.symmetry)
cands = {f"gen<={g}": best_by(run, g)[0] for g in (500, 750, 1000, 1500)}
cands["final(3003)"] = final
SEEDS = list(range(1, 15))
res = {}
for label, genome in cands.items():
    params = enc.decode(genome)
    r = {}
    for n in ("flat", "linoleum", "carpet"):
        sim = HexapodSim(spec.morphology, terrain_for(spec, n), spec.sim)
        out = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, measure_legs=True)
        r[n] = (out.time_to_3m, out.forward, out.min_leg_gap, out.min_clearance)
    t3, fit, legs, body = [], [], [], []
    for k in SEEDS:
        terrain = replace(terrain_for(spec, "rugged_carpet"), seed=k)
        sim = HexapodSim(spec.morphology, terrain, spec.sim)
        out = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 30.0, scenario=Scenario(bump_seed=k), measure_legs=True)
        t3.append(out.time_to_3m); legs.append(out.min_leg_gap); body.append(out.min_clearance)
        out15 = sim.rollout(make_controller(spec.controller, params, sim.control_dt), 15.0, scenario=Scenario(bump_seed=k), measure_legs=True)
        fit.append(out15.fitness)
    res[label] = dict(fixed=r, t3=t3, fit15=fit)
    print(f"{label:12s} t3m flat/lino/carpet {r['flat'][0]:.2f}/{r['linoleum'][0]:.2f}/{r['carpet'][0]:.2f} | unseen rugged t3m mean {np.mean(t3):.2f} (min {min(t3):.2f} max {max(t3):.2f}) | unseen 15 s fitness mean {np.mean(fit):+.3f} (seeds1-7 {np.mean(fit[:7]):+.3f}, 8-14 {np.mean(fit[7:]):+.3f}) | rules 30 s unseen: legs>=1cm {sum(x>=0.01 for x in legs)}/14 body>=2cm {sum(x>=0.02 for x in body)}/14", flush=True)
Path(__file__).with_name("early_stop_cost.json").write_text(json.dumps(res, indent=1, default=str))
