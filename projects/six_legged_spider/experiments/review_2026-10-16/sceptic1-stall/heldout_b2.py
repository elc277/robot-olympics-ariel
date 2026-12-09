"""Read-only: heldout.py's 12 held-out conditions + nominal, 30 s, on 3 floors,
for the race24-legs lineage champions and two parent milestones."""
import contextlib, json, os, sqlite3, sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
os.chdir(ROOT)
from heldout import held_out_scenarios, TERRAIN_NAMES, DURATION  # noqa: E402
from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402
from hexapod.evolve import EvalSpec  # noqa: E402


def best_by(run: Path, generation: int):
    rows = []
    for database in sorted(run.glob("database*.db")):
        with contextlib.closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as c:
            rows += c.execute(
                "SELECT genotype_, fitness_, time_of_birth FROM individual WHERE fitness_ IS NOT NULL "
                "AND time_of_birth <= ? ORDER BY fitness_ DESC LIMIT 1", (generation,)).fetchall()
    g, f, t = max(rows, key=lambda r: r[1])
    return np.asarray(json.loads(g) if isinstance(g, str) else g, dtype=float), f


def evaluate(job):
    label, spec_dict, genome, terrain_name, scenario = job
    spec = EvalSpec.from_dict(spec_dict)
    params = encoding_for(spec.controller, spec.symmetry).decode(np.asarray(genome))
    terrain = terrain_for(spec, terrain_name)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, DURATION, scenario=scenario, measure_legs=True)
    return (label, terrain_name, r.body_too_low, r.min_clearance, abs(r.lateral),
            r.time_to_3m, r.failed, r.min_leg_gap, getattr(r, "fitness", None))


def main():
    genomes = {}
    for r in ("race24-legs-forever", "race24-legs-forever-b1", "race24-legs-forever-b2"):
        spec, g = load_champion(ROOT / "runs" / r)
        genomes[r] = (spec, g)
    spec, _ = load_champion(ROOT / "runs" / "race24-legs-forever")
    for gen in (500, 1500):
        g, f = best_by(ROOT / "runs" / "race24-legs-forever", gen)
        genomes[f"parent@{gen} ({f:.3f})"] = (spec, g)
    spec_dict = json.loads((ROOT / "runs" / "race24-legs-forever" / "config.json").read_text())["spec"]
    jobs = [(label, spec_dict, g.tolist(), t, s) for label, (sp, g) in genomes.items()
            for t in TERRAIN_NAMES for s in [Scenario(), *held_out_scenarios()]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=2))
    print(f"{len(jobs)} rollouts of {DURATION:g} s (nominal + 12 held-out per floor)")
    print(f"{'genome':26s} {'floor':14s} {'3m nom':>7s} {'3m med':>7s} {'3m max':>7s} {'DNF':>3s} {'low':>4s} {'minClr':>6s} {'minLeg':>6s} {'n<1cm':>5s} {'n<0':>4s} {'fit30 nom':>9s} {'fit30 med':>9s}")
    for label in genomes:
        for t in TERRAIN_NAMES:
            sel = [r for r in rows if r[0] == label and r[1] == t]
            nom, held = sel[0], sel[1:]
            times = [r[5] for r in held if r[5] is not None]
            legs = [r[7] for r in held if r[7] is not None]
            print(f"{label:26s} {t:14s} {(f'{nom[5]:.1f}' if nom[5] else 'DNF'):>7s} "
                  f"{(f'{np.median(times):.1f}' if times else '-'):>7s} {(f'{max(times):.1f}' if times else '-'):>7s} "
                  f"{len(held)-len(times):>3d} {sum(r[2]>0 for r in held):>4d} {min(r[3] for r in held)*100:>6.1f} "
                  f"{min(legs)*100:>6.1f} {sum(l<0.01 for l in legs):>5d} {sum(l<0 for l in legs):>4d} "
                  f"{nom[8]:>9.2f} {np.median([r[8] for r in held]):>9.2f}")
        held_all = [r for r in rows if r[0] == label]
        held_all = [r for i, r in enumerate(held_all) if i % 13 != 0]
        legs = [r[7] for r in held_all if r[7] is not None]
        t3 = [r[5] for r in held_all if r[5] is not None]
        print(f"{label:26s} {'ALL 36':14s} {'':>7s} {np.median(t3):>7.1f} {max(t3):>7.1f} {36-len(t3):>3d} {sum(r[2]>0 for r in held_all):>4d} "
              f"{min(r[3] for r in held_all)*100:>6.1f} {min(legs)*100:>6.1f} {sum(l<0.01 for l in legs):>5d} {sum(l<0 for l in legs):>4d}")
    json.dump([list(r) for r in rows], open(Path(__file__).parent / "heldout_b2.json", "w"))


if __name__ == "__main__":
    main()
