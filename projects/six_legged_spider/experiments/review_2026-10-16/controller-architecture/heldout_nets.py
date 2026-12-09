"""Held-out robustness test: champions under conditions no run trained on.

    uv run python experiments/heldout.py                  # every champion
    uv run python experiments/heldout.py fast-l fast-l-robust   # a selection

12 random conditions (friction x0.75-1.25, servo strength x0.85-1.15, 0-40 ms
extra delay, 0-0.25 kg extra payload, random start phase, bump layouts 10-29,
none of which training used) on linoleum, carpet and rugged carpet, 30 s each,
plus the nominal conditions. Deterministic: the conditions come from a fixed
seed (2026), independent of every training seed.

A one-off analysis script, not part of the hexapod package; it only reads the
runs and writes nothing.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Users/user/Desktop/Research Robotics")

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion, terrain_for  # noqa: E402
from hexapod.simulation import HexapodSim, Scenario  # noqa: E402

# label: (run directory, SimConfig changes)
RUNS = {
    "fast-l-robust": ("/Users/user/Desktop/Research Robotics/runs/fast-l-robust", {}),
    "race24-cpg": ("/Users/user/Desktop/Research Robotics/runs/race24-cpg", {}),
    "race24-legs-forever": ("/Users/user/Desktop/Research Robotics/runs/race24-legs-forever", {}),
    "race24-contact-seeded": ("/Users/user/Desktop/Research Robotics/runs/race24-contact-seeded-forever", {}),
}
TERRAIN_NAMES = ("linoleum", "carpet", "rugged_carpet")
DURATION = 30.0


def held_out_scenarios() -> list[Scenario]:
    rng = np.random.default_rng(2026)  # independent of every training seed
    return [
        Scenario(
            friction_scale=float(rng.uniform(0.75, 1.25)),
            servo_scale=float(rng.uniform(0.85, 1.15)),
            extra_delay=float(rng.uniform(0, 0.04)),
            extra_payload=float(rng.uniform(0, 0.25)),
            phase=float(rng.uniform(0, 1)),
            bump_seed=int(rng.integers(10, 30)),  # unseen bump layouts
        )
        for _ in range(12)
    ]


def evaluate(job: tuple) -> tuple:
    label, run, sim_changes, terrain_name, scenario = job
    spec, genome = load_champion(Path(run))
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, replace(spec.sim, **sim_changes))
    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, DURATION, scenario=scenario, measure_legs=True)
    return (label, terrain_name, r.body_too_low, r.min_clearance, abs(r.lateral),
            r.time_to_3m, r.failed, r.min_leg_gap)


def main() -> int:
    pass
    only = set(sys.argv[1:])  # optional: labels of the champions to test
    unknown = only - set(RUNS)
    if unknown:
        print(f"unknown champions {sorted(unknown)}; known: {sorted(RUNS)}", file=sys.stderr)
        return 2
    runs = {k: v for k, v in RUNS.items() if not only or k in only}
    jobs = [
        (label, run, changes, terrain, scenario)
        for label, (run, changes) in runs.items()
        for terrain in TERRAIN_NAMES
        for scenario in [Scenario(), *held_out_scenarios()]
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=2))

    print(f"{len(jobs)} rollouts of {DURATION:g} s: per champion, nominal + 12 held-out "
          f"conditions on {', '.join(TERRAIN_NAMES)}")
    print("too low = body under 2 cm at least once after the first second")
    print(f"{'champion':26s} {'floor':14s} {'3 m nominal':>11s} {'3 m median':>10s} {'DNF':>4s} "
          f"{'too low':>8s} {'lowest cm':>9s} {'|lateral|':>9s} {'legs cm':>8s}")
    for label in runs:
        for terrain in TERRAIN_NAMES:
            sel = [r for r in rows if r[0] == label and r[1] == terrain]
            nominal, held = sel[0], sel[1:]
            times = [r[5] for r in held if r[5] is not None]
            too_low = sum(r[2] > 0 for r in held)
            print(f"{label:26s} {terrain:14s} "
                  f"{(f'{nominal[5]:.1f} s' if nominal[5] else 'DNF'):>11s} "
                  f"{(f'{np.median(times):.1f} s' if times else '-'):>10s} "
                  f"{len(held) - len(times):>4d} {too_low:>3d} of {len(held):<2d} "
                  f"{min(r[3] for r in held) * 100:>9.1f} {np.mean([r[4] for r in held]):>7.2f} m "
                  f"{min(r[7] for r in held if r[7] is not None) * 100:>8.1f}")
        held_all = [r for i, r in enumerate(rows) if r[0] == label and i % 13 != 0]
        print(f"{label:26s} {'TOTAL':14s} {'':>11s} {'':>10s} {'':>4s} "
              f"{sum(r[2] > 0 for r in held_all):>3d} of {len(held_all):<2d} "
              f"{min(r[3] for r in held_all) * 100:>9.1f} "
              f"{np.mean([r[4] for r in held_all]):>7.2f} m "
              f"{min(r[7] for r in held_all if r[7] is not None) * 100:>8.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
