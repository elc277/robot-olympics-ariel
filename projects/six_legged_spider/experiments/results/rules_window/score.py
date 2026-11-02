"""Old and new score of champions on experiments/heldout.py race_scenarios(), read-only.

usage: score.py OUT.json LABEL=BEST_JSON_OR_RUN_DIR[@GENOME_JSON] ... [--workers 4]

Every champion is rolled out 15 s on the nominal race course + the 12 held-out
race courses, with the window on at 3 m (physics identical; the window only reads).
"""
import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

STRENGTHS = (1.0, 2.0, 4.0, 8.0, 16.0)


def job(args):
    from heldout import race_scenarios
    from hexapod.controller import encoding_for, make_controller
    from hexapod.evolve import EvalSpec, on_own_sections
    from hexapod.simulation import STAND_UP_SECONDS, HexapodSim, Scenario

    label, record_spec, genome, index = args
    spec = EvalSpec.from_dict(record_spec)
    scenario = Scenario() if index == 0 else race_scenarios()[index - 1]
    terrain = spec.terrain("race")
    scenario = on_own_sections(scenario, terrain)
    config = replace(spec.sim, rules_until_m=3.0, rules_penalty=1.0)
    sim = HexapodSim(spec.morphology, terrain, config)
    params = encoding_for(spec.controller, spec.symmetry).decode(np.asarray(genome))
    gaps, clears = [], []

    def on_step(s):
        gaps.append(s.leg_gap())
        clears.append(s.body_clearance())

    controller = make_controller(spec.controller, params, sim.control_dt)
    r = sim.rollout(controller, spec.duration, on_step=on_step, scenario=scenario,
                    measure_legs=True, measure_lane=True)
    time3 = r.time_to_3m
    if time3 is None and not r.failed:  # as heldout: the race clock runs 30 s
        long = HexapodSim(spec.morphology, terrain, config)
        c2 = make_controller(spec.controller, params, long.control_dt)
        time3 = long.rollout(c2, 30.0, scenario=scenario).time_to_3m
    n = round(r.window_seconds / sim.control_dt)
    gaps = np.array(gaps)[:n]
    clears = np.array(clears)[:n]
    knocks = int(np.sum((gaps[1:] <= 0) & (gaps[:-1] > 0)) + (gaps[0] <= 0)) if len(gaps) else 0
    breach = int(np.sum((gaps[1:] < 0.01) & (gaps[:-1] >= 0.01)) + (gaps[0] < 0.01)) if len(gaps) else 0
    # knocks count from t = 0 on every run; legs_min, legs_frac and the scores from the
    # run's own leg rule start (1 s with leg_gap_from_start false): knocks_judged is that.
    leg_from = 0 if spec.sim.leg_gap_from_start else round(STAND_UP_SECONDS / sim.control_dt)
    judged = gaps[leg_from:]
    knocks_judged = int(np.sum((judged[1:] <= 0) & (judged[:-1] > 0)) + (judged[0] <= 0)) if len(judged) else 0
    return {
        "label": label, "course": index,
        "old": replace(r, rules_until_m=None).fitness,
        "new": {str(s): replace(r, rules_penalty=s).fitness for s in STRENGTHS},
        "forward": r.forward, "lateral": r.lateral, "yaw": r.yaw, "failed": r.failed,
        "t3": time3, "reached": r.window_reached, "window_s": r.window_seconds,
        "legs_min": r.window_min_leg_gap, "legs_frac": r.window_legs_too_close,
        "body_min": r.window_min_clearance, "body_frac": r.window_body_too_low,
        "whole_legs_min": r.min_leg_gap, "whole_legs_frac": r.legs_too_close,
        "whole_body_min": r.min_clearance, "whole_body_frac": r.body_too_low,
        "knocks": knocks, "knocks_judged": knocks_judged, "leg_from_s": leg_from * sim.control_dt,
        "breaches": breach, "lane": r.lane,
    }


def load(path: str):
    p = Path(path)
    record = json.loads((p / "best.json" if p.is_dir() else p).read_text())
    return record


def main():
    out = Path(sys.argv[1])
    args = sys.argv[2:]
    workers = 4
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        del args[i:i + 2]
    jobs, meta = [], {}
    for item in args:
        label, _, source = item.partition("=")
        source, _, genome_file = source.partition("@")
        record = load(source)
        genome = record["genome"]
        if genome_file:
            genome = json.loads(Path(genome_file).read_text())
        meta[label] = {"fitness": record.get("fitness"), "gens": record.get("generations_completed")}
        jobs += [(label, record["spec"], genome, i) for i in range(13)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    summary(rows, meta)


def summary(rows, meta):
    labels = list(dict.fromkeys(r["label"] for r in rows))
    print(f"{'run':30s} {'old':>7s} " + " ".join(f"{'new x' + str(int(s)):>7s}" for s in STRENGTHS)
          + f" {'3m nom':>6s} {'3m med':>6s} {'DNF':>3s} {'knock':>5s} {'judgd':>5s} {'#crs':>4s} {'brch':>4s}"
          + f" {'#crs':>4s} {'legs':>6s} {'body':>6s} {'#low':>4s} {'legs%':>6s} {'low%':>5s} {'lane':>5s} {'#>1.5':>5s}")
    for label in labels:
        sel = [r for r in rows if r["label"] == label]
        held = [r for r in sel if r["course"] > 0]
        t = [r["t3"] for r in held if r["t3"] is not None]
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{label:30s} {np.mean([r['old'] for r in held]):7.2f} "
              + " ".join(f"{np.mean([r['new'][str(s)] for r in held]):7.2f}" for s in STRENGTHS)
              + f" {fmt(sel[0]['t3']):>6s} {fmt(float(np.median(t)) if t else None):>6s} {len(held) - len(t):3d}"
              + f" {np.mean([r['knocks'] for r in held]):5.1f} {np.mean([r['knocks_judged'] for r in held]):5.1f}"
              + f" {sum(r['knocks'] > 0 for r in held):4d}"
              + f" {np.mean([r['breaches'] for r in held]):4.1f} {sum(r['legs_frac'] > 0 for r in held):4d}"
              + f" {min(r['legs_min'] for r in held) * 100:6.1f} {min(r['body_min'] for r in held) * 100:6.1f}"
              + f" {sum(r['body_frac'] > 0 for r in held):4d}"
              + f" {np.mean([r['legs_frac'] for r in held]) * 100:6.1f} {np.mean([r['body_frac'] for r in held]) * 100:5.1f}"
              + f" {np.median([r['lane'] for r in held]):5.2f} {sum(r['lane'] > 1.5 for r in held):5d}")


if __name__ == "__main__":
    main()
