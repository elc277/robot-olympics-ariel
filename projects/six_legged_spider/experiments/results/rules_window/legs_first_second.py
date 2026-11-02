"""Leg contact in the first second vs what the window judges for runs with leg_gap_from_start false (read-only)."""
import sys, json, multiprocessing as mp
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"experiments"))
def job(a):
    from heldout import race_scenarios
    from hexapod.controller import encoding_for, make_controller
    from hexapod.evolve import EvalSpec, on_own_sections
    from hexapod.simulation import HexapodSim
    run, rec_spec, g, i = a
    spec = EvalSpec.from_dict(rec_spec)
    t = spec.terrain("race")
    s = on_own_sections(race_scenarios()[i], t)
    sim = HexapodSim(spec.morphology, t, replace(spec.sim, rules_until_m=3.0, rules_penalty=4.0))
    gaps = []
    r = sim.rollout(make_controller(spec.controller, encoding_for(spec.controller, spec.symmetry).decode(np.asarray(g)), sim.control_dt), 15.0, scenario=s, on_step=lambda x: gaps.append(x.leg_gap()), measure_legs=True)
    gaps = np.array(gaps); n = round(r.window_seconds/.02)
    return dict(run=run, i=i, from_start=spec.sim.leg_gap_from_start, n=n, first_min=float(gaps[:50].min()), first_frac=float((gaps[:50] < .01).mean()), first_knock=int(((gaps[1:50] <= 0) & (gaps[:49] > 0)).sum() + (gaps[0] <= 0)),
        judged=r.window_legs_too_close, judged_min=r.window_min_leg_gap, all_frac=float((gaps[:n] < .01).mean()), all_min=float(gaps[:n].min()), f=r.fitness, f_all=None)
def main():
    jobs = []
    for run in ("race-cpg-24", "race-cpg-short", "race-ds-legs-forever"):
        rec = json.loads((ROOT/"runs"/run/"best.json").read_text())
        jobs += [(run, rec["spec"], rec["genome"], i) for i in range(12)]
    with mp.get_context("spawn").Pool(4) as p:
        rows = p.map(job, jobs, chunksize=1)
    for run in dict.fromkeys(r["run"] for r in rows):
        h = [r for r in rows if r["run"] == run]
        print(run, "from_start", h[0]["from_start"], "first-second: courses with gap<1cm", sum(r["first_frac"] > 0 for r in h), "with contact", sum(r["first_min"] <= 0 for r in h), "mean knocks", np.mean([r["first_knock"] for r in h]), "min cm", round(min(r["first_min"] for r in h)*100, 2))
        print("   judged legs% (window as run sets)", round(np.mean([r["judged"] for r in h])*100, 2), "judged closest cm", round(min(r["judged_min"] for r in h)*100, 2), "| from t=0: legs%", round(np.mean([r["all_frac"] for r in h])*100, 2), "closest cm", round(min(r["all_min"] for r in h)*100, 2), "mean window steps", np.mean([r["n"] for r in h]))
if __name__ == "__main__":
    main()
