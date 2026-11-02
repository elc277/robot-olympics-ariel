"""Every stored evolution run of the project, in the order they were started: its generations,
fitness history, and its final best gait timed on flat (and on the race course) under its own motor."""
import csv, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, ".")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim
from hexapod.terrain import TERRAINS
OUT = "experiments/results/training_graphs/all_runs.json"
def one(run):
    name = run[5:]
    try:
        b = json.load(open(run + "/best.json"))
        if b.get("algorithm") == "neat": return dict(run=name, skip="neat")
        rows = list(csv.DictReader(open(run + "/history.csv")))
        spec, g = load_champion(Path(run))
        sim = spec.sim
        kind = "stiff" if sim.servo_kp != 1.0 or sim.servo_torque_limit is not None else ("noslew" if sim.max_joint_speed is None else "default")
        p = encoding_for(spec.controller, spec.symmetry).decode(g)
        def t(fl):
            s = HexapodSim(spec.morphology, TERRAINS[fl], sim)
            r = s.rollout(make_controller(spec.controller, p, s.control_dt), 30.0, measure_legs=True, measure_lane=True)
            return r.time_to_3m, r.min_clearance, r.min_leg_gap, r.lane
        fl = t("flat"); rc = t("race")
        col = "champion" if "champion" in rows[0] else "best_ever"
        hist = [float(r[col]) for r in rows]
        c = json.load(open(run + "/config.json"))
        m = spec.morphology
        return dict(run=name, born=os.stat(run + "/config.json").st_birthtime, gens=len(rows), hist=hist, kind=kind, controller=spec.controller,
                    terrains=[x["name"] for x in c["spec"]["terrains"]], body=[m.upper_leg_bricks, m.lower_leg_bricks, m.spine_spacer_bricks, m.knee_rotation_deg],
                    leg_rule=sim.min_leg_gap, flat=fl[0], flat_body=fl[1], flat_legs=fl[2], flat_lane=fl[3], race=rc[0], race_legs=rc[2], fitness=b.get("fitness"),
                    parent=(c.get("branched_from") or {}).get("run"))
    except Exception as e:
        return dict(run=name, skip=repr(e)[:90])
if __name__ == "__main__":
    runs = sorted(d[:-10] for d in glob.glob("runs/*/best.json") + glob.glob("runs/noslew/*/best.json"))
    with ProcessPoolExecutor(3) as ex: res = list(ex.map(one, runs, chunksize=2))
    json.dump(res, open(OUT, "w"))
    ok = [r for r in res if "skip" not in r]; print(len(runs), "found;", len(ok), "timed;", len(res) - len(ok), "skipped"); print([ (r["run"], r["skip"][:50]) for r in res if "skip" in r][:12])
