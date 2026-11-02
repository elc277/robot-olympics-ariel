"""Re-evaluate the race24-cpg champion with steering gain 0 and 2 (read-only)."""
import json, sys
from pathlib import Path
import numpy as np
from hexapod.evolve import EvalSpec, Evaluator

root = Path("/Users/user/Desktop/Research Robotics")
for run in sys.argv[1:]:
    rec = json.loads((root / "runs" / run / "best.json").read_text())
    genome = np.asarray(rec["genome"], dtype=float)
    for gain in (2.0, 0.0):
        d = json.loads(json.dumps(rec["spec"]))
        d["sim"]["steering_gain"] = gain
        spec = EvalSpec.from_dict(d)
        res = Evaluator(spec).evaluate(genome)
        per = {k: (round(v["fitness"], 3), round(v["forward"], 3), v.get("time_to_3m"), round(v["yaw"], 3), round(v["lateral"], 3)) for k, v in res["terrains"].items()}
        print(f"{run} steering_gain={gain}: fitness={res['fitness']:.4f}")
        for k, v in per.items():
            print(f"    {k:14s} fit={v[0]:.3f} fwd={v[1]:.3f} t3m={v[2]} yaw={v[3]} lat={v[4]}")
