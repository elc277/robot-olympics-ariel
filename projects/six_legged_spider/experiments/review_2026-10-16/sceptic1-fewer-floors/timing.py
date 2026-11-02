import json, pickle, sys, time
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); sys.path.insert(0, str(ROOT))
from hexapod.evolve import EvalSpec
from hexapod.controller import encoding_for, make_controller
from hexapod.simulation import HexapodSim
def main():
    run = ROOT / "runs/race24-cpg"
    spec = EvalSpec.from_dict(json.loads((run / "config.json").read_text())["spec"])
    champ = np.asarray(pickle.loads((run / "checkpoint.pkl").read_bytes()).champion["genome"])
    params = encoding_for(spec.controller, spec.symmetry).decode(champ)
    total = {}
    for t in spec.terrains:
        sim = HexapodSim(spec.morphology, t, spec.sim)
        sim.rollout(make_controller(spec.controller, params, sim.control_dt), spec.duration)
        ts = []
        for _ in range(3):
            c = make_controller(spec.controller, params, sim.control_dt)
            t0 = time.perf_counter(); sim.rollout(c, spec.duration); ts.append(time.perf_counter() - t0)
        total[t.name] = min(ts); print(f"{t.name:14s} {min(ts):.3f} s")
    s4 = sum(total.values()); print(f"4 floors {s4:.3f} s | lino+rugged {total['linoleum']+total['rugged_carpet']:.3f} ({s4/(total['linoleum']+total['rugged_carpet']):.2f}x) | "
          f"flat+lino {total['flat']+total['linoleum']:.3f} ({s4/(total['flat']+total['linoleum']):.2f}x) | 3 smooth {s4-total['rugged_carpet']:.3f} ({s4/(s4-total['rugged_carpet']):.2f}x) | "
          f"existing 3-floor protocol lino+carpet+rugged {s4-total['flat']:.3f} ({s4/(s4-total['flat']):.2f}x)")
if __name__ == "__main__": main()
