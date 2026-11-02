"""Frequency sweep of a stiff-servo champion with every other gene fixed.

Read-only: loads runs/<run>/best.json, decodes the genome, replaces the
frequency and rolls the gait out on the run's own terrains (nominal
conditions, 15 s). Also records the hips' actual joint speed.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import OscillatorController, encoding_for  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402


class Recorder:
    """Wraps a controller; observe() records hinge speeds each control step."""

    def __init__(self, controller, sim):
        self._c = controller
        self._sim = sim
        self.qvel = []
        self.qpos = []

    def reset(self):
        self._c.reset()
        self.qvel, self.qpos = [], []

    def observe(self, sim):
        self.qvel.append(sim.data.qvel[sim._servo_dofs].copy())
        self.qpos.append(sim.data.qpos[sim.model.jnt_qposadr[sim.model.actuator_trnid[sim._actuators, 0]]].copy())

    def __call__(self, t):
        return self._c(t)


def main(run_name, freqs):
    spec, genome = load_champion(ROOT / "runs" / run_name)
    enc = encoding_for(spec.controller, spec.symmetry)
    params = enc.decode(genome)
    sims = {t.name: HexapodSim(spec.morphology, t, spec.sim) for t in spec.terrains}
    print(f"run {run_name}: champion f={params.frequency:.3f} Hz duty={params.duty:.3f} "
          f"hip_amp={np.round(params.amplitude[:3, 0], 3).tolist()} "
          f"knee_amp={np.round(params.amplitude[:3, 1], 3).tolist()} best.json fitness "
          f"{json.loads((ROOT / 'runs' / run_name / 'best.json').read_text())['fitness']:.3f}")
    rows = []
    for f in freqs:
        p = replace(params, frequency=float(f))
        per = {}
        t0 = time.time()
        for name, sim in sims.items():
            rec = Recorder(OscillatorController(p), sim)
            res = sim.rollout(rec, spec.duration)
            d = res.to_dict()
            qv = np.abs(np.array(rec.qvel))
            hips = qv[:, 0::2]  # canonical order: hip, knee per leg
            per[name] = {
                "fitness": d["fitness"], "distance": d.get("distance"),
                "failed": d.get("failed"), "legs_too_close": d.get("legs_too_close"),
                "body_too_low": d.get("body_too_low"),
                "hip_speed_mean": float(hips[50:].mean()),
                "hip_speed_p90": float(np.percentile(hips[50:], 90)),
                "hip_speed_max": float(hips.max()),
            }
        mean_fit = float(np.mean([v["fitness"] for v in per.values()]))
        row = {"frequency": float(f), "mean_fitness": mean_fit, "terrains": per}
        rows.append(row)
        lin = per.get("linoleum", {})
        print(f"  f={f:4.2f} Hz  mean fitness {mean_fit:7.3f}  "
              + "  ".join(f"{n[:3]} {v['fitness']:6.2f}" for n, v in per.items())
              + f"  hip|qvel| mean/p90/max (lin) {lin.get('hip_speed_mean', 0):.2f}/{lin.get('hip_speed_p90', 0):.2f}/{lin.get('hip_speed_max', 0):.2f} rad/s"
              + f"  legs_close {lin.get('legs_too_close')!s:.5} low {lin.get('body_too_low')!s:.5}"
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    out = Path(__file__).with_name(f"sweep_{run_name}.json")
    out.write_text(json.dumps(rows, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    run = sys.argv[1]
    freqs = [float(x) for x in sys.argv[2:]] or [1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0]
    main(run, freqs)
