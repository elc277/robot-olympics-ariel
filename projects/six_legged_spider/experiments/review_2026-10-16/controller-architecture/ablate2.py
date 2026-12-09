"""Finer ablations: IMU noise curve; feed-forward-only (clock + row only)."""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")


def wrap(ctl, mode, rng, level=0.0):
    original_observe = ctl.observe
    original_inputs = ctl.leg_inputs
    enc = ctl._encoding_names

    def observe(self, sim):
        original_observe(sim)
        if mode.startswith("imu_noise"):
            self._sensors = np.clip(self._sensors + rng.normal(0, level, self._sensors.shape), -1, 1)
        elif mode in ("ff_only", "no_imu_no_neighbours", "no_neighbours", "no_own"):
            if mode != "no_neighbours" and mode != "no_own":
                self._sensors = np.zeros_like(self._sensors)

    def leg_inputs(self, t):
        x = original_inputs(t)
        cols = {n: i for i, n in enumerate(enc)}
        if mode in ("ff_only", "no_imu_no_neighbours", "no_neighbours"):
            for n in ("front_hip", "front_knee", "rear_hip", "rear_knee", "opposite_hip", "opposite_knee"):
                x[:, cols[n]] = 0.0
        if mode in ("ff_only", "no_own"):
            x[:, cols["own_hip"]] = 0.0
            x[:, cols["own_knee"]] = 0.0
        return x

    ctl.observe = types.MethodType(observe, ctl)
    ctl.leg_inputs = types.MethodType(leg_inputs, ctl)
    return ctl


def evaluate(spec, genome, mode, level=0.0):
    rng = np.random.default_rng(0)
    scores = []
    enc = encoding_for(spec.controller, spec.symmetry)
    for floor in FLOORS:
        sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
        ctl = make_controller(spec.controller, enc.decode(genome), sim.control_dt)
        ctl._encoding_names = enc.input_names
        if mode != "baseline":
            ctl = wrap(ctl, mode, rng, level)
        r = sim.rollout(ctl, 15.0, measure_legs=True)
        scores.append(r.fitness)
    return float(np.mean(scores)), [round(s, 2) for s in scores]


out = {}
for name in ("race24-legs-forever", "race24-contact-seeded-forever"):
    spec, genome = load_champion(ROOT / "runs" / name)
    print(f"=== {name}")
    out[name] = {}
    tests = [("imu_noise", 0.05), ("imu_noise", 0.1), ("no_neighbours", 0), ("no_own", 0),
             ("no_imu_no_neighbours", 0)]
    if "contact" not in spec.controller:
        tests.append(("ff_only", 0))
    for mode, level in tests:
        m, per = evaluate(spec, genome, mode, level)
        out[name][f"{mode}@{level}"] = (m, per)
        print(f"{mode:22s} {level:<5} mean {m:6.2f}  {per}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
