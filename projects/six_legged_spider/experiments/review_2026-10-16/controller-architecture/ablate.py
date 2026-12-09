"""Sensor ablations of the race-body network champions (read-only).

What does each network actually use? Baseline vs: IMU zeroed; IMU with
noise; foot switches frozen 'down'; foot switches delayed by one control
step (20 ms); foot switches with a 50 ms delay; a 20 ms command delay.
"""
import json
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path("/Users/user/Desktop/Research Robotics")
sys.path.insert(0, str(ROOT))

from dataclasses import replace  # noqa: E402

from hexapod.controller import encoding_for, make_controller  # noqa: E402
from hexapod.replay import load_champion  # noqa: E402
from hexapod.simulation import HexapodSim  # noqa: E402

FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")
RUNS = sys.argv[1:] or ["race24-legs-forever", "race24-contact-seeded-forever"]


def wrap(ctl, mode, rng):
    original = ctl.observe
    state = {"q": deque()}

    def observe(self, sim):
        original(sim)
        if mode == "imu_zero":
            self._sensors = np.zeros_like(self._sensors)
        elif mode == "imu_noise":
            self._sensors = np.clip(self._sensors + rng.normal(0, 0.2, self._sensors.shape), -1, 1)
        elif mode == "imu_heading_zero":
            self._sensors[-1] = 0.0
        elif mode == "imu_tilt_zero":
            self._sensors[:2] = 0.0
        elif mode == "imu_gyro_zero":
            self._sensors[2:5] = 0.0
        elif mode == "feet_frozen":
            self._feet = np.ones_like(self._feet)
        elif mode in ("feet_delay1", "feet_delay3"):
            k = 1 if mode == "feet_delay1" else 3
            state["q"].append(self._feet.copy())
            if len(state["q"]) > k:
                self._feet = state["q"].popleft()
            else:
                self._feet = np.ones_like(self._feet)
        elif mode == "feet_noise":  # each switch misreads with p = 0.05 per step
            flip = rng.random(self._feet.shape) < 0.05
            self._feet = np.where(flip, -self._feet, self._feet)

    ctl.observe = types.MethodType(observe, ctl)
    return ctl


def evaluate(spec, genome, mode, sim_changes=None):
    rng = np.random.default_rng(0)
    scores = []
    for floor in FLOORS:
        cfg = spec.sim if not sim_changes else replace(spec.sim, **sim_changes)
        sim = HexapodSim(spec.morphology, spec.terrain(floor), cfg)
        params = encoding_for(spec.controller, spec.symmetry).decode(genome)
        ctl = make_controller(spec.controller, params, sim.control_dt)
        if mode != "baseline" and mode != "cmd_delay20":
            ctl = wrap(ctl, mode, rng)
        r = sim.rollout(ctl, 15.0, measure_legs=True)
        scores.append(r.fitness)
    return float(np.mean(scores)), [round(s, 2) for s in scores]


out = {}
for name in RUNS:
    spec, genome = load_champion(ROOT / "runs" / name)
    contact = "contact" in spec.controller
    modes = ["baseline", "imu_zero", "imu_tilt_zero", "imu_gyro_zero", "imu_heading_zero", "imu_noise"]
    if contact:
        modes += ["feet_frozen", "feet_delay1", "feet_delay3", "feet_noise"]
    print(f"=== {name} ({spec.controller})")
    out[name] = {}
    for mode in modes:
        m, per = evaluate(spec, genome, mode)
        out[name][mode] = (m, per)
        print(f"{mode:18s} mean {m:6.2f}  {per}")
    m, per = evaluate(spec, genome, "cmd_delay20", {"control_delay": 0.02})
    out[name]["cmd_delay20"] = (m, per)
    print(f"{'cmd_delay20':18s} mean {m:6.2f}  {per}")
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
