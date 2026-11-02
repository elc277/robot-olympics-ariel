"""Held-out scenarios (same seed 2026 as experiments/heldout.py) for race24-legs-forever
under three variants: phase forced to 0 (what the real robot starts with), IMU zeroed,
IMU noise sigma 0.05. Per-row output to JSON. Read-only."""
import json, sys, types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace, asdict
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion, terrain_for
from hexapod.simulation import HexapodSim, Scenario

RUN = Path("/Users/user/Desktop/Research Robotics/runs/race24-legs-forever")
TERRAINS = ("linoleum", "carpet", "rugged_carpet")

def held_out():
    rng = np.random.default_rng(2026)
    return [Scenario(friction_scale=float(rng.uniform(0.75, 1.25)), servo_scale=float(rng.uniform(0.85, 1.15)),
                     extra_delay=float(rng.uniform(0, 0.04)), extra_payload=float(rng.uniform(0, 0.25)),
                     phase=float(rng.uniform(0, 1)), bump_seed=int(rng.integers(10, 30))) for _ in range(12)]

def wrap(ctl, mode, rng):
    original = ctl.observe
    def observe(self, sim):
        original(sim)
        if mode == "imu_zero":
            self._sensors = np.zeros_like(self._sensors)
        elif mode == "imu_noise05":
            self._sensors = np.clip(self._sensors + rng.normal(0, 0.05, self._sensors.shape), -1, 1)
    ctl.observe = types.MethodType(observe, ctl)
    return ctl

def evaluate(job):
    mode, terrain_name, i, scenario = job
    spec, genome = load_champion(RUN)
    params = encoding_for(spec.controller, spec.symmetry).decode(genome)
    terrain = terrain_for(spec, terrain_name)
    if scenario.bump_seed and terrain.relief > 0:
        terrain = replace(terrain, seed=terrain.seed + scenario.bump_seed)
    sim = HexapodSim(spec.morphology, terrain, spec.sim)
    ctl = make_controller(spec.controller, params, sim.control_dt)
    if mode in ("imu_zero", "imu_noise05"):
        ctl = wrap(ctl, mode, np.random.default_rng(i))
    r = sim.rollout(ctl, 30.0, scenario=scenario, measure_legs=True)
    return dict(mode=mode, terrain=terrain_name, i=i, phase=round(scenario.phase, 2),
                payload=round(scenario.extra_payload, 3), servo=round(scenario.servo_scale, 3),
                friction=round(scenario.friction_scale, 3), delay=round(scenario.extra_delay, 3),
                too_low=round(float(r.body_too_low), 4), min_clr=round(float(r.min_clearance) * 100, 2),
                lateral=round(float(r.lateral), 3), t3m=r.time_to_3m, failed=bool(r.failed),
                legs=round(float(r.min_leg_gap) * 100, 2), legs_close=round(float(r.legs_too_close), 4),
                forward=round(float(r.forward), 2))

if __name__ == "__main__":
    modes = sys.argv[1:] or ["asis", "phase0", "imu_zero", "imu_noise05"]
    jobs = []
    for mode in modes:
        for t in TERRAINS:
            for i, s in enumerate(held_out()):
                jobs.append((mode, t, i, replace(s, phase=0.0) if mode == "phase0" else s))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, jobs, chunksize=2))
    Path(__file__).with_suffix(".json").write_text(json.dumps(rows, indent=0))
    for mode in modes:
        sel = [r for r in rows if r["mode"] == mode]
        times = [r["t3m"] for r in sel if r["t3m"] is not None]
        print(f"{mode:12s} too_low {sum(r['too_low']>0 for r in sel):2d}/{len(sel)}  lowest {min(r['min_clr'] for r in sel):.1f} cm"
              f"  legs min {min(r['legs'] for r in sel):.1f} cm  legs<1cm {sum(r['legs']<1.0 for r in sel):2d}/{len(sel)}"
              f"  DNF {len(sel)-len(times)}  t3m median {np.median(times):.2f} s  |lat| mean {np.mean([abs(r['lateral']) for r in sel]):.3f}"
              f"  per floor median " + " ".join(f"{t[:4]} {np.median([r['t3m'] for r in sel if r['terrain']==t and r['t3m']]):.1f}" for t in TERRAINS))
