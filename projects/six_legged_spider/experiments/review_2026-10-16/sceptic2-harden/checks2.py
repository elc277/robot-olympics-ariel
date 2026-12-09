"""Sceptic checks for the 'harden the tripod-clock network' proposal (read-only).
A. parent vs stall-branch b2 under the proposed rules on the branch's own seed-42
   validation set (what the hardening branch starts from, and the smoke test's baseline).
B. per-channel IMU noise sensitivity of the parent (which sensor is fragile, at what level).
C. when the legs clash under a shifted start phase.
"""
import json, os, sys, time, types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path("/Users/user/Desktop/Research Robotics"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from hexapod.evolve import Evaluator, EvolutionConfig, Randomization, validation_scenarios
from hexapod.controller import encoding_for, make_controller
from hexapod.replay import load_champion
from hexapod.simulation import HexapodSim, Scenario, NOMINAL

VAL = validation_scenarios(EvolutionConfig(seed=42, randomization=Randomization()))
FLOORS = ("flat", "linoleum", "carpet", "rugged_carpet")

def job_a(args):
    name, gap, body = args
    spec, genome = load_champion(ROOT / "runs" / name)
    spec = replace(spec, sim=replace(spec.sim, min_leg_gap=gap, min_body_clearance=body))
    r = Evaluator(spec).evaluate(np.asarray(genome), (), VAL)
    per = {k: (round(v["fitness"], 3), round(v["forward"], 2), round(v["min_leg_gap"] * 100, 2), round(v["min_clearance"] * 100, 2),
               round(v["legs_too_close"], 3), round(v["body_too_low"], 3)) for k, v in r["terrains"].items()}
    return ("A", name, gap, body, round(r["fitness"], 3), per)

def wrap(ctl, mode, sigma, rng):
    original = ctl.observe
    state = {"bias": 0.0}
    def observe(self, sim):
        original(sim)
        s = self._sensors.copy()
        if mode == "tilt":
            s[:2] += rng.normal(0, sigma, 2)
        elif mode == "gyro":
            s[2:5] += rng.normal(0, sigma, 3)
        elif mode == "heading":
            s[5] += rng.normal(0, sigma)
        elif mode == "heading_drift":  # random-walk bias on the integrated heading
            state["bias"] += rng.normal(0, sigma)
            s[5] += state["bias"]
        elif mode == "all":
            s += rng.normal(0, sigma, s.shape)
        self._sensors = np.clip(s, -1, 1)
    ctl.observe = types.MethodType(observe, ctl)
    return ctl

def job_b(args):
    mode, sigma = args
    spec, genome = load_champion(ROOT / "runs" / "race24-legs-forever")
    enc = encoding_for(spec.controller, spec.symmetry)
    rng = np.random.default_rng(0)
    out = []
    for floor in FLOORS:
        sim = HexapodSim(spec.morphology, spec.terrain(floor), spec.sim)
        ctl = make_controller(spec.controller, enc.decode(np.asarray(genome)), sim.control_dt)
        if mode != "baseline":
            ctl = wrap(ctl, mode, sigma, rng)
        r = sim.rollout(ctl, 15.0, measure_legs=True)
        out.append((floor, round(r.fitness, 2), round(r.forward, 2), round(r.min_leg_gap * 100, 1), round(r.min_clearance * 100, 1), r.time_to_3m))
    return ("B", mode, sigma, round(float(np.mean([o[1] for o in out])), 3), out)

def job_c(args):
    phase, = args
    spec, genome = load_champion(ROOT / "runs" / "race24-legs-forever")
    enc = encoding_for(spec.controller, spec.symmetry)
    sim = HexapodSim(spec.morphology, spec.terrain("flat"), spec.sim)
    ctl = make_controller(spec.controller, enc.decode(np.asarray(genome)), sim.control_dt)
    close = []
    def on_step(s):
        g = s.leg_gap()
        if g < 0.01:
            close.append((round(s.data.time, 2), round(g * 100, 2)))
    r = sim.rollout(ctl, 15.0, on_step=on_step, scenario=Scenario(phase=phase), measure_legs=True)
    times = [c[0] for c in close]
    return ("C", phase, round(r.fitness, 3), round(r.min_leg_gap * 100, 2), len(close),
            (min(times), max(times)) if times else None, close[:3], close[-3:])

if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [(job_a, (n, g, b)) for n in ("race24-legs-forever", "race24-legs-forever-b2") for g, b in ((0.01, 0.02), (0.02, 0.03))]
    jobs += [(job_b, ("baseline", 0.0)), (job_b, ("all", 0.05))]
    jobs += [(job_b, ("tilt", s)) for s in (0.05, 0.2, 0.5)]
    jobs += [(job_b, ("gyro", s)) for s in (0.02, 0.05, 0.2)]
    jobs += [(job_b, ("heading", s)) for s in (0.05, 0.2)]
    jobs += [(job_b, ("heading_drift", s)) for s in (0.005, 0.02)]
    jobs += [(job_c, (p,)) for p in (0.25, 0.37, 0.75)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(f, a) for f, a in jobs]
        rows = [f.result() for f in futs]
    out = Path(__file__).with_suffix(".json"); out.write_text(json.dumps(rows, indent=1, default=str))
    print("== A. seed-42 validation set (nominal + 3 draws) x 4 floors, fitness under the rules (legs cm, body cm)")
    for r in rows:
        if r[0] == "A":
            _, name, gap, body, fit, per = r
            print(f"  {name:26s} legs {gap*100:.0f} cm body {body*100:.0f} cm : fitness {fit:+.3f}; rollouts with leg penalty {sum(v[4]>0 for v in per.values())}/16, body penalty {sum(v[5]>0 for v in per.values())}/16, worst legs {min(v[2] for v in per.values()):.2f} cm, lowest body {min(v[3] for v in per.values()):.2f} cm")
    print("== B. parent, nominal conditions, 4 floors x 15 s, IMU noise per channel (sigma in scaled units; tilt 1.0 = 0.05 g ~ 2.9 deg, gyro 1.0 = 0.5 rad/s, heading 1.0 = 0.25 rad)")
    for r in rows:
        if r[0] == "B":
            _, mode, sigma, mean, per = r
            print(f"  {mode:14s} sigma {sigma:<5} mean fitness {mean:6.3f}  " + "  ".join(f"{f[:4]} {fit:+.2f} fwd {fwd:.2f} legs {lg:4.1f} body {bd:3.1f} t3 {t3}" for f, fit, fwd, lg, bd, t3 in per))
    print("== C. parent on flat, shifted start phase: when are the legs < 1 cm apart?")
    for r in rows:
        if r[0] == "C":
            _, phase, fit, mg, n, span, first, last = r
            print(f"  phase {phase}: fitness {fit:+.3f} min gap {mg} cm, {n} control steps < 1 cm, time span {span} s, first {first}, last {last}")
    print("took", round(time.perf_counter() - t0, 1), "s")
