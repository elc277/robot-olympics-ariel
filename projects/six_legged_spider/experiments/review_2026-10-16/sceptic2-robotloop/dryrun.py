"""Sim dry run of the proposed robot-in-the-loop CMA-ES: start at the fast-l-robust
champion, 'robot' = a model that differs from the sim, popsize 6, sigma 0.05,
12 generations (72 trials), with and without trial noise, vs a longer loop."""
import sys, json, time, math
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/user/Desktop/Research Robotics")
import cma
from hexapod.simulation import HexapodSim, Scenario, NOMINAL
from hexapod.controller import GaitEncoding, OscillatorController
from hexapod.replay import load_champion, terrain_for
from hexapod.calibration import load_calibration

ROOT = Path("/Users/user/Desktop/Research Robotics")
model, out = sys.argv[1], Path(sys.argv[2])
spec, x0 = load_champion(ROOT / "runs/fast-l-robust")
enc = GaitEncoding(spec.symmetry)
terrain = terrain_for(spec, "flat")
if model == "geared":
    cfg = load_calibration(ROOT / "experiments/geared_servo.json").apply_to_sim(spec.sim); scen = NOMINAL
elif model == "r2":  # outside the --randomize training range (0.15 / 0.03 s / 0.2 kg)
    cfg = spec.sim; scen = Scenario(servo_scale=0.7, extra_delay=0.06, extra_payload=0.4)
elif model == "r1":  # at the edge of the training range
    cfg = spec.sim; scen = Scenario(servo_scale=0.85, extra_delay=0.03, extra_payload=0.2)
robot = HexapodSim(spec.morphology, terrain, cfg)
nominal = HexapodSim(spec.morphology, terrain, spec.sim)
log = open(out, "a")
def emit(**kw):
    kw["model"] = model; log.write(json.dumps(kw) + "\n"); log.flush(); print(kw, flush=True)

def run(sim, x, duration=15.0, scenario=None):
    r = sim.rollout(OscillatorController(enc.decode(np.asarray(x, float))), duration,
                    scenario=scen if scenario is None else scenario, measure_legs=True)
    return r
def summary(r):
    return dict(fitness=round(r.fitness, 3), forward=round(r.forward, 3), t3m=r.time_to_3m,
                legs_cm=None if r.min_leg_gap is None else round(r.min_leg_gap * 100, 1),
                clear_cm=round(r.min_clearance * 100, 1), failed=r.failed)

t0 = time.time(); r = run(robot, x0); dt = time.time() - t0
emit(step="champion_under_robot_15s", **summary(r), rollout_seconds=round(dt, 2))
emit(step="champion_under_robot_30s", **summary(run(robot, x0, 30.0)))
emit(step="champion_nominal_15s", **summary(run(nominal, x0, scenario=NOMINAL)))

rng = np.random.default_rng(0)
for name, sim, sc in (("nominal", nominal, NOMINAL), ("robot", robot, scen)):
    fs = [run(sim, np.clip(x0 + rng.normal(0, 0.05, x0.shape), -1, 1), scenario=sc).fitness for _ in range(24)]
    emit(step=f"sigma0.05_spread_{name}", n=24, mean=round(float(np.mean(fs)), 3), std=round(float(np.std(fs)), 3),
         min=round(min(fs), 3), max=round(max(fs), 3))

if model == "r2":  # 7-gene tripod encoding: project the bilateral champion onto it (row means)
    tri = GaitEncoding("tripod"); vals = []
    for g in tri.gene_names:
        kind = g.rsplit("_all", 1)[0]
        rows = [enc.gene_names.index(f"{kind}_row{i}") for i in (1, 2, 3)] if kind not in ("frequency", "duty") else [enc.gene_names.index(kind)]
        vals.append(float(np.mean(x0[rows])))
    tri_genome = np.array(vals)
    rr = nominal.rollout(OscillatorController(tri.decode(tri_genome)), 15.0, scenario=NOMINAL, measure_legs=True)
    emit(step="tripod7_projection_nominal_15s", **summary(rr), genes=tri.gene_names)

def loop(popsize, gens, seed, sigma=0.05, noise_sd=0.0, label=""):
    es = cma.CMAEvolutionStrategy(x0, sigma, {"popsize": popsize, "seed": seed, "bounds": [-1.0, 1.0], "verbose": -9})
    nrng = np.random.default_rng(1000 + seed)
    best_obs, best_obs_x, evals, hist = -math.inf, None, 0, []
    for g in range(gens):
        X = es.ask(); F = []
        for x in X:
            sc = scen if noise_sd == 0 else replace(scen, phase=float(nrng.random()))
            f_true = run(robot, x, scenario=sc).fitness
            f_obs = f_true + (nrng.normal(0, noise_sd) if noise_sd else 0.0)
            F.append(-f_obs); evals += 1
            if f_obs > best_obs: best_obs, best_obs_x = f_obs, np.array(x)
        es.tell(X, F); hist.append(round(-min(F), 3))
    # what the robot team would take home: the best observed trial, re-measured deterministically; also the CMA mean
    r_best = run(robot, best_obs_x); r_mean = run(robot, es.mean)
    r_race = run(robot, best_obs_x, 30.0)
    emit(step="loop", label=label, popsize=popsize, gens=gens, evals=evals, seed=seed, sigma=sigma, noise_sd=noise_sd,
         best_observed=round(best_obs, 3), best_x_true=summary(r_best), cma_mean_true=summary(r_mean),
         best_x_race=summary(r_race), per_gen_best=hist, final_sigma=round(float(es.sigma), 4))

for seed in (1, 2, 3):
    loop(6, 12, seed, label="proposal_72")
if model == "r2":
    for seed in (1, 2, 3):
        loop(6, 12, seed, noise_sd=0.15, label="proposal_72_noisy")
    loop(8, 15, 1, label="proposal_120")
loop(12, 30, 1, label="longer_360")
emit(step="done", total_seconds=round(time.time() - t0))
